"""bSB partition solver and sparse coupling product for the singlepass QHap workflow."""

import os
import time
from types import SimpleNamespace

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch

from solvers import SB


try:
    import triton
    import triton.language as tl
except ModuleNotFoundError as error:
    if error.name != "triton":
        raise
    triton = None


torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


if triton is not None:
    @triton.jit
    def _csr_product(crow, col, data, rhs, out, columns: tl.constexpr,
                     stride0: tl.constexpr, stride1: tl.constexpr,
                     BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr):
        row = tl.program_id(0)
        lanes = tl.program_id(1)*BLOCK_N + tl.arange(0, BLOCK_N)
        start = tl.load(crow+row).to(tl.int32)
        end = tl.load(crow+row+1).to(tl.int32)
        accumulator = tl.full((BLOCK_N,), 0., tl.float32)
        for begin in range(start, end, BLOCK_K):
            offsets = begin + tl.arange(0, BLOCK_K)
            valid = offsets < end
            indices = tl.load(col+offsets, valid, 0).to(tl.int32)
            weights = tl.load(data+offsets, valid, 0.)
            values = tl.load(rhs+indices[:, None]*stride0+lanes[None, :]*stride1,
                             valid[:, None] & (lanes[None, :] < columns), 0.)
            accumulator += tl.sum(weights[:, None]*values, axis=0)
        tl.store(out+row*columns+lanes, accumulator, lanes < columns)


def ordered_spmm(matrix, rhs):
    if triton is None:
        raise ModuleNotFoundError("CUDA phasing requires Triton; install the Linux CUDA build of PyTorch.")
    if (matrix.layout != torch.sparse_csr or not matrix.is_cuda or
            matrix.dtype != torch.float32 or rhs.dtype != torch.float32 or
            rhs.device != matrix.device or rhs.ndim != 2 or rhs.shape[0] != matrix.shape[1]):
        raise ValueError('Expected CUDA float32 CSR matrix and compatible dense RHS')
    out = torch.empty((matrix.shape[0], rhs.shape[1]), dtype=rhs.dtype, device=rhs.device)
    _csr_product[(matrix.shape[0], triton.cdiv(rhs.shape[1], 32))](
        matrix.crow_indices(), matrix.col_indices(), matrix.values(), rhs, out,
        rhs.shape[1], rhs.stride(0), rhs.stride(1), 32, 32,
        num_warps=4, enable_fp_fusion=False)
    return out


def coupling_product(matrix, rhs):
    if matrix.is_cuda:
        return ordered_spmm(matrix, rhs)
    return torch.sparse.mm(matrix, rhs)


NATIVE_SOLVER_FILE = SB.__file__


class PhasingBSB(SB.BSB):
    def _matmul_torch(self, value):
        if self._dense_J is not None:
            return super()._matmul_torch(value)
        return coupling_product(self.J, value)


def create_solver(matrix, n_iter, batch_size, solve_seed, backend, started):
    args = SimpleNamespace(dt=None, n_iter=n_iter, backend=backend, device=None,
                           no_cuda_graph=False, seed=solve_seed, xi=None, mode="bSB")
    dt = SB.select_dt(matrix, None, args, solver_class=PhasingBSB)
    if backend == "gpu":
        torch.cuda.synchronize()
    pilot_seconds = time.perf_counter() - started
    solver = PhasingBSB(matrix, n_iter=n_iter, batch_size=batch_size, dt=dt,
                        backend=backend + "-float32", seed=solve_seed)
    return solver, pilot_seconds


def as_numpy(value):
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


def solve_partition(matrix, n_iter, batch_size, solve_seed, backend):
    """Return the best cut and its spin configuration from one batch."""
    if backend == 'gpu':
        torch.cuda.synchronize()
    started = time.perf_counter()
    solver, pilot_seconds = create_solver(matrix, n_iter, batch_size, solve_seed, backend, started)
    solver.update()
    cuts = as_numpy(solver.calc_cut()).reshape(-1)
    selected = int(np.argmax(cuts))
    raw = as_numpy(solver.spins())[:, selected].astype(np.int8)
    if backend == 'gpu':
        torch.cuda.synchronize()
    solve_seconds = time.perf_counter()-started
    if not np.all(np.isin(raw, [-1, 1])):
        raise ValueError('Native solver returned nonbinary spins')
    record = dict(selected_trajectory=selected, runtime_info=dict(solver.runtime_info),
                  solver_seconds=solve_seconds, pilot_seconds=pilot_seconds)
    return raw, float(cuts[selected]), record
