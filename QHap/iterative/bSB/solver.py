"""bSB partition solver and sparse coupling product for the iterative QHap workflow."""

import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
from scipy.sparse import csr_matrix
import torch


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


class SB:
    def __init__(self, A, h=0, tabu=None ,dt=1.,  n_iter=1000, xi=None, sk=False, batch_size=10, num_tabu=2, device='cpu'):
        self.N = A.shape[0]
        self.A = A
        self.h = h
        self.tabu=tabu
        # self.A_sparse = csr_matrix(A)
        # The number of node
        self.batch_size = batch_size
        self.dt = dt
        self.M = 5
        self.n_iter = n_iter
        self.device = device
        self.p = np.linspace(0, 1,self.n_iter)
        self.dm = self.dt / self.M
        self.num_tabu = num_tabu
        self.sk = sk
        self.xi = xi
        if xi is None:
            if sk:
                self.xi = 0.7 * np.sqrt(self.N-1) / np.sqrt((self.A ** 2).sum())
            else:
                self.xi = 1 / np.abs(self.A.sum(axis=1)).max()


        self.initialize()

    def initialize(self):
        self.x = 0.01 * (torch.rand(self.N, self.batch_size, device=self.device)-0.5)
        self.y = 0.01 * (torch.rand(self.N, self.batch_size, device=self.device)-0.5)

    def update_b(self,beta=1):
        # beta = beta
        for i in range(self.n_iter):
            if self.tabu is None:
                self.y += (-(1 - self.p[i])*self.x + self.xi * (coupling_product(self.A, self.x)+self.h)) * self.dt
            else:
                num_tabu_sample = self.tabu.shape[1]
                if num_tabu_sample > 1:
                    num_tabu = self.num_tabu
                    tabu_index = np.random.randint(0, num_tabu_sample, num_tabu)
                    # tabu_index = np.random.choice(num_tabu_sample,num_tabu,replace=False) ### 这里能重复关不关键
                    t = beta*(self.tabu[:, tabu_index].sum(dim=1, keepdim=True)/num_tabu)

                    self.y += (-(1 - self.p[i])*self.x + self.xi * (coupling_product(self.A,self.x)+self.h-t)) * self.dt
                else:
                    self.y += (-(1 - self.p[i])*self.x + self.xi * (coupling_product(self.A,self.x)+self.h-self.tabu)) * self.dt
            self.x += self.dt * self.y

            cond = torch.abs(self.x) > 1
            self.x = torch.where(cond, torch.sign(self.x), self.x)
            self.y = torch.where(cond, torch.zeros_like(self.y), self.y)


_BSB_SOURCE_SHA256 = None


def resolve_options(batch_size, seed, journal):
    if batch_size < 1 or seed < 0:
        raise ValueError("Use a positive batch size and a nonnegative seed")
    return {"solver": "bsb", "batch_size": batch_size, "seed": seed,
            "journal": str(journal), "tau_rule": None}


def matrix_hash(matrix):
    matrix = csr_matrix(matrix, dtype=np.float64, copy=True)
    matrix.sum_duplicates()
    matrix.sort_indices()
    digest = hashlib.sha256()
    for array, dtype in ((matrix.shape, "<i8"), (matrix.indptr, "<i8"),
                         (matrix.indices, "<i8"), (matrix.data, "<f8")):
        digest.update(np.asarray(array, dtype=dtype).tobytes())
    return digest.hexdigest()


def derived_seed(run_seed, block_index, outer_round):
    if run_seed is None:
        return None
    return int(np.random.SeedSequence([int(run_seed), int(block_index),
                                      int(outer_round)]).generate_state(1)[0])


def _json_value(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unsupported journal value: {type(value).__name__}")


def _write_journal(path, record):
    if path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, default=_json_value, allow_nan=False) + "\n")


def solve_partition(matrix, n_iter, batch_size, device, options,
                    block_index, outer_round, node_order=None):
    """Return (cut, N-vector classification, journal record); matrix is J=-W.

    Time includes conversion, native parameter calculation, initialization,
    update and readout.  End-to-end timing belongs around the whole pipeline.
    """
    global _BSB_SOURCE_SHA256
    solver_name = options["solver"]
    solve_seed = derived_seed(options.get("seed"), block_index, outer_round)
    record = {
        "schema": 1, "solver": solver_name, "block_index": int(block_index),
        "outer_round": int(outer_round), "N": int(matrix.shape[0]),
        "nnz": int(matrix.nnz), "matrix_sha256": matrix_hash(matrix),
        "matrix_convention": "J=-W", "n_iter": int(n_iter),
        "batch_size": int(batch_size), "device": str(device),
        "run_seed": options.get("seed"), "solve_seed": solve_seed,
        "seed_rule": "SeedSequence([run_seed,block_index,outer_round]).uint32",
        "tau_rule": options.get("tau_rule"),
    }
    if node_order is not None:
        record["node_order_sha256"] = hashlib.sha256(
            np.asarray(node_order, dtype="<i8").tobytes()).hexdigest()
    if device == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    if _BSB_SOURCE_SHA256 is None:
        _BSB_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    record["bsb_source_sha256"] = _BSB_SOURCE_SHA256
    if solve_seed is not None:
        torch.manual_seed(solve_seed)
        if device == "cuda":
            torch.cuda.manual_seed_all(solve_seed)
    coo = matrix.tocoo()
    indices = torch.as_tensor(np.vstack((coo.row, coo.col)), dtype=torch.long, device=device)
    values = torch.as_tensor(coo.data, dtype=torch.float32, device=device)
    coupling = torch.sparse_coo_tensor(indices, values, coo.shape, device=device)
    row_sum = torch.sparse.sum(coupling, dim=1).to_dense()
    xi = 1 / torch.abs(row_sum).max()
    if not torch.isfinite(xi).item():
        raise FloatingPointError("Upstream bSB row-sum normalization is non-finite")
    coupling = coupling.to_sparse_csr()
    solver = SB(coupling, n_iter=n_iter, xi=xi, dt=1.,
                batch_size=batch_size, device=device)
    record['initial_state_sha256'] = hashlib.sha256(
        solver.x.detach().cpu().numpy().tobytes() + solver.y.detach().cpu().numpy().tobytes()).hexdigest()
    solver.update_b()
    spins = torch.sign(solver.x).clone()
    energy = -0.5 * torch.sum(coupling_product(coupling, spins) * spins, dim=0)
    cuts = -0.5 * energy - 0.25 * coupling.sum()
    record["parameters"] = {"dt": 1.0, "xi": float(xi.item()),
                            "tabu": None, "num_tabu": solver.num_tabu,
                            "initialization": "torch uniform[-0.005,0.005]"}
    cut_values = cuts.detach().cpu().numpy() if isinstance(cuts, torch.Tensor) else np.asarray(cuts)
    if not np.all(np.isfinite(cut_values)):
        raise FloatingPointError("Solver returned non-finite cuts")
    selected = int(np.argmax(cut_values))
    classification = (spins[:, selected].detach().cpu().numpy().copy()
                      if isinstance(spins, torch.Tensor) else np.asarray(spins[:, selected]).copy())
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    if not np.all(np.isfinite(classification)):
        raise FloatingPointError("Solver returned non-finite selected spins")
    record.update(solve_seconds=elapsed, selected_trajectory=selected,
                  cut=float(cut_values[selected]), cuts=cut_values.tolist(),
                  selected_spin_sha256=hashlib.sha256(classification.astype("<f4").tobytes()).hexdigest(),
                  positive_spins=int(np.count_nonzero(classification == 1)),
                  negative_spins=int(np.count_nonzero(classification == -1)),
                  zero_spins=int(np.count_nonzero(classification == 0)))
    _write_journal(options.get("journal"), record)
    return float(cut_values[selected]), classification, record
