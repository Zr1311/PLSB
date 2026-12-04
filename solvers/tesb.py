"""Production-oriented Tabu-Enhanced Simulated Bifurcation (TESB).

The warm-up, candidate-xi pilot and tabu-enhanced checking procedure are kept
as in the original implementation.  Input validation, deterministic state,
CPU/CUDA execution, optional CUDA Graph replay, runtime metadata, graph input
and CLI output follow the engineering conventions of PLSB v3.
"""

from __future__ import annotations

import os

os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import math
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pandas.errors import EmptyDataError, ParserError
from scipy.sparse import csr_matrix

try:
    import torch
except ImportError:  # pragma: no cover - exercised on CPU-only installations
    torch = None


__all__ = [
    "SB",
    "run_sb",
    "select_xi",
    "prepare_tabu_samples",
    "read_gset",
    "read_maxcut_graph",
    "calc_cut",
    "calc_ising_energy",
]

SEED = 666
XI_CANDIDATES = (0.02, 0.05, 0.08, 0.1)
WARMUP_RATIO = 0.1
XI_PILOT_BATCH = 128


def set_seed(seed):
    """Seed NumPy and PyTorch for compatibility with older callers."""

    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def _as_numpy(value):
    if torch is not None and isinstance(value, torch.Tensor):
        if value.layout != torch.strided:
            value = value.to_dense()
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _as_float(value: Any) -> float:
    if torch is not None and isinstance(value, torch.Tensor):
        return float(value.detach().cpu().item())
    return float(value)


def _scipy_csr(value) -> csr_matrix:
    if torch is not None and isinstance(value, torch.Tensor):
        tensor = value.detach().cpu()
        if tensor.layout == torch.sparse_csr:
            return csr_matrix(
                (
                    tensor.values().numpy(),
                    tensor.col_indices().numpy(),
                    tensor.crow_indices().numpy(),
                ),
                shape=tuple(tensor.shape),
            )
        if tensor.layout != torch.strided:
            tensor = tensor.to_dense()
        value = tensor.numpy()
    return csr_matrix(value, dtype=np.float64)


def _normalized_matrix(A) -> csr_matrix:
    matrix = _scipy_csr(A).astype(np.float64)
    matrix.sum_duplicates()
    matrix.setdiag(0.0)
    matrix.eliminate_zeros()
    if matrix.shape[0] != matrix.shape[1] or matrix.shape[0] < 2:
        raise ValueError("A must be a square matrix with N >= 2")
    asymmetry = matrix - matrix.T
    asymmetry.eliminate_zeros()
    if asymmetry.nnz:
        max_error = float(np.max(np.abs(asymmetry.data)))
        scale = max(1.0, float(np.max(np.abs(matrix.data))))
        if max_error > 1e-7 * scale:
            raise ValueError("A must be symmetric")
        matrix = csr_matrix(0.5 * (matrix + matrix.T))
    if matrix.nnz == 0:
        raise ValueError("A must contain nonzero off-diagonal couplings")
    return matrix


def _torch_csr(matrix: csr_matrix, device: "torch.device") -> "torch.Tensor":
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Sparse CSR tensor support.*")
        warnings.filterwarnings("ignore", message="Sparse invariant checks.*")
        return torch.sparse_csr_tensor(
            torch.as_tensor(matrix.indptr, dtype=torch.int64, device=device),
            torch.as_tensor(matrix.indices, dtype=torch.int64, device=device),
            torch.as_tensor(matrix.data, dtype=torch.float32, device=device),
            size=matrix.shape,
            dtype=torch.float32,
            device=device,
            check_invariants=False,
        )


def calc_ising_energy(J, sample, h=None):
    """Calculate Ising energy for NumPy/SciPy or PyTorch inputs."""

    if torch is not None and isinstance(sample, torch.Tensor):
        if not isinstance(J, torch.Tensor):
            matrix = _torch_csr(_scipy_csr(J).astype(np.float32), sample.device)
        else:
            matrix = J
        product = (
            matrix @ sample
            if matrix.layout == torch.strided
            else torch.sparse.mm(matrix, sample)
        )
        energy = -0.5 * torch.sum(product * sample, dim=0)
        if h is not None:
            field = h if isinstance(h, torch.Tensor) else torch.as_tensor(
                h, dtype=sample.dtype, device=sample.device
            )
            energy -= torch.sum(field.reshape(-1, 1) * sample, dim=0)
        return energy
    spins = np.asarray(sample)
    matrix = _scipy_csr(J)
    energy = -0.5 * np.sum(matrix.dot(spins) * spins, axis=0)
    if h is not None:
        energy -= np.sum(np.asarray(h).reshape(-1, 1) * spins, axis=0)
    return np.asarray(energy)


def calc_cut(J, sample, offset=None):
    """Calculate Max-Cut using the ``J=-weight`` convention."""

    energy = calc_ising_energy(J, sample)
    if offset is None:
        if torch is not None and isinstance(J, torch.Tensor):
            offset = -0.25 * J.sum()
        else:
            offset = -0.25 * float(_scipy_csr(J).sum())
    return -0.5 * energy + offset


class SB:
    """Ordinary/TESB dynamics with a common CPU/CUDA engineering layer.

    The original positional arguments are retained.  New code should prefer
    ``backend`` over ``device`` and can opt out of CUDA Graphs with
    ``cuda_graph=False``.
    """

    def __init__(
        self,
        A,
        h=None,
        tabu_samples=None,
        K=1,
        delta=1,
        dt=1.0,
        sigma=1.0,
        M=2,
        n_iter=1000,
        xi=None,
        sk=False,
        batch_size=128,
        num_tabu=1,
        device="cpu",
        backend=None,
        cuda_graph=True,
        seed=None,
        x=None,
    ):
        resolved_backend = backend or (
            "gpu-float32" if str(device).startswith("cuda") else "cpu-float32"
        )
        self._validate_scalar_parameters(
            K, delta, dt, sigma, M, n_iter, xi, batch_size, num_tabu,
            resolved_backend,
        )
        matrix = _normalized_matrix(A)
        self.N = int(matrix.shape[0])
        self.n_iter = int(n_iter)
        self.batch_size = int(batch_size)
        self.K = float(K)
        self.delta = float(delta)
        self.dt = float(dt)
        self.sigma = float(sigma)
        self.M = int(M)
        self.dm = self.dt / self.M
        self.num_tabu = int(num_tabu)
        self.sk = bool(sk)
        self.backend = resolved_backend
        self.device = "cuda" if resolved_backend == "gpu-float32" else "cpu"
        self.cuda_graph = bool(cuda_graph)
        self.seed = seed
        self.p = np.linspace(0.0, 1.0, self.n_iter, dtype=np.float32)
        self.pump = self.p

        h_numpy = None
        if h is not None:
            h_numpy = _as_numpy(h).astype(np.float64, copy=False)
            if h_numpy.size != self.N:
                raise ValueError(f"h must contain {self.N} entries")
            if not np.all(np.isfinite(h_numpy)):
                raise ValueError("h must contain only finite values")
            h_numpy = h_numpy.reshape(self.N, 1)

        tabu_numpy = None
        if self.num_tabu > 0 and tabu_samples is not None:
            tabu_numpy = _as_numpy(tabu_samples).astype(np.float32, copy=False)
            if tabu_numpy.ndim != 2 or tabu_numpy.shape[0] != self.N:
                raise ValueError(
                    f"tabu_samples must have shape ({self.N}, n_samples)"
                )
            if tabu_numpy.shape[1] < self.num_tabu:
                raise ValueError(
                    "num_tabu cannot exceed the number of tabu_samples"
                )
            if not np.all(np.isfinite(tabu_numpy)):
                raise ValueError("tabu_samples must contain only finite values")
            tabu_numpy = tabu_numpy.copy()

        if xi is None:
            if self.sk:
                normalization = float(matrix.power(2).sum())
                self.xi = 0.7 * math.sqrt(self.N - 1) / math.sqrt(normalization)
                self.xi_source = "TESB-sk-default"
            else:
                row_sum_bound = float(
                    np.max(np.abs(np.asarray(matrix.sum(axis=1)).reshape(-1)))
                )
                if row_sum_bound <= 0.0:
                    raise ValueError(
                        "ordinary SB xi default is undefined because all row sums are zero"
                    )
                self.xi = 1.0 / row_sum_bound
                self.xi_source = "ordinary-SB-row-sum-default"
        else:
            self.xi = float(xi)
            self.xi_source = "explicit"

        generator = np.random.default_rng(seed)
        if x is None:
            x_numpy = generator.uniform(
                -0.005, 0.005, size=(self.N, self.batch_size)
            ).astype(np.float32)
        else:
            x_numpy = _as_numpy(x).astype(np.float32, copy=False)
            if x_numpy.shape != (self.N, self.batch_size):
                raise ValueError(f"x must have shape {(self.N, self.batch_size)}")
            if not np.all(np.isfinite(x_numpy)):
                raise ValueError("x must contain only finite values")
            x_numpy = x_numpy.copy()
        y_numpy = generator.uniform(
            -0.005, 0.005, size=(self.N, self.batch_size)
        ).astype(np.float32)
        self._tabu_indices = (
            None
            if tabu_numpy is None
            else generator.integers(
                0,
                tabu_numpy.shape[1],
                size=(self.n_iter, self.num_tabu),
                endpoint=False,
            )
        )

        self._matrix64 = matrix
        self._matrix_cpu = matrix.astype(np.float32)
        self._j_sum = float(matrix.sum())
        self.graph_density = matrix.nnz / (self.N * (self.N - 1))
        if self.backend == "cpu-float32":
            self.A = self._matrix_cpu
            self.J = self.A
            self._dense_A = None
            self.h = None if h_numpy is None else h_numpy.astype(np.float32)
            self.tabu_samples = tabu_numpy
            self.x, self.y = x_numpy, y_numpy
        else:
            cuda_device = torch.device("cuda")
            self.A = _torch_csr(self._matrix_cpu, cuda_device)
            self.J = self.A
            self._dense_A = (
                torch.as_tensor(
                    self._matrix_cpu.toarray(),
                    dtype=torch.float32,
                    device=cuda_device,
                )
                if self.graph_density >= 0.25
                else None
            )
            self.h = (
                None
                if h_numpy is None
                else torch.as_tensor(h_numpy, dtype=torch.float32, device=cuda_device)
            )
            self.tabu_samples = (
                None
                if tabu_numpy is None
                else torch.as_tensor(
                    tabu_numpy, dtype=torch.float32, device=cuda_device
                )
            )
            self.x = torch.as_tensor(x_numpy, dtype=torch.float32, device=cuda_device)
            self.y = torch.as_tensor(y_numpy, dtype=torch.float32, device=cuda_device)
            self._tabu_indices_torch = (
                None
                if self._tabu_indices is None
                else torch.as_tensor(
                    self._tabu_indices, dtype=torch.int64, device=cuda_device
                )
            )
            self._zero = self.x.new_zeros(())

        self._initial_x = self._copy(self.x)
        self._initial_y = self._copy(self.y)
        absolute_row_bound = float(
            np.max(np.asarray(abs(matrix).sum(axis=1)).reshape(-1))
        )
        self.native_stiffness_step_index = self.dt * math.sqrt(
            self.delta + self.xi * absolute_row_bound
        )
        self.native_stiffness_within_euler_interval = (
            self.native_stiffness_step_index <= 2.0
        )
        self.runtime_info = {
            "algorithm": "Tabu-Enhanced SB",
            "variant": "TESB",
            "coupling": None,
            "integrator": "projected-symplectic-Euler",
            "graph_products_per_step": 1,
            "backend": self.backend,
            "execution": "cpu" if self.backend == "cpu-float32" else "gpu-eager",
            "N": self.N,
            "batch_size": self.batch_size,
            "n_iter": self.n_iter,
            "dt": self.dt,
            "xi": self.xi,
            "xi_source": self.xi_source,
            "sk_scaling": self.sk,
            "num_tabu": self.num_tabu,
            "tabu_samples": 0 if tabu_numpy is None else int(tabu_numpy.shape[1]),
            "native_stiffness_step_index": self.native_stiffness_step_index,
            "native_stiffness_within_euler_interval": (
                self.native_stiffness_within_euler_interval
            ),
            "graph_density": self.graph_density,
            "cuda_graph_replays": 0,
        }

    @staticmethod
    def _validate_scalar_parameters(
        K, delta, dt, sigma, M, n_iter, xi, batch_size, num_tabu, backend
    ):
        positive = {"K": K, "delta": delta, "dt": dt}
        for name, value in positive.items():
            if not math.isfinite(float(value)) or float(value) <= 0.0:
                raise ValueError(f"{name} must be a positive finite scalar")
        if not math.isfinite(float(sigma)):
            raise ValueError("sigma must be finite")
        if int(M) < 1:
            raise ValueError("M must be at least 1")
        # A complete TESB run accepts n_iter=10, whose 10% warm-up is one
        # step.  The standalone stage solver therefore intentionally permits
        # one iteration even though ordinary SB/PLSB require at least two.
        if int(n_iter) < 1 or int(batch_size) < 1:
            raise ValueError("n_iter >= 1 and batch_size >= 1 are required")
        if int(num_tabu) < 0:
            raise ValueError("num_tabu cannot be negative")
        if xi is not None and (
            not math.isfinite(float(xi)) or float(xi) <= 0.0
        ):
            raise ValueError("xi must be a positive finite scalar when provided")
        if backend not in {"cpu-float32", "gpu-float32"}:
            raise ValueError("backend must be 'cpu-float32' or 'gpu-float32'")
        if backend == "gpu-float32" and (
            torch is None or not torch.cuda.is_available()
        ):
            raise RuntimeError("gpu-float32 requires CUDA-enabled PyTorch")

    def _copy(self, value):
        if value is None:
            return None
        return value.copy() if self.backend == "cpu-float32" else value.clone()

    def initialize(self):
        """Restore the deterministic initial position and momentum."""

        self.x = self._copy(self._initial_x)
        self.y = self._copy(self._initial_y)
        return self

    def _matmul_torch(self, value):
        if self._dense_A is not None:
            return self._dense_A @ value
        return torch.sparse.mm(self.A, value)

    def _tabu_field_numpy(self, step):
        indices = self._tabu_indices[step]
        return self.tabu_samples[:, indices].mean(axis=1, keepdims=True)

    def _tabu_field_torch(self, step):
        indices = self._tabu_indices_torch[step]
        return torch.mean(self.tabu_samples[:, indices], dim=1, keepdim=True)

    def _tabu_field(self):
        """Return the first deterministic tabu mini-batch field."""

        if self.tabu_samples is None:
            raise RuntimeError("tabu_samples are not configured")
        return (
            self._tabu_field_numpy(0)
            if self.backend == "cpu-float32"
            else self._tabu_field_torch(0)
        )

    def _hard_wall(self):
        if self.backend == "cpu-float32":
            wall = np.abs(self.x) > 1.0
            self.x[wall] = np.sign(self.x[wall])
            self.y[wall] = 0.0
        else:
            wall = torch.abs(self.x) > 1.0
            torch.where(wall, torch.sign(self.x), self.x, out=self.x)
            torch.where(wall, self._zero, self.y, out=self.y)

    def _lam_numpy(self, lam):
        if lam is None:
            return np.ones(self.n_iter, dtype=np.float32)
        values = _as_numpy(lam).astype(np.float32, copy=False).reshape(-1)
        if values.size == 1:
            values = np.full(self.n_iter, values.item(), dtype=np.float32)
        if values.size != self.n_iter or not np.all(np.isfinite(values)):
            raise ValueError(f"lam must be finite and contain {self.n_iter} entries")
        return values

    def _update_sb_cpu(self, discrete, lam_values):
        x, y = self._initial_x.copy(), self._initial_y.copy()
        for step in range(self.n_iter):
            spin = np.sign(x) if discrete else x
            field = self.A.dot(spin)
            if self.h is not None:
                field += self.h
            force = -(self.delta - self.pump[step]) * x + self.xi * field
            if self.tabu_samples is not None:
                force -= self.xi * lam_values[step] * self._tabu_field_numpy(step)
            y += force * self.dt
            x += self.dt * y * self.delta
            wall = np.abs(x) > 1.0
            x[wall] = np.sign(x[wall])
            y[wall] = 0.0
        return x, y

    def _gpu_step(self, x, y, pump, lam_value, tabu_field, discrete):
        spin = torch.sign(x) if discrete else x
        field = self._matmul_torch(spin)
        if self.h is not None:
            field.add_(self.h)
        force = -(self.delta - pump) * x
        force.add_(field, alpha=self.xi)
        if tabu_field is not None:
            force.add_(tabu_field * lam_value, alpha=-self.xi)
        y.add_(force, alpha=self.dt)
        x.add_(y, alpha=self.dt * self.delta)
        wall = torch.abs(x) > 1.0
        torch.where(wall, torch.sign(x), x, out=x)
        torch.where(wall, self._zero, y, out=y)

    def _update_sb_gpu_eager(self, discrete, lam_values):
        x, y = self._initial_x.clone(), self._initial_y.clone()
        pump = torch.as_tensor(self.pump, device=x.device)
        lam_tensor = torch.as_tensor(lam_values, device=x.device)
        for step in range(self.n_iter):
            tabu_field = (
                None
                if self.tabu_samples is None
                else self._tabu_field_torch(step)
            )
            self._gpu_step(
                x, y, pump[step], lam_tensor[step], tabu_field, discrete
            )
        return x, y

    def _tabu_block_torch(self, start, length, target):
        if self.tabu_samples is None:
            return
        for offset in range(length):
            target[:, offset : offset + 1].copy_(
                self._tabu_field_torch(start + offset)
            )

    def _update_sb_gpu_graph(self, discrete, lam_values):
        x, y = self._initial_x.clone(), self._initial_y.clone()
        device = x.device
        pump = torch.as_tensor(self.pump, device=device)
        lam_tensor = torch.as_tensor(lam_values, device=device)
        self._matmul_torch(torch.sign(x) if discrete else x)
        block = min(10, self.n_iter)
        full_blocks, remainder = divmod(self.n_iter, block)
        pump_block = torch.empty(block, dtype=torch.float32, device=device)
        lam_block = torch.empty(block, dtype=torch.float32, device=device)
        pump_block.copy_(pump[:block])
        lam_block.copy_(lam_tensor[:block])
        tabu_block = (
            None
            if self.tabu_samples is None
            else torch.empty((self.N, block), dtype=torch.float32, device=device)
        )
        if tabu_block is not None:
            self._tabu_block_torch(0, block, tabu_block)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for offset in range(block):
                tabu_field = (
                    None
                    if tabu_block is None
                    else tabu_block[:, offset : offset + 1]
                )
                self._gpu_step(
                    x,
                    y,
                    pump_block[offset],
                    lam_block[offset],
                    tabu_field,
                    discrete,
                )
        x.copy_(self._initial_x)
        y.copy_(self._initial_y)
        for block_index in range(full_blocks):
            start = block_index * block
            pump_block.copy_(pump[start : start + block])
            lam_block.copy_(lam_tensor[start : start + block])
            if tabu_block is not None:
                self._tabu_block_torch(start, block, tabu_block)
            graph.replay()
        start = full_blocks * block
        for step in range(start, start + remainder):
            tabu_field = (
                None if self.tabu_samples is None else self._tabu_field_torch(step)
            )
            self._gpu_step(
                x, y, pump[step], lam_tensor[step], tabu_field, discrete
            )
        self.runtime_info["cuda_graph_replays"] = full_blocks
        self.runtime_info["execution"] = "cuda-graph"
        return x, y

    def _finish(self, x, y, elapsed, discrete, nonlinear=False):
        self.x, self.y = self._copy(x), self._copy(y)
        if self.backend == "cpu-float32":
            wall_fraction = float(np.mean(np.abs(self.x) >= 1.0 - 1e-7))
        else:
            wall_fraction = _as_float(
                torch.mean((torch.abs(self.x) >= 1.0 - 1e-7).float())
            )
        variant = "nonlinear-SB" if nonlinear else ("TE-dSB" if discrete else "TE-bSB")
        coupling = "nonlinear" if nonlinear else ("discrete" if discrete else "ballistic")
        self.runtime_info.update(
            {
                "variant": variant,
                "coupling": coupling,
                "update_seconds": float(elapsed),
                "final_wall_fraction": wall_fraction,
            }
        )

    def _update_sb(self, discrete, lam=None):
        lam_values = self._lam_numpy(lam)
        if self.backend == "gpu-float32":
            torch.cuda.synchronize()
        started = time.perf_counter()
        if self.backend == "cpu-float32":
            state = self._update_sb_cpu(discrete, lam_values)
        elif self.cuda_graph:
            state = self._update_sb_gpu_graph(discrete, lam_values)
        else:
            state = self._update_sb_gpu_eager(discrete, lam_values)
        if self.backend == "gpu-float32":
            torch.cuda.synchronize()
        self._finish(*state, time.perf_counter() - started, discrete)
        return self

    def update_b(self, lam=None):
        return self._update_sb(discrete=False, lam=lam)

    def update_d(self, lam=None):
        return self._update_sb(discrete=True, lam=lam)

    def update(self):
        """Run the legacy nonlinear SB integrator from its initial state."""

        if self.backend == "gpu-float32":
            torch.cuda.synchronize()
            x, y = self._initial_x.clone(), self._initial_y.clone()
            pump = torch.as_tensor(self.pump, device=x.device)
        else:
            x, y = self._initial_x.copy(), self._initial_y.copy()
            pump = self.pump
        started = time.perf_counter()
        for step in range(self.n_iter):
            for _ in range(self.M):
                y -= (
                    self.K * x ** 3 + (self.delta - pump[step]) * x
                ) * self.dm
                x += self.dm * y * self.delta
            coupling = (
                self.A.dot(x)
                if self.backend == "cpu-float32"
                else self._matmul_torch(x)
            )
            y += self.xi * self.dt * coupling
        if self.backend == "gpu-float32":
            torch.cuda.synchronize()
        self._finish(
            x,
            y,
            time.perf_counter() - started,
            discrete=False,
            nonlinear=True,
        )
        return self

    def spins(self, x=None):
        value = self.x if x is None else x
        if self.backend == "cpu-float32":
            result = np.sign(np.asarray(value)).astype(np.float32, copy=False)
            result[result == 0.0] = 1.0
            return result
        if not isinstance(value, torch.Tensor):
            value = torch.as_tensor(value, dtype=torch.float32, device="cuda")
        result = torch.sign(value)
        return torch.where(result == 0.0, torch.ones_like(result), result)

    def calc_energy(self, x=None):
        spins = self.spins(x)
        if self.backend == "cpu-float32":
            energy = -0.5 * np.sum(self.A.dot(spins) * spins, axis=0)
            if self.h is not None:
                energy -= np.sum(self.h * spins, axis=0)
            return np.asarray(energy)
        energy = -0.5 * torch.sum(self._matmul_torch(spins) * spins, dim=0)
        if self.h is not None:
            energy -= torch.sum(self.h * spins, dim=0)
        return energy

    def calc_cut(self, x=None, energy=None):
        if energy is not None and self.h is None:
            return -0.5 * energy - 0.25 * self._j_sum
        spins = self.spins(x)
        if self.backend == "cpu-float32":
            return (
                0.25 * np.sum(self.A.dot(spins) * spins, axis=0)
                - 0.25 * self._j_sum
            )
        return (
            0.25 * torch.sum(self._matmul_torch(spins) * spins, dim=0)
            - 0.25 * self._j_sum
        )


def run_sb(solver, mode):
    """Run ballistic or discrete dynamics and return the solver."""

    if mode == "bSB":
        return solver.update_b()
    if mode == "dSB":
        return solver.update_d()
    raise ValueError("mode must be 'bSB' or 'dSB'")


def prepare_tabu_samples(samples, scores, requested_num_tabu, minimize=False):
    """Return the warm-up tabu pool and the usable tabu count.

    TESB normally excludes the best warm-up trajectories from its tabu pool.
    If fewer samples remain than requested, tabu enhancement is disabled for
    this solve instead of passing an undersized or empty pool to the dynamics.
    """

    required = int(requested_num_tabu)
    if required < 0:
        raise ValueError("requested_num_tabu cannot be negative")
    if required == 0:
        return None, 0

    sample_array = _as_numpy(samples).astype(np.float32, copy=False)
    score_array = _as_numpy(scores).astype(np.float64, copy=False).reshape(-1)
    if sample_array.ndim != 2 or sample_array.shape[1] == 0:
        raise ValueError("samples must contain at least one trajectory")
    if sample_array.shape[1] != score_array.size:
        raise ValueError("scores must contain one value per sample")
    if not np.all(np.isfinite(sample_array)) or not np.all(np.isfinite(score_array)):
        raise ValueError("samples and scores must contain only finite values")

    best_score = score_array.min() if minimize else score_array.max()
    tabu_samples = sample_array[:, score_array != best_score].copy()
    if tabu_samples.shape[1] < required:
        return None, 0
    return tabu_samples, required


def _read_pandas_table(graph_path: Path) -> pd.DataFrame:
    """Read graph rows with pandas, including optional weight columns."""

    common_options = {
        "header": None,
        "comment": "#",
        "skipinitialspace": True,
        "encoding": "utf-8-sig",
    }
    last_error = None
    for separator, engine in ((r"\s+", "c"), (r"[\s,;]+", "python")):
        try:
            return pd.read_csv(
                graph_path,
                sep=separator,
                engine=engine,
                names=("left", "right", "weight"),
                usecols=(0, 1, 2),
                **common_options,
            )
        except EmptyDataError as error:
            raise ValueError("graph file is empty") from error
        except (ParserError, ValueError) as error:
            last_error = error

        try:
            frame = pd.read_csv(
                graph_path,
                sep=separator,
                engine=engine,
                names=("left", "right"),
                usecols=(0, 1),
                **common_options,
            )
        except EmptyDataError as error:
            raise ValueError("graph file is empty") from error
        except (ParserError, ValueError) as error:
            last_error = error
        else:
            frame["weight"] = np.nan
            return frame

    if last_error is not None:
        raise last_error
    raise ValueError("unable to parse graph file")


def read_maxcut_graph(path, graph_format="auto"):
    """Read GSET/RUD or a weighted edge list as ``A_ij = -weight_ij``."""

    if graph_format not in {"auto", "gset", "edgelist"}:
        raise ValueError("graph_format must be auto, gset, or edgelist")
    graph_path = Path(path).expanduser().resolve()
    if not graph_path.is_file():
        raise FileNotFoundError(graph_path)
    frame = _read_pandas_table(graph_path)
    if frame.empty:
        raise ValueError("graph file is empty")

    raw_left = frame["left"].astype("string").str.strip()
    candidate_mask = (
        raw_left.notna()
        & raw_left.ne("")
        & ~raw_left.str.startswith("%", na=False)
    )
    candidate_indices = np.flatnonzero(candidate_mask.to_numpy())
    if candidate_indices.size == 0:
        raise ValueError("graph file is empty")
    first_index = int(candidate_indices[0])

    left_series = pd.to_numeric(frame["left"], errors="coerce")
    right_series = pd.to_numeric(frame["right"], errors="coerce")
    raw_weight = frame["weight"]
    missing_weight = raw_weight.isna().to_numpy()
    weight_series = pd.to_numeric(raw_weight, errors="coerce")
    left = left_series.to_numpy(dtype=np.float64, na_value=np.nan)
    right = right_series.to_numpy(dtype=np.float64, na_value=np.nan)
    weights = weight_series.to_numpy(dtype=np.float64, na_value=np.nan)
    weights = np.where(missing_weight, 1.0, weights)
    valid = np.isfinite(left) & np.isfinite(right) & np.isfinite(weights)
    valid_indices = np.flatnonzero(valid)
    if valid_indices.size == 0:
        raise ValueError("graph contains no nonzero off-diagonal edges")

    is_gset = False
    vertices = declared_edges = None
    if graph_format in {"auto", "gset"} and pd.isna(raw_weight.iloc[first_index]):
        try:
            vertices = int(left[first_index])
            declared_edges = int(right[first_index])
            is_gset = vertices > 0 and declared_edges >= 0
        except (OverflowError, ValueError):
            is_gset = False
    if graph_format == "gset" and not is_gset:
        raise ValueError("invalid GSET/RUD header")

    edge_indices = valid_indices
    if is_gset:
        edge_indices = edge_indices[edge_indices != first_index]
    edge_left = left[edge_indices].astype(np.int64)
    edge_right = right[edge_indices].astype(np.int64)
    edge_weights = weights[edge_indices]
    keep = (edge_left != edge_right) & (edge_weights != 0.0)
    edge_left = edge_left[keep]
    edge_right = edge_right[keep]
    edge_weights = edge_weights[keep]

    if is_gset:
        if len(edge_weights) < declared_edges:
            raise ValueError(
                f"header declares {declared_edges} edges but {len(edge_weights)} were read"
            )
        left = edge_left[:declared_edges]
        right = edge_right[:declared_edges]
        weights = edge_weights[:declared_edges]
    else:
        left, right, weights = edge_left, edge_right, edge_weights

    if not len(weights):
        raise ValueError("graph contains no nonzero off-diagonal edges")

    if is_gset:
        if (
            left.min() < 1
            or right.min() < 1
            or left.max() > vertices
            or right.max() > vertices
        ):
            raise ValueError("GSET/RUD node identifier lies outside 1..N")
        rows, columns = left - 1, right - 1
        node_count, index_base = vertices, "one-based"
    else:
        identifiers = np.unique(np.concatenate((left, right)))
        rows, columns = np.searchsorted(identifiers, left), np.searchsorted(identifiers, right)
        node_count, index_base = int(identifiers.size), "compacted-arbitrary-ids"
    matrix = csr_matrix(
        (
            np.concatenate((-weights, -weights)),
            (np.concatenate((rows, columns)), np.concatenate((columns, rows))),
        ),
        shape=(node_count, node_count),
        dtype=np.float64,
    )
    matrix.sum_duplicates()
    matrix.setdiag(0.0)
    matrix.eliminate_zeros()
    return matrix, {
        "path": str(graph_path),
        "format": "gset" if is_gset else "edgelist",
        "vertices": node_count,
        "read_edges": int(len(weights)),
        "nonzero_undirected_edges": int(matrix.nnz // 2),
        "index_base": index_base,
    }


def read_gset(filename, negate=True):
    matrix, _ = read_maxcut_graph(filename, "gset")
    return matrix if negate else -matrix


def _solver_backend(args):
    if getattr(args, "device", None) in {"cpu", "cuda"}:
        name = args.device
    else:
        name = getattr(args, "backend", "auto")
    if name == "auto":
        return (
            "gpu-float32"
            if torch is not None and torch.cuda.is_available()
            else "cpu-float32"
        )
    return "gpu-float32" if name in {"gpu", "cuda"} else "cpu-float32"


def select_xi(J, h, tabu_samples, n_iter, offset, args):
    """Select TESB xi from the paper candidates using a deterministic pilot."""

    if args.xi is not None:
        print(f"[xi selected] fixed by --xi: {args.xi:.2f}")
        return float(args.xi)
    pilot_results = []
    print(f"[xi pilot] n_iter={n_iter}, batch={XI_PILOT_BATCH}")
    for xi in XI_CANDIDATES:
        pilot = SB(
            J,
            h=h,
            tabu_samples=tabu_samples,
            xi=xi,
            n_iter=n_iter,
            dt=args.dt,
            sk=True,
            batch_size=XI_PILOT_BATCH,
            num_tabu=args.num_tabu,
            backend=_solver_backend(args),
            cuda_graph=not getattr(args, "no_cuda_graph", False),
            seed=args.seed,
        )
        run_sb(pilot, args.mode)
        score = (
            _as_numpy(pilot.calc_cut()).reshape(-1)
            if h is None
            else _as_numpy(pilot.calc_energy()).reshape(-1)
        )
        if h is None:
            best_score, mean_score = float(score.max()), float(score.mean())
            print(f"[xi pilot] xi={xi:.2f}, best_cut={best_score}, mean_cut={mean_score}")
        else:
            best_score, mean_score = float(score.min()), float(score.mean())
            print(f"[xi pilot] xi={xi:.2f}, best_energy={best_score}, mean_energy={mean_score}")
        pilot_results.append((xi, best_score, mean_score))
    if h is None:
        selected_xi, selected_score, selected_mean = max(
            pilot_results, key=lambda item: (item[1], item[2])
        )
        print(
            f"[xi selected] xi={selected_xi:.2f}, pilot_best_cut={selected_score}, "
            f"pilot_mean_cut={selected_mean}"
        )
    else:
        selected_xi, selected_score, selected_mean = min(
            pilot_results, key=lambda item: (item[1], item[2])
        )
        print(
            f"[xi selected] xi={selected_xi:.2f}, pilot_best_energy={selected_score}, "
            f"pilot_mean_energy={selected_mean}"
        )
    return float(selected_xi)


def _argument_parser():
    parser = argparse.ArgumentParser(
        description="Run Tabu-Enhanced bSB/dSB on Max-Cut.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("graph", nargs="?", help="GSET or edge-list graph")
    parser.add_argument("--graph", dest="graph_option", help=argparse.SUPPRESS)
    parser.add_argument("--format", dest="graph_format", choices=("auto", "gset", "edgelist"), default="auto")
    parser.add_argument("--n-iter", "--n_iter", dest="n_iter", type=int, default=10000)
    parser.add_argument("--mode", choices=("bSB", "dSB"), default="dSB")
    parser.add_argument("--xi", type=float, default=None, choices=XI_CANDIDATES)
    parser.add_argument("--h", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--dt", type=float, default=1.0)
    parser.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=128)
    parser.add_argument("--num-tabu", "--num_tabu", dest="num_tabu", type=int, default=2)
    parser.add_argument("--backend", choices=("auto", "cpu", "gpu"), default="auto")
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None, help=argparse.SUPPRESS)
    parser.add_argument("--no-cuda-graph", action="store_true")
    parser.add_argument("--output", default=None, help="save best spins as .npy")
    parser.add_argument("--json", dest="json_output", default=None)
    return parser


def parse_args(argv=None):
    return _argument_parser().parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    graph_path = args.graph_option or args.graph
    if graph_path is None:
        raise ValueError("a graph path is required")
    if args.n_iter < 10:
        raise ValueError("--n-iter must be at least 10")
    matrix, graph_info = read_maxcut_graph(graph_path, args.graph_format)
    backend = _solver_backend(args)
    h = None if args.h == 0.0 else np.full(matrix.shape[0], args.h, dtype=np.float32)
    n_iter_stage1 = int(WARMUP_RATIO * args.n_iter)
    n_iter_stage2 = args.n_iter - n_iter_stage1
    print(
        f"[mode] {args.mode}: warm-up={n_iter_stage1}, "
        f"xi-pilot={n_iter_stage1}, checking={n_iter_stage2}, backend={backend}"
    )
    started = time.perf_counter()
    warmup = SB(
        matrix,
        h=h,
        n_iter=n_iter_stage1,
        xi=None,
        dt=1.0,
        sk=False,
        batch_size=XI_PILOT_BATCH,
        backend=backend,
        cuda_graph=not args.no_cuda_graph,
        seed=args.seed,
    )
    run_sb(warmup, args.mode)
    warmup_sample = _as_numpy(warmup.spins())
    warmup_score = (
        _as_numpy(warmup.calc_cut()).reshape(-1)
        if h is None
        else _as_numpy(warmup.calc_energy()).reshape(-1)
    )
    requested_num_tabu = args.num_tabu
    tabu_samples, args.num_tabu = prepare_tabu_samples(
        warmup_sample,
        warmup_score,
        requested_num_tabu=requested_num_tabu,
        minimize=h is not None,
    )
    tabu_fallback_used = args.num_tabu == 0 and requested_num_tabu > 0
    if tabu_fallback_used:
        print(
            "[tabu fallback] insufficient non-best warm-up samples; "
            "continuing with tabu enhancement disabled"
        )
    selected_xi = select_xi(
        matrix, h, tabu_samples, n_iter_stage1, -0.25 * float(matrix.sum()), args
    )
    formal_started = time.perf_counter()
    solver = SB(
        matrix,
        h=h,
        tabu_samples=tabu_samples,
        xi=selected_xi,
        n_iter=n_iter_stage2,
        dt=args.dt,
        sk=True,
        batch_size=args.batch_size,
        num_tabu=args.num_tabu,
        backend=backend,
        cuda_graph=not args.no_cuda_graph,
        seed=args.seed,
    )
    run_sb(solver, args.mode)
    total_seconds = time.perf_counter() - started
    formal_seconds = time.perf_counter() - formal_started
    scores = (
        _as_numpy(solver.calc_cut()).reshape(-1)
        if h is None
        else _as_numpy(solver.calc_energy()).reshape(-1)
    )
    selected = int(np.argmax(scores) if h is None else np.argmin(scores))
    spins = _as_numpy(solver.spins())[:, selected].astype(np.int8)
    result = {
        "variant": solver.runtime_info["variant"],
        "selected_batch_index": selected,
        "selected_cut" if h is None else "selected_energy": float(scores[selected]),
        "mean_cut" if h is None else "mean_energy": float(np.mean(scores)),
        "standard_deviation": float(np.std(scores)),
        "selected_xi": selected_xi,
        "requested_num_tabu": requested_num_tabu,
        "effective_num_tabu": args.num_tabu,
        "warmup_tabu_samples": (
            0 if tabu_samples is None else int(tabu_samples.shape[1])
        ),
        "tabu_fallback_used": tabu_fallback_used,
        "total_seconds": float(total_seconds),
        "formal_seconds": float(formal_seconds),
        "runtime_info": dict(solver.runtime_info),
    }
    if args.output:
        target = Path(args.output).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        np.save(target, spins)
        result["spin_output"] = str(target.resolve())
    payload = {
        "graph": graph_info,
        "warmup_runtime_info": dict(warmup.runtime_info),
        "result": result,
    }
    objective = "selected_cut" if h is None else "selected_energy"
    mean = "mean_cut" if h is None else "mean_energy"
    print(
        f"{result['variant']}: best={result[objective]:.9g}, "
        f"mean={result[mean]:.9g}, xi={selected_xi:.9g}, "
        f"seconds={formal_seconds:.6f}"
    )
    if args.json_output:
        json_path = Path(args.json_output).expanduser()
        json_path.parent.mkdir(parents=True, exist_ok=True)
        with json_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
    return payload


if __name__ == "__main__":
    main()
