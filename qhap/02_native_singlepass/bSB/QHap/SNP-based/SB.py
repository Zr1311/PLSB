"""Production-oriented ballistic and discrete Simulated Bifurcation.

The numerical dynamics are the ordinary bSB/dSB equations.  The surrounding
engineering follows ``algorithm/PLSB/PLSB_v3/PLSB.py``: validated sparse
inputs, deterministic CPU/CUDA float32 backends, repeatable updates, optional
CUDA Graph execution, runtime metadata, robust graph input and a standalone
CLI.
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
from coupling_product import coupling_product

try:
    import torch
except ImportError:  # pragma: no cover - exercised on CPU-only installations
    torch = None

_INSTALL_TORCH = torch is not None and torch.cuda.is_available()


__all__ = [
    "SB",
    "BSB",
    "DSB",
    "DT_CANDIDATES",
    "select_dt",
    "read_gset",
    "read_maxcut_graph",
]

SEED = 666
DT_CANDIDATES = (0.25, 0.5, 0.75, 1.0, 1.25)
DT_PILOT_BATCH = 128
DT_PILOT_RATIO = 0.1


def set_seed(seed):
    """Seed NumPy and PyTorch for compatibility with older callers."""

    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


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


def _as_float(value: Any) -> float:
    if torch is not None and isinstance(value, torch.Tensor):
        return float(value.detach().cpu().item())
    return float(value)


def _normalized_matrix(J) -> csr_matrix:
    matrix = csr_matrix(J, dtype=np.float64)
    matrix.sum_duplicates()
    matrix.setdiag(0.0)
    matrix.eliminate_zeros()
    if matrix.shape[0] != matrix.shape[1] or matrix.shape[0] < 2:
        raise ValueError("J must be a square matrix with N >= 2")
    asymmetry = matrix - matrix.T
    asymmetry.eliminate_zeros()
    if asymmetry.nnz:
        max_error = float(np.max(np.abs(asymmetry.data)))
        scale = max(1.0, float(np.max(np.abs(matrix.data))))
        if max_error > 1e-7 * scale:
            raise ValueError("J must be symmetric")
        matrix = csr_matrix(0.5 * (matrix + matrix.T))
    if matrix.nnz == 0:
        raise ValueError("J must contain nonzero off-diagonal couplings")
    return matrix


class SB:
    """Dynamics core shared by ballistic and discrete SB.

    Existing constructor arguments remain valid.  ``cuda_graph`` and ``seed``
    provide the same execution controls as PLSB v3.
    """

    variant = "SB"
    coupling_mode = "ballistic"

    def __init__(
        self,
        J,
        h=None,
        x=None,
        n_iter: int = 1000,
        batch_size: int = 1,
        dt: float = 1.0,
        xi: float | None = None,
        backend: str = "cpu-float32",
        cuda_graph: bool = True,
        seed: int | None = None,
    ):
        self._validate_scalar_parameters(n_iter, batch_size, dt, xi, backend)
        matrix = _normalized_matrix(J)

        self.N = int(matrix.shape[0])
        self.n_iter = int(n_iter)
        self.batch_size = int(batch_size)
        self.dt = float(dt)
        self.delta = 1.0
        self.backend = backend
        self.cuda_graph = bool(cuda_graph)
        self.seed = seed

        h_numpy = None
        if h is not None:
            h_numpy = np.asarray(h, dtype=np.float64)
            if h_numpy.size != self.N:
                raise ValueError(f"h must contain {self.N} entries")
            if not np.all(np.isfinite(h_numpy)):
                raise ValueError("h must contain only finite values")
            h_numpy = h_numpy.reshape(self.N, 1)

        frobenius_squared = float(matrix.power(2).sum())
        field_squared = 0.0 if h_numpy is None else float(np.square(h_numpy).sum())
        if xi is None:
            normalization = frobenius_squared + 0.5 * field_squared
            self.xi = 0.5 * math.sqrt(self.N - 1) / math.sqrt(normalization)
            self.xi_source = "SB-rms-default"
        else:
            self.xi = float(xi)
            self.xi_source = "explicit"

        absolute_row_sums = np.asarray(abs(matrix).sum(axis=1)).reshape(-1)
        absolute_row_bound = float(np.max(absolute_row_sums))
        self.native_stiffness_step_index = self.dt * math.sqrt(
            1.0 + self.xi * absolute_row_bound
        )
        self.native_stiffness_within_euler_interval = (
            self.native_stiffness_step_index <= 2.0
        )

        self.p = np.linspace(0.0, 1.0, self.n_iter, dtype=np.float32)
        self.pump = self.p
        generator = np.random.default_rng(seed)
        if x is None:
            x_numpy = generator.uniform(
                -0.01, 0.01, size=(self.N, self.batch_size)
            ).astype(np.float32)
        else:
            x_numpy = np.asarray(x, dtype=np.float32)
            if x_numpy.shape != (self.N, self.batch_size):
                raise ValueError(f"x must have shape {(self.N, self.batch_size)}")
            if not np.all(np.isfinite(x_numpy)):
                raise ValueError("x must contain only finite values")
            x_numpy = x_numpy.copy()
        y_numpy = generator.uniform(
            -0.01, 0.01, size=(self.N, self.batch_size)
        ).astype(np.float32)

        self._matrix64 = matrix
        self._matrix_cpu = matrix.astype(np.float32)
        self._j_sum = float(matrix.sum())
        self.graph_density = matrix.nnz / (self.N * (self.N - 1))
        if backend == "cpu-float32":
            self.J = self._matrix_cpu
            self._dense_J = None
            self.h = None if h_numpy is None else h_numpy.astype(np.float32)
            self.x = x_numpy
            self.y = y_numpy
        else:
            device = torch.device("cuda")
            self.J = _torch_csr(self._matrix_cpu, device)
            self._dense_J = (
                torch.as_tensor(
                    self._matrix_cpu.toarray(), dtype=torch.float32, device=device
                )
                if self.graph_density >= 0.25
                else None
            )
            self.h = (
                None
                if h_numpy is None
                else torch.as_tensor(h_numpy, dtype=torch.float32, device=device)
            )
            self.x = torch.as_tensor(x_numpy, dtype=torch.float32, device=device)
            self.y = torch.as_tensor(y_numpy, dtype=torch.float32, device=device)
            self._zero = self.x.new_zeros(())

        self._initial_x = self._copy(self.x)
        self._initial_y = self._copy(self.y)
        self.runtime_info = {
            "algorithm": "Simulated Bifurcation",
            "variant": self.variant,
            "coupling": self.coupling_mode,
            "integrator": "projected-symplectic-Euler",
            "graph_products_per_step": 1,
            "backend": self.backend,
            "execution": "cpu" if backend == "cpu-float32" else "gpu-eager",
            "N": self.N,
            "batch_size": self.batch_size,
            "n_iter": self.n_iter,
            "dt": self.dt,
            "dt_source": "explicit",
            "xi": self.xi,
            "xi_source": self.xi_source,
            "native_stiffness_step_index": self.native_stiffness_step_index,
            "native_stiffness_within_euler_interval": (
                self.native_stiffness_within_euler_interval
            ),
            "graph_density": self.graph_density,
            "cuda_graph_replays": 0,
        }

    @staticmethod
    def _validate_scalar_parameters(n_iter, batch_size, dt, xi, backend):
        if int(n_iter) < 2 or int(batch_size) < 1:
            raise ValueError("n_iter >= 2 and batch_size >= 1 are required")
        if not math.isfinite(float(dt)) or float(dt) <= 0.0:
            raise ValueError("dt must be a positive finite scalar")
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

    def initialize(self):
        """Restore the deterministic initial position and momentum."""

        self.x = self._copy(self._initial_x)
        self.y = self._copy(self._initial_y)
        return self

    def _copy(self, value):
        if value is None:
            return None
        return value.copy() if self.backend == "cpu-float32" else value.clone()

    def _coupling_numpy(self, x):
        return np.sign(x) if self.coupling_mode == "discrete" else x

    def _coupling_torch(self, x):
        return torch.sign(x) if self.coupling_mode == "discrete" else x

    def _matmul_torch(self, value):
        if self._dense_J is not None:
            return self._dense_J @ value
        return coupling_product(self.J, value)

    def _finish(self, x, y, elapsed):
        self.x, self.y = self._copy(x), self._copy(y)
        if self.backend == "cpu-float32":
            wall_fraction = float(np.mean(np.abs(self.x) >= 1.0 - 1e-7))
        else:
            wall_fraction = _as_float(
                torch.mean((torch.abs(self.x) >= 1.0 - 1e-7).float())
            )
        self.runtime_info.update(
            {"update_seconds": float(elapsed), "final_wall_fraction": wall_fraction}
        )

    def _update_cpu(self):
        x = self._initial_x.copy()
        y = self._initial_y.copy()
        for step in range(self.n_iter):
            field = self.J.dot(self._coupling_numpy(x))
            if self.h is not None:
                field += self.h
            force = -(1.0 - self.pump[step]) * x + self.xi * field
            y += self.dt * force
            x += self.dt * y
            wall = np.abs(x) > 1.0
            x[wall] = np.sign(x[wall])
            y[wall] = 0.0
        return x, y

    def _gpu_step(self, x, y, pump):
        field = self._matmul_torch(self._coupling_torch(x))
        if self.h is not None:
            field.add_(self.h)
        force = -(1.0 - pump) * x
        force.add_(field, alpha=self.xi)
        y.add_(force, alpha=self.dt)
        x.add_(y, alpha=self.dt)
        wall = torch.abs(x) > 1.0
        torch.where(wall, torch.sign(x), x, out=x)
        torch.where(wall, self._zero, y, out=y)

    def _update_gpu_eager(self):
        x = self._initial_x.clone()
        y = self._initial_y.clone()
        pump = torch.as_tensor(self.pump, device=x.device)
        for step in range(self.n_iter):
            self._gpu_step(x, y, pump[step])
        return x, y

    def _update_gpu_graph(self):
        x = self._initial_x.clone()
        y = self._initial_y.clone()
        device = x.device
        pump = torch.as_tensor(self.pump, device=device)
        self._matmul_torch(self._coupling_torch(x))
        block = min(10, self.n_iter)
        full_blocks, remainder = divmod(self.n_iter, block)
        pump_block = torch.empty(block, dtype=torch.float32, device=device)
        pump_block.copy_(pump[:block])

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for offset in range(block):
                self._gpu_step(x, y, pump_block[offset])
        x.copy_(self._initial_x)
        y.copy_(self._initial_y)
        for block_index in range(full_blocks):
            start = block_index * block
            pump_block.copy_(pump[start : start + block])
            graph.replay()
        start = full_blocks * block
        for step in range(start, start + remainder):
            self._gpu_step(x, y, pump[step])
        self.runtime_info["cuda_graph_replays"] = full_blocks
        self.runtime_info["execution"] = "cuda-graph"
        return x, y

    def update(self):
        """Run one trajectory population from the saved initial state."""

        if self.backend == "gpu-float32":
            torch.cuda.synchronize()
        started = time.perf_counter()
        if self.backend == "cpu-float32":
            state = self._update_cpu()
        elif self.cuda_graph:
            state = self._update_gpu_graph()
        else:
            state = self._update_gpu_eager()
        if self.backend == "gpu-float32":
            torch.cuda.synchronize()
        self._finish(*state, time.perf_counter() - started)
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
            energy = -0.5 * np.sum(self.J.dot(spins) * spins, axis=0)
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
                0.25 * np.sum(self.J.dot(spins) * spins, axis=0)
                - 0.25 * self._j_sum
            )
        return (
            0.25 * torch.sum(self._matmul_torch(spins) * spins, dim=0)
            - 0.25 * self._j_sum
        )


class BSB(SB):
    """Ballistic SB with continuous coupling ``Jx``."""

    variant = "bSB"
    coupling_mode = "ballistic"


class DSB(SB):
    """Discrete SB with coupling ``J sign(x)``."""

    variant = "dSB"
    coupling_mode = "discrete"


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


def read_maxcut_graph(path, graph_format: str = "auto"):
    """Read GSET/RUD or a weighted edge list as ``J_ij = -weight_ij``."""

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
    """Backward-compatible GSET reader."""

    matrix, _ = read_maxcut_graph(filename, "gset")
    return matrix if negate else -matrix


def to_numpy(value):
    if torch is not None and isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _resolve_backend(name: str) -> str:
    if name == "auto":
        return (
            "gpu-float32"
            if torch is not None and torch.cuda.is_available()
            else "cpu-float32"
        )
    if name in {"gpu", "cuda", "gpu-float32"}:
        return "gpu-float32"
    return "cpu-float32"


def select_dt(J, h, args, solver_class=None):
    """Select ``dt`` from the candidate values using a deterministic pilot.

    An explicitly supplied ``--dt`` is returned unchanged.  Otherwise, each
    candidate is evaluated with the same initial population and the candidate
    with the best best-of-batch objective is selected, using the mean objective
    as the tie-breaker.
    """

    if args.dt is not None:
        print(f"[dt selected] fixed by --dt: {args.dt:.2f}")
        return float(args.dt)

    if solver_class is None:
        solver_class = {
            "bSB": BSB,
            "dSB": DSB,
        }.get(getattr(args, "mode", "dSB"))
        if solver_class is None:
            raise ValueError("solver_class is required when mode is 'both'")

    backend_name = getattr(args, "device", None) or getattr(
        args, "backend", "auto"
    )
    backend = _resolve_backend(backend_name)
    pilot_n_iter = max(2, int(DT_PILOT_RATIO * args.n_iter))
    pilot_results = []
    print(f"[dt pilot] n_iter={pilot_n_iter}, batch={DT_PILOT_BATCH}")
    for dt in DT_CANDIDATES:
        pilot = solver_class(
            J,
            h=h,
            n_iter=pilot_n_iter,
            batch_size=DT_PILOT_BATCH,
            dt=dt,
            xi=getattr(args, "xi", None),
            backend=backend,
            cuda_graph=not getattr(args, "no_cuda_graph", False),
            seed=getattr(args, "seed", SEED),
        ).update()
        score = (
            to_numpy(pilot.calc_cut()).reshape(-1)
            if h is None
            else to_numpy(pilot.calc_energy()).reshape(-1)
        )
        if h is None:
            best_score, mean_score = float(score.max()), float(score.mean())
            print(
                f"[dt pilot] dt={dt:.2f}, best_cut={best_score}, "
                f"mean_cut={mean_score}"
            )
        else:
            best_score, mean_score = float(score.min()), float(score.mean())
            print(
                f"[dt pilot] dt={dt:.2f}, best_energy={best_score}, "
                f"mean_energy={mean_score}"
            )
        pilot_results.append((dt, best_score, mean_score))

    if h is None:
        selected_dt, selected_score, selected_mean = max(
            pilot_results, key=lambda item: (item[1], item[2])
        )
        print(
            f"[dt selected] dt={selected_dt:.2f}, "
            f"pilot_best_cut={selected_score}, pilot_mean_cut={selected_mean}"
        )
    else:
        selected_dt, selected_score, selected_mean = min(
            pilot_results, key=lambda item: (item[1], item[2])
        )
        print(
            f"[dt selected] dt={selected_dt:.2f}, "
            f"pilot_best_energy={selected_score}, pilot_mean_energy={selected_mean}"
        )
    return float(selected_dt)


def _argument_parser():
    parser = argparse.ArgumentParser(
        description="Run standalone ballistic/discrete SB on Max-Cut.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("graph", nargs="?", help="GSET or edge-list graph")
    parser.add_argument("--graph", dest="graph_option", help=argparse.SUPPRESS)
    parser.add_argument("--format", dest="graph_format", choices=("auto", "gset", "edgelist"), default="auto")
    parser.add_argument("--mode", "--variant", choices=("bSB", "dSB", "both"), default="dSB")
    parser.add_argument("--backend", choices=("auto", "cpu", "gpu"), default="auto")
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None, help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--n-iter", "--n_iter", dest="n_iter", type=int, default=10000)
    parser.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=128)
    parser.add_argument("--dt", type=float, default=None, choices=DT_CANDIDATES)
    parser.add_argument("--xi", type=float, default=None)
    parser.add_argument("--h", type=float, default=0.0, help="uniform external Ising field")
    parser.add_argument("--no-cuda-graph", action="store_true")
    parser.add_argument("--output", default=None, help="save best spins as .npy")
    parser.add_argument("--json", dest="json_output", default=None)
    return parser


def parse_args(argv=None):
    return _argument_parser().parse_args(argv)


def _run_variant(solver_class, matrix, h, args):
    backend_name = args.device if args.device is not None else args.backend
    selected_dt = select_dt(matrix, h, args, solver_class=solver_class)
    dt_source = "explicit" if args.dt is not None else "pilot"
    solver = solver_class(
        matrix,
        h=h,
        n_iter=args.n_iter,
        batch_size=args.batch_size,
        dt=selected_dt,
        xi=args.xi,
        backend=_resolve_backend(backend_name),
        cuda_graph=not args.no_cuda_graph,
        seed=args.seed,
    ).update()
    solver.runtime_info["dt_source"] = dt_source
    energies = to_numpy(solver.calc_energy()).reshape(-1)
    if h is None:
        scores = to_numpy(solver.calc_cut(energy=solver.calc_energy())).reshape(-1)
        selected = int(np.argmax(scores))
        selected_score = float(scores[selected])
    else:
        scores = energies
        selected = int(np.argmin(scores))
        selected_score = float(scores[selected])
    spins = to_numpy(solver.spins())[:, selected].astype(np.int8)
    return {
        "variant": solver.variant,
        "selected_batch_index": selected,
        "selected_cut" if h is None else "selected_energy": selected_score,
        "mean_cut" if h is None else "mean_energy": float(np.mean(scores)),
        "standard_deviation": float(np.std(scores)),
        "selected_dt": selected_dt,
        "spins": spins,
        "runtime_info": dict(solver.runtime_info),
    }


def main(argv=None):
    args = parse_args(argv)
    graph_path = args.graph_option or args.graph
    if graph_path is None:
        raise ValueError("a graph path is required")
    matrix, graph_info = read_maxcut_graph(graph_path, args.graph_format)
    h = None if args.h == 0.0 else np.full(matrix.shape[0], args.h, dtype=np.float32)
    classes = {"bSB": [BSB], "dSB": [DSB], "both": [BSB, DSB]}[args.mode]
    results = []
    for solver_class in classes:
        result = _run_variant(solver_class, matrix, h, args)
        spins = result.pop("spins")
        if args.output:
            base = Path(args.output).expanduser()
            target = base if len(classes) == 1 else base.with_name(f"{base.stem}_{result['variant']}{base.suffix}")
            target.parent.mkdir(parents=True, exist_ok=True)
            np.save(target, spins)
            result["spin_output"] = str(target.resolve())
        results.append(result)
        objective = "selected_cut" if h is None else "selected_energy"
        mean = "mean_cut" if h is None else "mean_energy"
        print(
            f"{result['variant']}: best={result[objective]:.9g}, "
            f"mean={result[mean]:.9g}, xi={result['runtime_info']['xi']:.9g}, "
            f"seconds={result['runtime_info']['update_seconds']:.6f}"
        )
    payload = {"graph": graph_info, "results": results}
    if args.json_output:
        json_path = Path(args.json_output).expanduser()
        json_path.parent.mkdir(parents=True, exist_ok=True)
        with json_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
    return payload


if __name__ == "__main__":
    main()
