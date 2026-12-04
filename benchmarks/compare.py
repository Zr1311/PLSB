"""Benchmark the six SB variants on every instance under ``data/benchmarks``.

Each recorded run is one independent invocation of an algorithm's existing
batched solver interface.  Max-Cut instances are maximized; the locally
sign-normalized Beasley QUBO instances are converted to Ising form and their
negated OR-Library objective is minimized.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import fnmatch
import importlib.util
import io
import math
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


# Keep project paths and externally supplied reference values in one place.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_DATA_DIR = PROJECT_ROOT / "data/benchmarks"
RESULTS_DIR = PROJECT_ROOT / "outputs/benchmark"
ALGORITHM_FILES = {
    "PLSB": PROJECT_ROOT / "solvers/PLSB.py",
    "SB": PROJECT_ROOT / "solvers/SB.py",
    "TESB": PROJECT_ROOT / "solvers/tesb.py",
}
ALGORITHMS = ("PLbSB", "PLdSB", "bSB", "dSB", "TEbSB", "TEdSB")

with (PROJECT_ROOT / "data/benchmark_targets.csv").open(encoding="utf-8", newline="") as stream:
    _targets = list(csv.DictReader(stream))
REFERENCE_VALUES = {row["instance"].lower(): int(row["best_known"]) for row in _targets}
MAIN_TABLE_INSTANCES = [row["instance"] for row in _targets if row["main_table"] == "1"]


@dataclass(frozen=True)
class Problem:
    dataset: str
    instance: str
    path: Path
    problem_type: str
    sense: str
    matrix: csr_matrix
    field: np.ndarray | None
    offset: float
    reference: float | None

    @property
    def size(self) -> int:
        return int(self.matrix.shape[0])


@dataclass(frozen=True)
class RunConfig:
    n_iter: int = 10000
    batch_size: int = 128
    backend: str = "auto"
    no_cuda_graph: bool = False
    verbose: bool = False


_MODULE_CACHE: dict[str, ModuleType] = {}


def _load_module(label: str) -> ModuleType:
    if label in _MODULE_CACHE:
        return _MODULE_CACHE[label]
    path = ALGORITHM_FILES[label]
    if not path.is_file():
        raise FileNotFoundError(f"algorithm module not found: {path}")
    spec = importlib.util.spec_from_file_location(f"sb_compare_{label.lower()}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load algorithm module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _MODULE_CACHE[label] = module
    return module


def _natural_key(value: str) -> list[object]:
    import re

    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", value)]


def reference_for(instance: str | Path) -> float | None:
    """Return the supplied BKS/optimum, or ``None`` when it is unknown."""

    key = Path(str(instance)).stem.lower()
    value = REFERENCE_VALUES.get(key)
    return None if value is None else float(value)


def classify_instance(path: Path) -> tuple[str, str, str]:
    """Return ``(dataset, problem_type, sense)`` from the directory."""

    parents = {part.lower() for part in path.parts}
    if "beasley" in parents:
        return "Beasley", "Beasley QUBO", "min"
    if "gset_benchmark" in parents:
        return "GSet", "Max-Cut", "max"
    if "k2000" in parents:
        return "K2000", "Max-Cut", "max"
    return path.parent.name or "Unknown", "Max-Cut", "max"


def discover_instances(
    test_data_dir: Path,
    patterns: Sequence[str] | None = None,
) -> list[Path]:
    """Recursively discover regular, non-hidden test files."""

    root = test_data_dir.expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"test data directory not found: {root}")
    candidates = [
        path for path in root.rglob("*")
        if path.is_file() and not any(part.startswith(".") for part in path.relative_to(root).parts)
    ]
    if patterns:
        normalized = [item for value in patterns for item in value.split(",") if item]
        candidates = [
            path for path in candidates
            if any(
                fnmatch.fnmatch(path.name, pattern)
                or fnmatch.fnmatch(path.stem, pattern)
                or fnmatch.fnmatch(path.relative_to(root).as_posix(), pattern)
                for pattern in normalized
            )
        ]
    return sorted(candidates, key=lambda path: _natural_key(path.relative_to(root).as_posix()))


def read_beasley_qubo(path: Path) -> tuple[csr_matrix, np.ndarray, float, int]:
    """Convert an OR-Library sparse QUBO to the solvers' Ising convention.

    The sparse files store one triangle of a symmetric ``Q``.  Therefore an
    off-diagonal entry contributes ``2*Q[i,j]*x[i]*x[j]`` to ``x.T@Q@x``.
    The local benchmark files store the negated OR-Library coefficients so
    maximization is represented as minimization.  For ``x = (1 - s) / 2``,
    the local QUBO value equals
    ``-0.5*s.T@J@s - h.T@s + offset``.
    """

    rows = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line and not line.startswith(("#", "%")):
                rows.append(line.split())
    if not rows or len(rows[0]) < 2:
        raise ValueError("missing Beasley QUBO header")
    size, declared_terms = int(rows[0][0]), int(rows[0][1])
    if size < 2 or declared_terms < 1:
        raise ValueError("invalid Beasley QUBO dimensions")
    if len(rows) - 1 != declared_terms:
        raise ValueError(
            f"header declares {declared_terms} terms but {len(rows) - 1} were read"
        )

    diagonal = np.zeros(size, dtype=np.float64)
    pairs: dict[tuple[int, int], float] = {}
    for columns in rows[1:]:
        if len(columns) < 3:
            raise ValueError("QUBO term must contain i, j, and value")
        left, right = int(columns[0]) - 1, int(columns[1]) - 1
        value = float(columns[2])
        if not (0 <= left < size and 0 <= right < size):
            raise ValueError("QUBO index lies outside 1..N")
        if not math.isfinite(value):
            raise ValueError("QUBO contains a non-finite coefficient")
        if left == right:
            diagonal[left] += value
        else:
            key = (min(left, right), max(left, right))
            pairs[key] = pairs.get(key, 0.0) + value

    field = 0.5 * diagonal
    offset = 0.5 * float(diagonal.sum())
    matrix_rows: list[int] = []
    matrix_columns: list[int] = []
    matrix_values: list[float] = []
    for (left, right), value in pairs.items():
        # x.T@Q@x counts a symmetric off-diagonal coefficient twice.
        half = 0.5 * value
        field[left] += half
        field[right] += half
        offset += half
        coupling = -half
        matrix_rows.extend((left, right))
        matrix_columns.extend((right, left))
        matrix_values.extend((coupling, coupling))
    matrix = csr_matrix(
        (matrix_values, (matrix_rows, matrix_columns)),
        shape=(size, size),
        dtype=np.float64,
    )
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    if matrix.nnz == 0:
        raise ValueError("QUBO has no nonzero pairwise terms")
    return matrix, field, offset, size


def load_problem(path: Path) -> Problem:
    dataset, problem_type, sense = classify_instance(path)
    if sense == "min":
        matrix, field, offset, _ = read_beasley_qubo(path)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", pd.errors.DtypeWarning)
            matrix, _ = _load_module("PLSB").read_maxcut_graph(path, "auto")
        field, offset = None, 0.0
    return Problem(
        dataset=dataset,
        instance=path.stem,
        path=path,
        problem_type=problem_type,
        sense=sense,
        matrix=matrix,
        field=field,
        offset=offset,
        reference=reference_for(path.name),
    )


def ising_objectives(
    matrix: csr_matrix,
    field: np.ndarray | None,
    offset: float,
    spins: np.ndarray,
) -> np.ndarray:
    values = np.asarray(spins, dtype=np.float64)
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    energies = -0.5 * np.sum(matrix.dot(values) * values, axis=0)
    if field is not None:
        energies -= np.sum(np.asarray(field).reshape(-1, 1) * values, axis=0)
    return np.asarray(energies + offset, dtype=np.float64)


def problem_objectives(problem: Problem, spins: np.ndarray) -> np.ndarray:
    energies = ising_objectives(problem.matrix, problem.field, problem.offset, spins)
    if problem.sense == "min":
        return energies
    return -0.5 * energies - 0.25 * float(problem.matrix.sum())


def _best_objective(problem: Problem, spins: np.ndarray) -> float:
    values = problem_objectives(problem, spins)
    selected = np.min(values) if problem.sense == "min" else np.max(values)
    selected = float(selected)
    rounded = round(selected)
    return (
        float(rounded)
        if math.isclose(selected, rounded, rel_tol=0.0, abs_tol=1e-7)
        else selected
    )


def objective_gap(objective: float, reference: float | None, sense: str) -> float:
    if reference is None or not math.isfinite(objective):
        return math.nan
    return reference - objective if sense == "max" else objective - reference


def objective_hit(
    objective: float,
    reference: float | None,
    sense: str,
    tolerance: float = 1e-6,
) -> bool | None:
    if reference is None or not math.isfinite(objective):
        return None
    if sense == "max":
        return objective >= reference - tolerance
    return objective <= reference + tolerance


def calculate_tts(
    hits: int | None,
    runs: int,
    average_time: float,
    target_probability: float = 0.99,
) -> float:
    if hits is None:
        return math.nan
    probability = hits / runs
    if probability <= 0.0:
        return math.inf
    if probability >= 1.0:
        return average_time
    return average_time * math.log(1.0 - target_probability) / math.log(1.0 - probability)


def summarize_runs(
    objectives: Sequence[float],
    runtimes: Sequence[float],
    runs: int,
    reference: float | None,
    sense: str,
    target_probability: float,
    tolerance: float = 1e-6,
) -> dict[str, float | int]:
    values = np.asarray(objectives, dtype=np.float64)
    times = np.asarray(runtimes, dtype=np.float64)
    average_time = float(np.mean(times)) if times.size else math.nan
    total_time = float(np.sum(times)) if times.size else 0.0
    if values.size:
        best = float(np.max(values) if sense == "max" else np.min(values))
        worst = float(np.min(values) if sense == "max" else np.max(values))
        mean = float(np.mean(values))
        # Population standard deviation describes the complete set of runs.
        std = float(np.std(values, ddof=0))
    else:
        best = mean = std = worst = math.nan

    if reference is None:
        hits: int | None = None
        hit_rate = gap = mean_gap = tts = math.nan
    else:
        hits = sum(
            bool(objective_hit(float(value), reference, sense, tolerance))
            for value in values
        )
        hit_rate = 100.0 * hits / runs
        gap = objective_gap(best, reference, sense)
        mean_gap = objective_gap(mean, reference, sense)
        tts = calculate_tts(hits, runs, average_time, target_probability)

    return {
        "Runs": int(runs),
        "Reference": math.nan if reference is None else float(reference),
        "Best": best,
        "Mean": mean,
        "Std": std,
        "Worst": worst,
        "Hits": math.nan if hits is None else int(hits),
        "Hit Rate (%)": hit_rate,
        "Avg Time (s)": average_time,
        "Std Time (s)": float(np.std(times, ddof=0)) if times.size else math.nan,
        "Total Time (s)": total_time,
        "TTS (s)": tts,
        "Gap": gap,
        "Mean Gap": mean_gap,
    }


def _output_context(verbose: bool):
    return contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())


def _run_plsb(
    problem: Problem,
    algorithm: str,
    seed: int,
    config: RunConfig,
) -> tuple[np.ndarray, dict[str, object]]:
    module = _load_module("PLSB")
    solver_class = module.PLBSB if algorithm == "PLbSB" else module.PLDSB
    backend = module.resolve_backend(config.backend)
    solver = solver_class(
        problem.matrix,
        h=problem.field,
        n_iter=config.n_iter,
        batch_size=config.batch_size,
        dt=None,
        xi=None,
        spectral_gain=None,
        auto_parameters=True,
        phase_lead="portfolio",
        backend=backend,
        cuda_graph=not config.no_cuda_graph,
        seed=seed,
    ).update()
    metadata = {
        "Execution Mode": "native",
        "Requested Num Tabu": math.nan,
        "Effective Num Tabu": math.nan,
        "Selected xi": float(solver.xi),
        "Selected dt": float(solver.dt),
    }
    return module.as_numpy(solver.spins()), metadata


def _run_sb(
    problem: Problem,
    algorithm: str,
    seed: int,
    config: RunConfig,
) -> tuple[np.ndarray, dict[str, object]]:
    module = _load_module("SB")
    solver_class = module.BSB if algorithm == "bSB" else module.DSB
    args = SimpleNamespace(
        mode=algorithm,
        backend=config.backend,
        device=None,
        seed=seed,
        n_iter=config.n_iter,
        batch_size=config.batch_size,
        dt=None,
        xi=None,
        no_cuda_graph=config.no_cuda_graph,
    )
    selected_dt = module.select_dt(
        problem.matrix, problem.field, args, solver_class=solver_class
    )
    solver = solver_class(
        problem.matrix,
        h=problem.field,
        n_iter=config.n_iter,
        batch_size=config.batch_size,
        dt=selected_dt,
        xi=None,
        backend=module._resolve_backend(config.backend),
        cuda_graph=not config.no_cuda_graph,
        seed=seed,
    ).update()
    metadata = {
        "Execution Mode": "native",
        "Requested Num Tabu": math.nan,
        "Effective Num Tabu": math.nan,
        "Selected xi": float(solver.xi),
        "Selected dt": float(selected_dt),
    }
    # Return every trajectory so all six algorithms use the same float64
    # objective recomputation when selecting the best batch member.
    return module.to_numpy(solver.spins()), metadata


def _run_tesb(
    problem: Problem,
    algorithm: str,
    seed: int,
    config: RunConfig,
) -> tuple[np.ndarray, dict[str, object]]:
    """Use TESB's public dynamics and xi-selection helpers with vector fields."""

    module = _load_module("TESB")
    mode = "bSB" if algorithm == "TEbSB" else "dSB"
    args = SimpleNamespace(
        mode=mode,
        backend=config.backend,
        device=None,
        seed=seed,
        n_iter=config.n_iter,
        batch_size=config.batch_size,
        xi=None,
        dt=1.0,
        num_tabu=2,
        no_cuda_graph=config.no_cuda_graph,
    )
    backend = module._solver_backend(args)
    warmup_iterations = int(module.WARMUP_RATIO * config.n_iter)
    formal_iterations = config.n_iter - warmup_iterations

    warmup = module.SB(
        problem.matrix,
        h=problem.field,
        n_iter=warmup_iterations,
        xi=None,
        dt=1.0,
        sk=False,
        batch_size=module.XI_PILOT_BATCH,
        backend=backend,
        cuda_graph=not config.no_cuda_graph,
        seed=seed,
    )
    module.run_sb(warmup, mode)
    warmup_spins = module._as_numpy(warmup.spins())
    warmup_scores = problem_objectives(problem, warmup_spins)
    requested_num_tabu = args.num_tabu
    tabu_samples, args.num_tabu = module.prepare_tabu_samples(
        warmup_spins,
        warmup_scores,
        requested_num_tabu=requested_num_tabu,
        minimize=problem.sense == "min",
    )
    fallback_used = args.num_tabu == 0 and requested_num_tabu > 0
    if fallback_used:
        print(
            "[tabu fallback] insufficient non-best warm-up samples; "
            "continuing with tabu enhancement disabled"
        )
    selected_xi = module.select_xi(
        problem.matrix,
        problem.field,
        tabu_samples,
        warmup_iterations,
        -0.25 * float(problem.matrix.sum()),
        args,
    )
    solver = module.SB(
        problem.matrix,
        h=problem.field,
        tabu_samples=tabu_samples,
        xi=selected_xi,
        n_iter=formal_iterations,
        dt=args.dt,
        sk=True,
        batch_size=config.batch_size,
        num_tabu=args.num_tabu,
        backend=backend,
        cuda_graph=not config.no_cuda_graph,
        seed=seed,
    )
    module.run_sb(solver, mode)
    metadata = {
        "Execution Mode": (
            "tabu-disabled-fallback" if fallback_used else "tabu-enabled"
        ),
        "Requested Num Tabu": requested_num_tabu,
        "Effective Num Tabu": args.num_tabu,
        "Selected xi": float(selected_xi),
        "Selected dt": float(args.dt),
    }
    return module._as_numpy(solver.spins()), metadata


def _run_algorithm_with_metadata(
    problem: Problem,
    algorithm: str,
    seed: int,
    config: RunConfig,
) -> tuple[float, dict[str, object]]:
    """Run one solver invocation and retain parameters needed for auditing."""

    if algorithm not in ALGORITHMS:
        raise ValueError(f"unknown algorithm: {algorithm}")
    with _output_context(config.verbose):
        if algorithm.startswith("PL"):
            spins, metadata = _run_plsb(problem, algorithm, seed, config)
        elif algorithm.startswith("TE"):
            spins, metadata = _run_tesb(problem, algorithm, seed, config)
        else:
            spins, metadata = _run_sb(problem, algorithm, seed, config)
    return _best_objective(problem, spins), metadata


def run_algorithm(
    problem: Problem,
    algorithm: str,
    seed: int,
    config: RunConfig,
) -> float:
    """Run one named solver invocation and return its best batch objective."""

    objective, _ = _run_algorithm_with_metadata(problem, algorithm, seed, config)
    return objective


DETAILED_COLUMNS = [
    "Dataset", "Instance", "N", "Problem Type", "Algorithm", "Runs",
    "Successful Runs", "Failed Runs", "Fallback Runs", "Reference", "Best",
    "Mean", "Std", "Worst", "Hits", "Hit Rate (%)", "Avg Time (s)",
    "Std Time (s)", "Total Time (s)", "TTS (s)", "Gap", "Mean Gap", "Error",
]

RAW_COLUMNS = [
    "Dataset", "Instance", "Algorithm", "Run", "Seed", "Objective",
    "Reference", "Hit", "Gap", "Runtime (s)", "Execution Mode",
    "Requested Num Tabu", "Effective Num Tabu", "Selected xi", "Selected dt",
    "Error",
]

SUMMARY_COLUMNS = [
    "Algorithm", "Instances", "Referenced Instances", "Total Hits",
    "Instances Hit", "Fallback Runs", "Instance Hit Rate (%)", "Mean Hit Rate (%)",
    "Mean Gap", "Avg Time (s)", "Total Time (s)",
    "Mean Finite TTS (s)", "Median Finite TTS (s)",
    "Max-Cut Instances", "Max-Cut Mean Best", "Max-Cut Mean Objective",
    "Max-Cut Mean Gap", "Beasley Instances", "Beasley Mean Best Energy",
    "Beasley Mean Energy", "Beasley Mean Gap",
]


def _nanmean(series: pd.Series) -> float:
    numeric = pd.to_numeric(series, errors="coerce")
    return float(numeric.mean()) if numeric.notna().any() else math.nan


def build_algorithm_summary(detailed: pd.DataFrame) -> pd.DataFrame:
    """Aggregate algorithms without mixing Max-Cut values and QUBO energies."""

    rows = []
    present = set(detailed["Algorithm"].dropna())
    for algorithm in (name for name in ALGORITHMS if name in present):
        group = detailed[detailed["Algorithm"] == algorithm]
        referenced = group[group["Reference"].notna()]
        maxcut = group[group["Problem Type"] == "Max-Cut"]
        beasley = group[group["Problem Type"] == "Beasley QUBO"]
        finite_tts = pd.to_numeric(referenced["TTS (s)"], errors="coerce")
        finite_tts = finite_tts[np.isfinite(finite_tts)]
        total_runs = int(pd.to_numeric(group["Runs"], errors="coerce").fillna(0).sum())
        total_time = float(pd.to_numeric(group["Total Time (s)"], errors="coerce").fillna(0).sum())
        instances_hit = int((pd.to_numeric(referenced["Hits"], errors="coerce") > 0).sum())
        referenced_count = int(len(referenced))
        rows.append({
            "Algorithm": algorithm,
            "Instances": int(len(group)),
            "Referenced Instances": referenced_count,
            "Total Hits": int(pd.to_numeric(referenced["Hits"], errors="coerce").fillna(0).sum()),
            "Instances Hit": instances_hit,
            "Fallback Runs": int(
                pd.to_numeric(group["Fallback Runs"], errors="coerce").fillna(0).sum()
            ),
            "Instance Hit Rate (%)": (
                100.0 * instances_hit / referenced_count if referenced_count else math.nan
            ),
            "Mean Hit Rate (%)": _nanmean(referenced["Hit Rate (%)"]),
            "Mean Gap": _nanmean(referenced["Gap"]),
            "Avg Time (s)": total_time / total_runs if total_runs else math.nan,
            "Total Time (s)": total_time,
            "Mean Finite TTS (s)": float(finite_tts.mean()) if len(finite_tts) else math.nan,
            "Median Finite TTS (s)": float(finite_tts.median()) if len(finite_tts) else math.nan,
            "Max-Cut Instances": int(len(maxcut)),
            "Max-Cut Mean Best": _nanmean(maxcut["Best"]),
            "Max-Cut Mean Objective": _nanmean(maxcut["Mean"]),
            "Max-Cut Mean Gap": _nanmean(maxcut[maxcut["Reference"].notna()]["Gap"]),
            "Beasley Instances": int(len(beasley)),
            "Beasley Mean Best Energy": _nanmean(beasley["Best"]),
            "Beasley Mean Energy": _nanmean(beasley["Mean"]),
            "Beasley Mean Gap": _nanmean(beasley[beasley["Reference"].notna()]["Gap"]),
        })
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def _error_text(errors: Iterable[str]) -> str:
    unique = list(dict.fromkeys(error for error in errors if error))
    return " | ".join(unique)


def benchmark_problem(
    problem: Problem,
    algorithms: Sequence[str],
    runs: int,
    base_seed: int,
    target_probability: float,
    tolerance: float,
    config: RunConfig,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    detailed_rows: list[dict[str, object]] = []
    raw_rows: list[dict[str, object]] = []
    for algorithm in algorithms:
        objectives: list[float] = []
        runtimes: list[float] = []
        errors: list[str] = []
        fallback_runs = 0
        for run_index in range(runs):
            seed = base_seed + run_index
            started = time.perf_counter()
            objective = math.nan
            error = ""
            metadata: dict[str, object] = {}
            try:
                objective, metadata = _run_algorithm_with_metadata(
                    problem, algorithm, seed, config
                )
                objectives.append(objective)
                fallback_runs += int(
                    metadata.get("Execution Mode") == "tabu-disabled-fallback"
                )
            except Exception as exc:  # Keep a long benchmark alive after one failure.
                error = f"{type(exc).__name__}: {exc}"
                errors.append(error)
                print(
                    f"[ERROR] {problem.instance} {algorithm} run {run_index + 1}: {error}",
                    file=sys.stderr,
                )
            runtime = time.perf_counter() - started
            runtimes.append(runtime)
            hit = objective_hit(objective, problem.reference, problem.sense, tolerance)
            raw_rows.append({
                "Dataset": problem.dataset,
                "Instance": problem.instance,
                "Algorithm": algorithm,
                "Run": run_index + 1,
                "Seed": seed,
                "Objective": objective,
                "Reference": math.nan if problem.reference is None else problem.reference,
                "Hit": hit,
                "Gap": objective_gap(objective, problem.reference, problem.sense),
                "Runtime (s)": runtime,
                "Execution Mode": metadata.get("Execution Mode", ""),
                "Requested Num Tabu": metadata.get("Requested Num Tabu", math.nan),
                "Effective Num Tabu": metadata.get("Effective Num Tabu", math.nan),
                "Selected xi": metadata.get("Selected xi", math.nan),
                "Selected dt": metadata.get("Selected dt", math.nan),
                "Error": error,
            })

        statistics = summarize_runs(
            objectives,
            runtimes,
            runs,
            problem.reference,
            problem.sense,
            target_probability,
            tolerance,
        )
        detailed_rows.append({
            "Dataset": problem.dataset,
            "Instance": problem.instance,
            "N": problem.size,
            "Problem Type": problem.problem_type,
            "Algorithm": algorithm,
            **statistics,
            "Successful Runs": len(objectives),
            "Failed Runs": runs - len(objectives),
            "Fallback Runs": fallback_runs,
            "Error": _error_text(errors),
        })
        print(
            f"[{problem.dataset}/{problem.instance}] {algorithm}: "
            f"best={statistics['Best']:.9g}, hits={statistics['Hits']}, "
            f"avg_time={statistics['Avg Time (s)']:.4f}s"
        )
    return detailed_rows, raw_rows


def _load_failure_rows(
    path: Path,
    algorithms: Sequence[str],
    runs: int,
    base_seed: int,
    target_probability: float,
    error: str,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    dataset, problem_type, sense = classify_instance(path)
    reference = reference_for(path.name)
    detailed_rows: list[dict[str, object]] = []
    raw_rows: list[dict[str, object]] = []
    for algorithm in algorithms:
        statistics = summarize_runs([], [0.0] * runs, runs, reference, sense, target_probability)
        detailed_rows.append({
            "Dataset": dataset, "Instance": path.stem, "N": math.nan,
            "Problem Type": problem_type, "Algorithm": algorithm, **statistics,
            "Successful Runs": 0, "Failed Runs": runs, "Fallback Runs": 0,
            "Error": error,
        })
        for run_index in range(runs):
            raw_rows.append({
                "Dataset": dataset, "Instance": path.stem, "Algorithm": algorithm,
                "Run": run_index + 1, "Seed": base_seed + run_index,
                "Objective": math.nan,
                "Reference": math.nan if reference is None else reference,
                "Hit": None, "Gap": math.nan, "Runtime (s)": 0.0,
                "Execution Mode": "", "Requested Num Tabu": math.nan,
                "Effective Num Tabu": math.nan, "Selected xi": math.nan,
                "Selected dt": math.nan,
                "Error": error,
            })
    return detailed_rows, raw_rows


def _format_excel_sheet(worksheet) -> None:
    from openpyxl.styles import Font, PatternFill

    worksheet.freeze_panes = "A2"
    worksheet.auto_filter.ref = worksheet.dimensions
    header_fill = PatternFill("solid", fgColor="1F4E78")
    for cell in worksheet[1]:
        cell.font = Font(color="FFFFFF", bold=True)
        cell.fill = header_fill
    for column_cells in worksheet.columns:
        values = [str(cell.value) if cell.value is not None else "" for cell in column_cells[:200]]
        width = min(max(max((len(value) for value in values), default=0) + 2, 10), 40)
        worksheet.column_dimensions[column_cells[0].column_letter].width = width


def write_results(
    detailed: pd.DataFrame,
    raw: pd.DataFrame,
    summary: pd.DataFrame,
    output_dir: Path,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "detailed_csv": output_dir / "SB_comparison.csv",
        "xlsx": output_dir / "SB_comparison.xlsx",
        "raw_csv": output_dir / "SB_raw_results.csv",
        "summary_csv": output_dir / "SB_summary.csv",
    }
    detailed.to_csv(paths["detailed_csv"], index=False, encoding="utf-8-sig")
    raw.to_csv(paths["raw_csv"], index=False, encoding="utf-8-sig")
    summary.to_csv(paths["summary_csv"], index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(paths["xlsx"], engine="openpyxl") as writer:
        detailed.to_excel(
            writer, sheet_name="Detailed Results", index=False, na_rep="", inf_rep="inf"
        )
        raw.to_excel(writer, sheet_name="Raw Results", index=False, na_rep="", inf_rep="inf")
        summary.to_excel(
            writer, sheet_name="Algorithm Summary", index=False, na_rep="", inf_rep="inf"
        )
        for worksheet in writer.book.worksheets:
            _format_excel_sheet(worksheet)
    return paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare PLbSB, PLdSB, bSB, dSB, TEbSB, and TEdSB.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--runs", type=int, default=100,
        help="independent invocations per instance and algorithm",
    )
    parser.add_argument("--seed", type=int, default=666, help="first seed; run r uses seed + r - 1")
    parser.add_argument("--n-iter", type=int, default=10000, help="solver iteration count")
    parser.add_argument(
        "--batch-size", type=int, default=128,
        help="trajectories in each solver invocation",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "cpu", "gpu"),
        default="auto",
        help="auto uses a CUDA GPU when available, otherwise CPU",
    )
    parser.add_argument("--no-cuda-graph", action="store_true")
    parser.add_argument("--target-probability", type=float, default=0.99)
    parser.add_argument("--reference-tolerance", type=float, default=1e-6)
    parser.add_argument("--test-data-dir", type=Path, default=TEST_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--main-table", action="store_true", help="Run the 31 instances in manuscript Table 1.")
    selection.add_argument(
        "--instances", nargs="*", default=None,
        help="optional filename/relative-path glob filters, e.g. G11 bqp50-*",
    )
    parser.add_argument("--algorithms", nargs="+", choices=ALGORITHMS, default=list(ALGORITHMS))
    parser.add_argument(
        "--verbose", action="store_true",
        help="show output from algorithm internals",
    )
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if args.runs < 1:
        raise ValueError("--runs must be at least 1")
    if args.n_iter < 10:
        raise ValueError("--n-iter must be at least 10")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    if args.seed < 0 or args.seed + args.runs - 1 > 2**32 - 1:
        raise ValueError("seed sequence must stay within 0..2**32-1")
    if not 0.0 < args.target_probability < 1.0:
        raise ValueError("--target-probability must be between 0 and 1")
    if args.reference_tolerance < 0.0:
        raise ValueError("--reference-tolerance cannot be negative")


def _preload_algorithm_modules(algorithms: Sequence[str]) -> None:
    """Exclude one-time Python import cost from the first measured run."""

    labels = []
    if any(name.startswith("PL") for name in algorithms):
        labels.append("PLSB")
    if any(name in {"bSB", "dSB"} for name in algorithms):
        labels.append("SB")
    if any(name.startswith("TE") for name in algorithms):
        labels.append("TESB")
    for label in labels:
        try:
            _load_module(label)
        except Exception as exc:
            # The per-run wrapper will record the same import failure in the tables.
            print(f"[ERROR] cannot preload {label}: {type(exc).__name__}: {exc}", file=sys.stderr)


def resolve_runtime_device(requested_backend: str) -> tuple[str, str]:
    """Resolve ``auto`` and return the backend plus a readable device name."""

    try:
        import torch
    except ImportError:
        torch = None
    cuda_available = torch is not None and torch.cuda.is_available()
    if requested_backend == "gpu" and not cuda_available:
        raise RuntimeError("--backend gpu requested, but no CUDA GPU is available")
    if requested_backend == "cpu" or not cuda_available:
        return "cpu-float32", "CPU"
    device_index = torch.cuda.current_device()
    return "gpu-float32", f"CUDA:{device_index} ({torch.cuda.get_device_name(device_index)})"


def print_summary(summary: pd.DataFrame) -> None:
    columns = [
        "Algorithm", "Instances", "Total Hits", "Instances Hit",
        "Fallback Runs", "Mean Hit Rate (%)", "Mean Gap", "Avg Time (s)",
        "Total Time (s)",
    ]
    print("\nOverall comparison")
    print(summary[columns].to_string(index=False, float_format=lambda value: f"{value:.4g}"))


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        _validate_args(args)
        if args.main_table:
            args.instances = MAIN_TABLE_INSTANCES
        paths = discover_instances(args.test_data_dir, args.instances)
        if args.main_table and {path.stem for path in paths} != set(args.instances):
            raise ValueError("One or more of the 31 Table 1 instances are missing.")
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not paths:
        print("error: no matching test instances found", file=sys.stderr)
        return 2

    config = RunConfig(
        n_iter=args.n_iter,
        batch_size=args.batch_size,
        backend=args.backend,
        no_cuda_graph=args.no_cuda_graph,
        verbose=args.verbose,
    )
    _preload_algorithm_modules(args.algorithms)
    try:
        resolved_backend, device_name = resolve_runtime_device(args.backend)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    detailed_rows: list[dict[str, object]] = []
    raw_rows: list[dict[str, object]] = []
    print(
        f"Runtime device: {device_name}; requested={args.backend}, "
        f"resolved={resolved_backend}"
    )
    print(
        f"Benchmarking {len(paths)} instances x {len(args.algorithms)} algorithms "
        f"x {args.runs} runs"
    )
    for index, path in enumerate(paths, start=1):
        print(f"\n[{index}/{len(paths)}] Loading {path}")
        try:
            problem = load_problem(path)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            print(f"[ERROR] cannot load {path}: {error}", file=sys.stderr)
            detailed, raw = _load_failure_rows(
                path, args.algorithms, args.runs, args.seed,
                args.target_probability, error,
            )
        else:
            if problem.reference is None:
                print(f"[reference] {problem.instance}: unknown (Hit/Gap/TTS left blank)")
            detailed, raw = benchmark_problem(
                problem=problem,
                algorithms=args.algorithms,
                runs=args.runs,
                base_seed=args.seed,
                target_probability=args.target_probability,
                tolerance=args.reference_tolerance,
                config=config,
            )
        detailed_rows.extend(detailed)
        raw_rows.extend(raw)

    detailed_frame = pd.DataFrame(detailed_rows).reindex(columns=DETAILED_COLUMNS)
    raw_frame = pd.DataFrame(raw_rows).reindex(columns=RAW_COLUMNS)
    summary_frame = build_algorithm_summary(detailed_frame)
    output_paths = write_results(
        detailed_frame, raw_frame, summary_frame, args.output_dir.resolve()
    )
    print_summary(summary_frame)
    print(f"\nResults written to {output_paths['xlsx'].parent}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
