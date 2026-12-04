"""Phase-Leading Simulated Bifurcation for Ising and Max-Cut problems.

PLBSB and PLDSB use ballistic and discrete predictive coupling, respectively.
Automatic parameters follow the graph-dependent force and curvature scales.
With auto_parameters=False, xi uses the native SB normalization, dt defaults
to 1, and tau uses a fixed portfolio selected by batch size. Explicit xi,
dt and phase_lead values override their respective defaults.
"""

from __future__ import annotations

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
from scipy.sparse.linalg import eigsh

try:
    import torch
except ImportError:
    torch = None


__all__ = [
    "PhaseLeadingSB",
    "PLBSB",
    "PLDSB",
    "graph_dynamical_scales",
    "intrinsic_parameters",
    "read_maxcut_graph",
]


# Graph input


def read_graph_table(graph_path: Path) -> pd.DataFrame:
    """Read graph rows with pandas, including optional weight columns."""

    common_options = {
        "header": None,
        "comment": "#",
        "skipinitialspace": True,
        "encoding": "utf-8-sig",
    }
    last_error = None
    for separator, engine in ((r"\s+", "c"), (r"[\s,;]+", "python")):
        for columns in (("left", "right", "weight"), ("left", "right")):
            try:
                frame = pd.read_csv(
                    graph_path,
                    sep=separator,
                    engine=engine,
                    names=columns,
                    usecols=range(len(columns)),
                    **common_options,
                )
            except EmptyDataError as error:
                raise ValueError("graph file is empty") from error
            except (ParserError, ValueError) as error:
                last_error = error
                continue
            if len(columns) == 2:
                frame["weight"] = np.nan
            return frame
    raise ValueError("unable to parse graph file") from last_error


def read_maxcut_graph(path, graph_format: str = "auto"):
    """Read GSET/RUD or a three-column weighted edge list.

    The returned Ising matrix uses ``J_ij = -weight_ij``. Arbitrary node
    identifiers in edge-list files are compacted in sorted order.
    """

    if graph_format not in {"auto", "gset", "edgelist"}:
        raise ValueError("graph_format must be auto, gset, or edgelist")
    graph_path = Path(path).expanduser().resolve()
    if not graph_path.is_file():
        raise FileNotFoundError(graph_path)

    frame = read_graph_table(graph_path)
    if frame.empty:
        raise ValueError("graph file is empty")

    raw_left = frame["left"].astype("string").str.strip()
    candidate_mask = (
        raw_left.notna() & raw_left.ne("") & ~raw_left.str.startswith("%", na=False)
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
        node_count = vertices
        index_base = "one-based"
    else:
        identifiers = np.unique(np.concatenate((left, right)))
        rows = np.searchsorted(identifiers, left)
        columns = np.searchsorted(identifiers, right)
        node_count = int(identifiers.size)
        index_base = "compacted-arbitrary-ids"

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


# Parameter initialization


FIXED_PHASE_LEADS = (0.0, 0.005, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0)


def fixed_phase_portfolio(batch_size: int) -> tuple[float, ...]:
    """Default lead times when automatic parameter selection is disabled."""
    batch_size = int(batch_size)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if batch_size == 1:
        return (0.1,)
    if batch_size == 2:
        return (0.0, 0.1)
    if batch_size == 3:
        return (0.0, 0.005, 0.1)
    return FIXED_PHASE_LEADS[:batch_size]


class PhasePortfolio(tuple):
    def __new__(cls, values, **metadata):
        instance = super().__new__(cls, values)
        instance.metadata = dict(metadata)
        return instance


def prepare_coupling_matrix(J) -> csr_matrix:
    matrix = csr_matrix(J, dtype=np.float64, copy=True)
    if matrix.shape[0] != matrix.shape[1] or matrix.shape[0] < 1:
        raise ValueError("J must be a square matrix with N >= 1")
    if not np.all(np.isfinite(matrix.data)):
        raise ValueError("J must contain only finite values")
    matrix.sum_duplicates()
    matrix.setdiag(0.0)
    matrix.eliminate_zeros()
    asymmetry = matrix - matrix.T
    asymmetry.eliminate_zeros()
    if asymmetry.nnz:
        maximum_error = float(np.max(np.abs(asymmetry.data)))
        scale = float(np.max(np.abs(matrix.data)))
        if maximum_error > 1e-7 * scale:
            raise ValueError("J must be symmetric")
        matrix = csr_matrix(0.5 * (matrix + matrix.T))
    return matrix


def spectral_edges(matrix: csr_matrix) -> tuple[float, float]:
    if matrix.nnz == 0:
        return 0.0, 0.0
    size = int(matrix.shape[0])
    if size <= 256:
        eigenvalues = np.linalg.eigvalsh(matrix.toarray())
        return float(eigenvalues[-1]), float(eigenvalues[0])

    # A constant start can lie in an invariant subspace on regular graphs.
    initial_vector = np.random.default_rng(0).normal(size=size)
    initial_vector /= np.linalg.norm(initial_vector)
    eigsh_options = {
        "k": 1,
        "return_eigenvectors": False,
        "v0": initial_vector,
        "tol": 1e-8,
        "maxiter": max(1000, 5 * size),
    }
    largest = float(eigsh(matrix, which="LA", **eigsh_options)[0])
    smallest = float(eigsh(matrix, which="SA", **eigsh_options)[0])
    if not (math.isfinite(largest) and math.isfinite(smallest)):
        raise FloatingPointError("non-finite spectral edge returned by eigsh")
    if largest <= 0.0 or smallest >= 0.0:
        raise FloatingPointError("invalid spectral edges for zero-diagonal J")
    return largest, smallest


def prepare_field(h, size: int):
    """Validate the static field without modifying the caller's data."""
    if h is None:
        return np.zeros(size, dtype=np.float64)
    field = np.asarray(h, dtype=np.float64)
    if field.size != size or not np.all(np.isfinite(field)):
        raise ValueError(f"h must contain {size} finite entries")
    return field.reshape(size).copy()


def graph_dynamical_scales(J, h=None) -> dict[str, Any]:
    """Gauge-invariant force moments and curvature; h has zero Jacobian."""
    matrix = prepare_coupling_matrix(J)
    size = matrix.shape[0]
    field = prepare_field(h, size)
    # Compute homogeneous moments in bounded units to avoid squaring large J/h.
    unit = max(
        float(np.max(np.abs(matrix.data), initial=0.0)),
        float(np.max(np.abs(field), initial=0.0)),
    )
    unit = unit if unit > 0.0 else 1.0
    normalized = matrix / unit
    field_scaled = field / unit
    row_sums = np.asarray(abs(normalized).sum(axis=1)).reshape(-1)
    coupling_norm2 = float(np.dot(normalized.data, normalized.data))
    field_norm2 = float(np.dot(field_scaled, field_scaled))
    lambda_positive, lambda_negative = spectral_edges(normalized)
    rho = max(lambda_positive, -lambda_negative)
    rms = math.sqrt((coupling_norm2 + field_norm2) / size)
    magnitude_sum = float(np.sum(np.abs(normalized.data)))
    row_mean = float(np.mean(row_sums))
    density = matrix.nnz / (size * max(1, size - 1))
    if matrix.nnz:
        row_l2 = np.sqrt(np.asarray(normalized.power(2).sum(axis=1)).reshape(-1))
        # Gauge-invariant cancellation: E[sum_i |(Jz)_i|] / sum_ij |J_ij|, z ~ N(0,I).
        balance = math.sqrt(2.0 / math.pi) * float(np.sum(row_l2)) / magnitude_sum
        edge_cv2 = float(
            np.var(np.abs(normalized.data)) / np.mean(np.abs(normalized.data)) ** 2
        )
        coherence = (balance + edge_cv2) / (1.0 + edge_cv2)
        row_cv = float(np.std(row_sums) / row_mean)
        effective_row_ratio = 1.0 + coherence * (float(np.max(row_sums)) / rho - 1.0)
        gain_excess = (1.0 - density) * (
            effective_row_ratio + (coherence * row_cv) ** 2
        )
    else:
        balance = coherence = gain_excess = 0.0
        effective_row_ratio = 1.0
    field_rms = math.sqrt(field_norm2 / size)
    normalizer = max(rho, field_rms)
    interaction_fraction = rho / normalizer if normalizer else 0.0
    intrinsic_gain = math.sqrt(1.0 + interaction_fraction**2 * gain_excess)
    return {
        "N": size,
        "coefficient_unit": unit,
        "force_rms_scaled": rms,
        "field_rms_scaled": field_rms,
        "intrinsic_normalizer_scaled": normalizer,
        "intrinsic_gain": intrinsic_gain,
        "gaussian_local_balance": balance,
        "coherence": coherence,
        "row_strength_concentration": (
            row_cv**2 / (1.0 + row_cv**2) if matrix.nnz else 0.0
        ),
        "effective_row_ratio": effective_row_ratio,
        "field_max_scaled": float(np.max(np.abs(field_scaled))),
        "coupling_frobenius_squared_scaled": coupling_norm2,
        "field_squared_scaled": field_norm2,
        "absolute_row_sum_max_scaled": float(np.max(row_sums)),
        "coupling_magnitude_sum_scaled": magnitude_sum,
        "lambda_positive_scaled": lambda_positive,
        "lambda_negative_scaled": lambda_negative,
        "spectral_radius_scaled": rho,
        "spectral_scale": rho * unit if rho else unit,
        "spectral_normalizer": "max-spectral-field-rms",
    }


def intrinsic_coupling(scales: dict[str, Any], coupling_mode="ballistic") -> float:
    if coupling_mode == "discrete":
        # Discrete coupling uses the SB normalization with a half-weight field.
        norm2 = float(scales["coupling_frobenius_squared_scaled"]) + 0.5 * float(
            scales["field_squared_scaled"]
        )
        if norm2 == 0.0:
            return 1.0
        return (
            0.5
            * math.sqrt(max(1, int(scales["N"]) - 1))
            / math.sqrt(norm2)
            / float(scales["coefficient_unit"])
        )
    normalizer = float(scales["intrinsic_normalizer_scaled"])
    if normalizer == 0.0:
        return 1.0
    return (
        float(scales["intrinsic_gain"]) / normalizer / float(scales["coefficient_unit"])
    )


def phase_time_bound(
    scales: dict[str, Any], xi: float, coupling_mode="ballistic"
) -> float:
    gain = xi * float(scales["coefficient_unit"])
    if coupling_mode == "discrete":
        # Include field-driven displacements across discrete sign boundaries.
        return 2.0 / math.sqrt(
            1.0
            + gain
            * (
                float(scales["spectral_radius_scaled"])
                + 2.0 * float(scales["field_max_scaled"])
            )
        )
    # Constant h has no velocity feedback; the lead time follows J's curvature.
    stiffness = float(scales["spectral_radius_scaled"]) * float(
        scales["effective_row_ratio"]
    )
    return 2.0 / math.sqrt(1.0 + gain * stiffness)


def intrinsic_time_step(
    scales: dict[str, Any], coupling_mode: str, xi: float, tau: float | None = None
) -> float:
    """Bound RMS kick displacement and (bSB only) negative-mode feedback."""
    if coupling_mode not in {"ballistic", "discrete"}:
        raise ValueError("coupling_mode must be 'ballistic' or 'discrete'")
    gain = xi * float(scales["coefficient_unit"])
    # Bound a single kick displacement by one wall diameter (||q|| <= sqrt(N)).
    step = math.sqrt(2.0) / math.sqrt(
        1.0
        + gain
        * (float(scales["spectral_radius_scaled"]) + float(scales["field_max_scaled"]))
    )
    if coupling_mode == "discrete":
        step = min(1.0, step)
    if coupling_mode == "ballistic":
        tau = phase_time_bound(scales, xi) if tau is None else tau
        curvature = gain * abs(float(scales["lambda_negative_scaled"]))
        damping = curvature * tau
        row_step = 2.0 / math.sqrt(
            1.0 + gain * float(scales["absolute_row_sum_max_scaled"])
        )
        # Reserve dt**2 for the unit bare oscillator below the Jury boundary:
        # (2+curvature)*dt**2 + 2*damping*dt = 4.
        feedback_step = 4.0 / (
            math.hypot(damping, 2.0 * math.sqrt(2.0 + curvature)) + damping
        )
        step = min(step, row_step, feedback_step)
    return step


def phase_scale_span(scales: dict[str, Any], coupling_mode="ballistic") -> float:
    """Coverage heuristics for smooth feedback versus discontinuous events."""
    if coupling_mode == "ballistic":
        size = float(scales["N"])
        row_bound = float(scales["absolute_row_sum_max_scaled"])
        if row_bound == 0.0 or size <= 1:
            return 1.0
        participation = (
            float(scales["coupling_frobenius_squared_scaled"]) / row_bound**2
        )
        active_rows = float(scales["coupling_magnitude_sum_scaled"]) / row_bound
        return 1.0 + (active_rows - 1.0) * max(
            0.0, 1.0 - size / ((size - 1.0) * participation)
        )
    # The first of N comparable sign crossings has an O(1/N) time scale.
    return float(scales["N"]) if float(scales["spectral_radius_scaled"]) else 1.0


def phase_lead_portfolio(
    scales: dict[str, Any],
    dt: float,
    *,
    xi: float | None = None,
    batch_size: int = 1,
    coupling_mode: str = "ballistic",
) -> PhasePortfolio:
    """Build a logarithmic portfolio over the intrinsic lead-time interval."""

    batch_size = int(batch_size)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    dt = float(dt)
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be a positive finite scalar")
    resolved_xi = intrinsic_coupling(scales, coupling_mode) if xi is None else float(xi)
    if not math.isfinite(resolved_xi) or resolved_xi <= 0.0:
        raise ValueError("xi must be a positive finite scalar")

    phase_stiffness = (
        resolved_xi
        * float(scales["coefficient_unit"])
        * float(scales["spectral_radius_scaled"])
    )
    tau_max = phase_time_bound(scales, resolved_xi, coupling_mode)
    phase_span = phase_scale_span(scales, coupling_mode)

    if batch_size == 1:
        phase_values = (tau_max,)
    else:
        portfolio_size = min(batch_size, 1 + math.ceil(math.log2(batch_size)))
        ranks = (
            np.ones(1, dtype=np.float64)
            if portfolio_size == 2
            else np.linspace(0.0, 1.0, portfolio_size - 1, dtype=np.float64)
        )
        positive_values = tuple(
            float(tau_max * phase_span ** (rank - 1.0)) for rank in ranks
        )
        phase_values = (0.0, *positive_values)
    return PhasePortfolio(
        phase_values,
        formula="field-force-curvature-log",
        size=len(phase_values),
        phase_stiffness=phase_stiffness,
        phase_span=phase_span,
        tau_min=tau_max / phase_span,
        tau_max=tau_max,
        alpha_max=tau_max / dt,
    )


def intrinsic_parameters(
    J,
    coupling_mode: str,
    *,
    h=None,
    xi: float | None = None,
    dt: float | None = None,
    phase_lead="portfolio",
    spectral_gain: float | None = None,
    batch_size: int = 1,
) -> dict[str, Any]:
    """Resolve the graph-intrinsic PLSB parameterization and overrides."""

    if coupling_mode not in {"ballistic", "discrete"}:
        raise ValueError("coupling_mode must be 'ballistic' or 'discrete'")
    if xi is not None and spectral_gain is not None:
        raise ValueError("specify xi or spectral_gain, not both")
    if spectral_gain is not None and (
        not math.isfinite(float(spectral_gain)) or float(spectral_gain) <= 0.0
    ):
        raise ValueError("spectral_gain must be a positive finite scalar")

    scales = graph_dynamical_scales(J, h)
    if xi is not None:
        resolved_xi = float(xi)
    elif spectral_gain is not None:
        resolved_xi = float(spectral_gain) / float(scales["spectral_scale"])
    else:
        resolved_xi = intrinsic_coupling(scales, coupling_mode)
    resolved_gain = resolved_xi * float(scales["spectral_scale"])
    if not math.isfinite(resolved_xi) or resolved_xi <= 0.0:
        raise ValueError("xi must be a positive finite scalar")

    batch_size = int(batch_size)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if isinstance(phase_lead, str):
        if phase_lead != "portfolio":
            raise ValueError("string phase_lead must be 'portfolio'")
        tau = phase_time_bound(scales, resolved_xi, coupling_mode)
    else:
        values = np.asarray(phase_lead, dtype=float).reshape(-1)
        if not values.size or np.any(~np.isfinite(values)) or np.any(values < 0.0):
            raise ValueError("phase_lead values must be finite and nonnegative")
        tau = float(np.max(values))
    automatic_dt = intrinsic_time_step(scales, coupling_mode, resolved_xi, tau)
    resolved_dt = automatic_dt if dt is None else float(dt)
    if not math.isfinite(resolved_dt) or resolved_dt <= 0.0:
        raise ValueError("dt must be a positive finite scalar")
    resolved_phase_lead = phase_lead
    if isinstance(phase_lead, str):
        resolved_phase_lead = phase_lead_portfolio(
            scales,
            resolved_dt,
            xi=resolved_xi,
            batch_size=batch_size,
            coupling_mode=coupling_mode,
        )

    phase_metadata = getattr(resolved_phase_lead, "metadata", None)
    profile = {
        **scales,
        "parameterization": "automatic",
        "coupling_mode": coupling_mode,
        "effective_gain": resolved_gain if xi is None else None,
        "xi": resolved_xi,
        "dt": resolved_dt,
        "phase_coverage": phase_metadata,
    }
    if xi is None and spectral_gain is None:
        xi_source = "automatic"
    elif xi is None:
        xi_source = "spectral-gain-override"
    else:
        xi_source = "explicit"

    return {
        "xi": resolved_xi,
        "dt": resolved_dt,
        "phase_lead": resolved_phase_lead,
        "xi_source": xi_source,
        "dt_source": "automatic" if dt is None else "explicit",
        "spectral_gain": resolved_gain if xi is None else None,
        "parameter_profile": profile,
    }


# PLSB iteration


def torch_csr(matrix: csr_matrix, device: "torch.device") -> "torch.Tensor":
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


class PhaseLeadingSB:
    """Phase-leading SB dynamics shared by the ballistic and discrete variants."""

    variant = "PL-SB"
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
        phase_lead="portfolio",
        backend: str = "cpu-float32",
        cuda_graph: bool = True,
        seed: int | None = None,
        graph_scale: float = 1.0,
    ):
        n_iter = int(n_iter)
        batch_size = int(batch_size)
        dt = float(dt)
        graph_scale = float(graph_scale)
        if n_iter < 2 or batch_size < 1:
            raise ValueError("n_iter >= 2 and batch_size >= 1 are required")
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be positive")
        if xi is not None and (not math.isfinite(float(xi)) or float(xi) <= 0.0):
            raise ValueError("xi must be positive when provided")
        if not math.isfinite(graph_scale) or graph_scale <= 0.0:
            raise ValueError("graph_scale must be a positive finite scalar")
        if backend not in {"cpu-float32", "gpu-float32"}:
            raise ValueError("backend must be 'cpu-float32' or 'gpu-float32'")
        if backend == "gpu-float32" and (
            torch is None or not torch.cuda.is_available()
        ):
            raise RuntimeError("gpu-float32 requires CUDA-enabled PyTorch")
        matrix = prepare_coupling_matrix(J)
        self.N = int(matrix.shape[0])
        self.n_iter = n_iter
        self.batch_size = batch_size
        self.dt = dt
        self._integration_dt = dt
        self.graph_scale = graph_scale
        self.backend = backend
        self.cuda_graph = bool(cuda_graph)
        self.seed = seed
        self.requested_phase_lead = phase_lead

        h_numpy = None
        if h is not None:
            h_numpy = prepare_field(h, self.N).reshape(self.N, 1)

        if xi is None:
            normalization = float(matrix.power(2).sum())
            if h_numpy is not None:
                normalization += 0.5 * float(np.square(h_numpy).sum())
            self.xi = (
                0.5 * math.sqrt(max(1, self.N - 1)) / math.sqrt(normalization)
                if normalization
                else 1.0
            )
            self.xi_source = "native-default"
        else:
            self.xi = float(xi)
            self.xi_source = "explicit"
        self.dimensionless_gain = self.xi * self.graph_scale
        self._field_numpy = h_numpy
        self.configure_phase_lead(phase_lead, matrix)

        self.pump = np.linspace(0.0, 1.0, self.n_iter, dtype=np.float64).astype(
            np.float32
        )

        generator = np.random.default_rng(seed)
        if x is None:
            x_numpy = generator.uniform(
                -0.01, 0.01, size=(self.N, self.batch_size)
            ).astype(np.float32)
        else:
            x_numpy = np.asarray(x, dtype=np.float32)
            if x_numpy.shape != (self.N, self.batch_size):
                raise ValueError(f"x must have shape {(self.N, self.batch_size)}")
            x_numpy = x_numpy.copy()
        y_numpy = generator.uniform(-0.01, 0.01, size=(self.N, self.batch_size)).astype(
            np.float32
        )

        matrix_float32 = matrix.astype(np.float32)
        self._j_sum = float(matrix.sum())
        self.graph_density = matrix.nnz / (self.N * max(1, self.N - 1))

        if backend == "cpu-float32":
            self.J = matrix_float32
            self._dense_J = None
            self.h = None if h_numpy is None else h_numpy.astype(np.float32)
            self.x = x_numpy
            self.y = y_numpy
        else:
            device = torch.device("cuda")
            self.J = torch_csr(matrix_float32, device)
            self._dense_J = (
                torch.as_tensor(
                    matrix_float32.toarray(), dtype=torch.float32, device=device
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
            self._phase_lead_torch = torch.as_tensor(
                self._phase_lead_numpy, dtype=torch.float32, device=device
            )
            self._zero = self.x.new_zeros(())

        if backend == "cpu-float32":
            self._initial_x, self._initial_y = self.x.copy(), self.y.copy()
        else:
            self._initial_x, self._initial_y = self.x.clone(), self.y.clone()
        self.runtime_info = {
            "algorithm": "Phase-Leading SB",
            "variant": self.variant,
            "coupling": self.coupling_mode,
            "integrator": "projected-symplectic-Euler",
            "backend": self.backend,
            "execution": "cpu" if backend == "cpu-float32" else "gpu-eager",
            "N": self.N,
            "batch_size": self.batch_size,
            "n_iter": self.n_iter,
            "seed": self.seed,
            "dt": self.dt,
            "xi": self.xi,
            "graph_scale": self.graph_scale,
            "dimensionless_gain": self.dimensionless_gain,
            "xi_source": self.xi_source,
            "requested_phase_lead": (
                self.requested_phase_lead
                if isinstance(self.requested_phase_lead, (str, int, float))
                else np.asarray(self.requested_phase_lead).astype(float).tolist()
            ),
            "phase_lead_values": self.phase_lead_values,
            "phase_horizon_values": self.phase_horizon_values,
            "phase_lead_portfolio": self.phase_lead_portfolio,
            "phase_coverage": self.phase_coverage,
            "graph_density": self.graph_density,
        }

    def configure_phase_lead(self, phase_lead, matrix: csr_matrix) -> None:
        generated_portfolio = isinstance(phase_lead, PhasePortfolio)
        if isinstance(phase_lead, str):
            if phase_lead != "portfolio":
                raise ValueError("string phase_lead must be 'portfolio'")
            phase_lead = phase_lead_portfolio(
                graph_dynamical_scales(matrix, self._field_numpy),
                self.dt,
                xi=self.xi,
                batch_size=self.batch_size,
                coupling_mode=self.coupling_mode,
            )
            generated_portfolio = True

        lead_values = np.asarray(phase_lead, dtype=np.float32).reshape(-1)
        if (
            lead_values.size == 0
            or np.any(~np.isfinite(lead_values))
            or np.any(lead_values < 0.0)
        ):
            raise ValueError("phase_lead values must be finite and nonnegative")

        lead_indices = np.minimum(
            (np.arange(self.batch_size) * lead_values.size) // self.batch_size,
            lead_values.size - 1,
        )

        self.phase_lead_values = lead_values.astype(float).tolist()
        self.phase_horizon_values = (lead_values.astype(np.float64) / self.dt).tolist()
        self.phase_lead_portfolio = (
            "continuous-formula" if generated_portfolio else "user-specified"
        )
        self.phase_coverage = getattr(phase_lead, "metadata", None)
        self._phase_lead_numpy = lead_values[lead_indices].reshape(1, -1)
        self._has_phase_lead = bool(np.any(self._phase_lead_numpy != 0.0))

    # q = clip(x + tau*y, -1, 1); keep this form for float32 reproducibility.
    def coupling_numpy(self, x, y):
        if self._has_phase_lead:
            predictive_coordinate = np.clip(x + self._phase_lead_numpy * y, -1.0, 1.0)
        else:
            predictive_coordinate = x
        if self.coupling_mode == "ballistic":
            return predictive_coordinate
        return np.sign(predictive_coordinate)

    def coupling_torch(self, x, y):
        if self._has_phase_lead:
            predictive_coordinate = torch.clamp(
                x + self._phase_lead_torch * y, min=-1.0, max=1.0
            )
        else:
            predictive_coordinate = x
        if self.coupling_mode == "ballistic":
            return predictive_coordinate
        return torch.sign(predictive_coordinate)

    def matmul_torch(self, value):
        if self._dense_J is not None:
            return self._dense_J @ value
        return torch.sparse.mm(self.J, value)

    def iterate_cpu(self):
        x = self._initial_x.copy()
        y = self._initial_y.copy()
        for step in range(self.n_iter):
            field = self.J.dot(self.coupling_numpy(x, y))
            if self.h is not None:
                field += self.h
            force = -(1.0 - self.pump[step]) * x + self.xi * field
            # Symplectic Euler step followed by inelastic wall projection.
            y += self._integration_dt * force
            x += self._integration_dt * y
            wall = np.abs(x) > 1.0
            x[wall] = np.sign(x[wall])
            y[wall] = 0.0
        return x, y

    def step_gpu(self, x, y, pump):
        field = self.matmul_torch(self.coupling_torch(x, y))
        if self.h is not None:
            field.add_(self.h)
        force = -(1.0 - pump) * x
        force.add_(field, alpha=self.xi)
        if isinstance(self._integration_dt, float):
            y.add_(force, alpha=self.dt)
            x.add_(y, alpha=self.dt)
        else:
            y.addcmul_(force, self._integration_dt)
            x.addcmul_(y, self._integration_dt)
        wall = torch.abs(x) > 1.0
        torch.where(wall, torch.sign(x), x, out=x)
        torch.where(wall, self._zero, y, out=y)

    def iterate_gpu(self):
        x = self._initial_x.clone()
        y = self._initial_y.clone()
        pump = torch.as_tensor(self.pump, device=x.device)
        for step in range(self.n_iter):
            self.step_gpu(x, y, pump[step])
        return x, y

    def iterate_cuda_graph(self):
        x = self._initial_x.clone()
        y = self._initial_y.clone()
        device = x.device
        pump = torch.as_tensor(self.pump, device=device)
        # Warm up sparse kernels before CUDA graph capture.
        self.matmul_torch(self.coupling_torch(x, y))
        block = min(10, self.n_iter)
        full_blocks, remainder = divmod(self.n_iter, block)
        pump_block = torch.empty(block, dtype=torch.float32, device=device)
        pump_block.copy_(pump[:block])

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for offset in range(block):
                self.step_gpu(x, y, pump_block[offset])
        x.copy_(self._initial_x)
        y.copy_(self._initial_y)

        for block_index in range(full_blocks):
            start = block_index * block
            pump_block.copy_(pump[start : start + block])
            graph.replay()

        start = full_blocks * block
        for step in range(start, start + remainder):
            self.step_gpu(x, y, pump[step])
        self.runtime_info["execution"] = "cuda-graph"
        return x, y

    # State update
    def update(self):
        """Run one trajectory population from its saved initial state."""

        if self.backend == "gpu-float32":
            torch.cuda.synchronize()
        started = time.perf_counter()
        if self.backend == "cpu-float32":
            x, y = self.iterate_cpu()
        elif self.cuda_graph:
            x, y = self.iterate_cuda_graph()
        else:
            x, y = self.iterate_gpu()
        if self.backend == "gpu-float32":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        self.x, self.y = x, y
        self.runtime_info["update_seconds"] = elapsed
        return self

    # Ising and Max-Cut readout
    def spins(self, x=None):
        """Return hard spins in ``{-1, +1}`` for a state array."""

        value = self.x if x is None else x
        if self.backend == "cpu-float32":
            result = np.sign(value)
            result[result == 0.0] = 1.0
            return result
        result = torch.sign(value)
        return torch.where(result == 0.0, torch.ones_like(result), result)

    def calc_energy(self, x=None):
        """Calculate Ising energies for all trajectories."""

        spins = self.spins(x)
        if self.backend == "cpu-float32":
            energy = -0.5 * np.sum(self.J.dot(spins) * spins, axis=0)
            if self.h is not None:
                energy -= np.sum(self.h * spins, axis=0)
            return np.asarray(energy)
        energy = -0.5 * torch.sum(self.matmul_torch(spins) * spins, dim=0)
        if self.h is not None:
            energy -= torch.sum(self.h * spins, dim=0)
        return energy

    def calc_cut(self, x=None, energy=None):
        """Calculate Max-Cut values for the ``J=-weight`` convention."""

        if energy is not None and self.h is None:
            return -0.5 * energy - 0.25 * self._j_sum
        spins = self.spins(x)
        if self.backend == "cpu-float32":
            return 0.25 * np.sum(self.J.dot(spins) * spins, axis=0) - 0.25 * self._j_sum
        return (
            0.25 * torch.sum(self.matmul_torch(spins) * spins, dim=0)
            - 0.25 * self._j_sum
        )


class PLSBVariant(PhaseLeadingSB):
    """Resolve parameter defaults before initializing the shared dynamics."""

    def __init__(
        self,
        J,
        h=None,
        x=None,
        n_iter: int = 1000,
        batch_size: int = 1,
        dt: float | None = None,
        xi: float | None = None,
        phase_lead="portfolio",
        backend: str = "cpu-float32",
        cuda_graph: bool = True,
        seed: int | None = None,
        spectral_gain: float | None = None,
        auto_parameters: bool = True,
    ):
        auto_parameters = bool(auto_parameters)
        if auto_parameters:
            resolved = intrinsic_parameters(
                J,
                self.coupling_mode,
                h=h,
                xi=xi,
                dt=dt,
                phase_lead=phase_lead,
                spectral_gain=spectral_gain,
                batch_size=batch_size,
            )
            resolved_xi = resolved["xi"]
            resolved_dt = resolved["dt"]
            resolved_phase_lead = resolved["phase_lead"]
            xi_source = resolved["xi_source"]
            dt_source = resolved["dt_source"]
            resolved_spectral_gain = resolved["spectral_gain"]
            parameter_profile = resolved["parameter_profile"]
            graph_scale = float(parameter_profile["spectral_scale"])
        else:
            if spectral_gain is not None:
                raise ValueError("spectral_gain requires auto_parameters=True")
            resolved_xi = None if xi is None else float(xi)
            resolved_dt = 1.0 if dt is None else float(dt)
            resolved_phase_lead = phase_lead
            if resolved_xi is not None and (
                not math.isfinite(resolved_xi) or resolved_xi <= 0.0
            ):
                raise ValueError("xi must be a positive finite scalar")
            if not math.isfinite(resolved_dt) or resolved_dt <= 0.0:
                raise ValueError("dt must be a positive finite scalar")
            resolved_spectral_gain = None
            parameter_profile = None
            xi_source = "native-default" if xi is None else "explicit"
            dt_source = "native-default" if dt is None else "explicit"
            graph_scale = 1.0
            if isinstance(phase_lead, str):
                if phase_lead != "portfolio":
                    raise ValueError("string phase_lead must be 'portfolio'")
                resolved_phase_lead = fixed_phase_portfolio(batch_size)

        super().__init__(
            J,
            h=h,
            x=x,
            n_iter=n_iter,
            batch_size=batch_size,
            dt=resolved_dt,
            xi=resolved_xi,
            phase_lead=resolved_phase_lead,
            backend=backend,
            cuda_graph=cuda_graph,
            seed=seed,
            graph_scale=graph_scale,
        )
        if not auto_parameters and isinstance(phase_lead, str):
            self.requested_phase_lead = phase_lead
            self.phase_lead_portfolio = "fixed-default"
            self.runtime_info.update(
                requested_phase_lead=phase_lead,
                phase_lead_portfolio=self.phase_lead_portfolio,
            )
        self.xi_source = xi_source
        self.dt_source = dt_source
        self.parameter_profile = parameter_profile
        if self.parameter_profile is not None:
            self.parameter_profile["phase_coverage"] = self.phase_coverage
        self.auto_parameters = auto_parameters
        # Average undamped nullspace phases within one bare-oscillator cycle.
        if (
            auto_parameters
            and dt is None
            and self.coupling_mode == "ballistic"
            and self.batch_size > 1
        ):
            concentration = float(parameter_profile["row_strength_concentration"])
            phase_integral = float(np.sum(np.sqrt(1.0 - self.pump.astype(np.float64))))
            terminal_phase = self.dt * phase_integral
            ranks = np.mod(
                np.arange(self.batch_size) * ((math.sqrt(5.0) - 1.0) / 2.0), 1.0
            )
            steps = self.dt * (
                1.0
                - concentration
                * ranks
                * (2.0 * math.pi / (terminal_phase + 2.0 * math.pi))
            )
            step_array = steps.astype(np.float32).reshape(1, -1)
            if concentration > 0.0:
                self._integration_dt = (
                    step_array
                    if self.backend == "cpu-float32"
                    else torch.as_tensor(step_array, device=self.x.device)
                )
            self.runtime_info["integration_dt_values"] = (
                step_array.reshape(-1).astype(float).tolist()
            )
            self.runtime_info["integration_dt_rule"] = (
                "row-concentration-bare-phase-average"
            )
        self.runtime_info.update(
            {
                "auto_parameters": auto_parameters,
                "parameterization": ("automatic" if auto_parameters else "fixed"),
                "xi_source": xi_source,
                "dt_source": dt_source,
                "spectral_gain": resolved_spectral_gain,
                "parameter_profile": parameter_profile,
            }
        )


class PLBSB(PLSBVariant):
    """Phase-leading ballistic simulated bifurcation."""

    variant = "PL-bSB"
    coupling_mode = "ballistic"


class PLDSB(PLSBVariant):
    """Phase-leading discrete simulated bifurcation."""

    variant = "PL-dSB"
    coupling_mode = "discrete"


# Result calculation and command line


def as_numpy(value):
    if torch is not None and isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def resolve_backend(name: str) -> str:
    if name == "auto":
        return (
            "gpu-float32"
            if torch is not None and torch.cuda.is_available()
            else "cpu-float32"
        )
    if name == "gpu":
        return "gpu-float32"
    if name == "cpu":
        return "cpu-float32"
    return name


def parse_phase_lead(value: str):
    if value == "portfolio":
        return value
    try:
        if "," in value:
            return tuple(float(item) for item in value.split(","))
        return float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "phase lead must be a float, comma-separated floats, or portfolio"
        ) from error


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run PL-bSB or PL-dSB on a weighted Max-Cut graph.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            "Fixed tau portfolio: batch 1: (0.1); 2: (0, 0.1); "
            "3: (0, 0.005, 0.1); batch >= 4: the first min(batch, 8) values "
            "of (0, 0.005, 0.05, 0.1, 0.25, 0.5, 1, 2)."
        ),
    )
    parser.add_argument("graph", help="GSET/RUD file or weighted edge list")
    parser.add_argument(
        "--format",
        dest="graph_format",
        choices=("auto", "gset", "edgelist"),
        default="auto",
        help="input graph format",
    )
    parser.add_argument(
        "--variant",
        choices=("PLbSB", "PLdSB", "both"),
        default="both",
        help="PLSB variant to run",
    )
    parser.add_argument("--n-iter", type=int, default=10000, help="iteration count")
    parser.add_argument("--batch-size", type=int, default=128, help="trajectory count")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument(
        "--auto-parameters",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "use the field-aware force/curvature parameterization; "
            "--no-auto-parameters uses native xi/dt and a fixed tau portfolio"
        ),
    )
    parser.add_argument("--xi", type=float, help="coupling-scale override")
    parser.add_argument(
        "--spectral-gain",
        type=float,
        help="effective-gain override for automatic parameterization",
    )
    parser.add_argument("--dt", type=float, help="integration-step override")
    parser.add_argument(
        "--phase-lead",
        type=parse_phase_lead,
        default="portfolio",
        help=(
            "tau: a scalar, comma-separated values, or 'portfolio' "
            "(graph-dependent with automatic parameters, fixed otherwise)"
        ),
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "cpu", "gpu"),
        default="auto",
        help="execution backend",
    )
    parser.add_argument(
        "--no-cuda-graph",
        action="store_true",
        help="disable CUDA graph capture",
    )
    parser.add_argument("--output", help="save the best spin vector as .npy")
    parser.add_argument("--json", dest="json_output", help="save run summary as JSON")
    return parser


def solve_variant(solver_type, matrix, args, backend):
    solver = solver_type(
        matrix,
        n_iter=args.n_iter,
        batch_size=args.batch_size,
        dt=args.dt,
        xi=args.xi,
        spectral_gain=args.spectral_gain,
        auto_parameters=args.auto_parameters,
        phase_lead=args.phase_lead,
        backend=backend,
        cuda_graph=not args.no_cuda_graph,
        seed=args.seed,
    ).update()
    energy = solver.calc_energy()
    energies = as_numpy(energy).reshape(-1)
    cuts = as_numpy(solver.calc_cut(energy=energy)).reshape(-1)
    best_index = int(np.argmax(cuts))
    spins = as_numpy(solver.spins())[:, best_index].astype(np.int8)
    return {
        "variant": solver.variant,
        "selected_batch_index": best_index,
        "selected_cut": float(cuts[best_index]),
        "mean_cut": float(np.mean(cuts)),
        "selected_energy": float(energies[best_index]),
        "cut_standard_deviation": float(np.std(cuts)),
        "spins": spins,
        "runtime_info": dict(solver.runtime_info),
    }


def main(argv=None):
    args = build_parser().parse_args(argv)
    matrix, graph_info = read_maxcut_graph(args.graph, args.graph_format)
    solver_types = {
        "PLbSB": (PLBSB,),
        "PLdSB": (PLDSB,),
        "both": (PLBSB, PLDSB),
    }[args.variant]
    backend = resolve_backend(args.backend)

    results = []
    for solver_type in solver_types:
        result = solve_variant(solver_type, matrix, args, backend)
        spins = result.pop("spins")
        if args.output:
            output_path = Path(args.output).expanduser()
            spin_path = (
                output_path
                if len(solver_types) == 1
                else output_path.with_name(
                    f"{output_path.stem}_{result['variant']}{output_path.suffix}"
                )
            )
            spin_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(spin_path, spins)
            result["spin_output"] = str(spin_path.resolve())
        results.append(result)
        runtime_info = result["runtime_info"]
        print(
            f"{result['variant']}: best={result['selected_cut']:.9g}, "
            f"mean={result['mean_cut']:.9g}, "
            f"xi={runtime_info['xi']:.9g}, "
            f"dt={runtime_info['dt']:.9g}, "
            f"intrinsic={'on' if runtime_info['auto_parameters'] else 'off'}, "
            f"seconds={runtime_info['update_seconds']:.6f}"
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
