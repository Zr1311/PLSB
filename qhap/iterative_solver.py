"""Seed, run and score one bSB or PLbSB partition in an iterative QHap round."""
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.sparse import csr_matrix
import torch

from . import iterative_dynamics
from .coupling_product import coupling_product


FIXED_PHASE_LEADS = (0.0, 0.005, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0)

def fixed_phase_portfolio(batch_size):
    batch_size = int(batch_size)
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    if batch_size == 1:
        return (0.1,)
    if batch_size == 2:
        return (0.0, 0.1)
    if batch_size == 3:
        return (0.0, 0.005, 0.1)
    return FIXED_PHASE_LEADS[:batch_size]

def validate_rule(config):
    if set(config) != {'rule', 'scale'} or config['rule'] != 'fixed_scaled':
        raise ValueError('Expected a fixed_scaled rule and scale')
    if config['scale'] not in {0.001, 0.01, 0.1, 1.0}:
        raise ValueError('Scale is outside the declared range study')
    return dict(config)

def automatic_tau(matrix, xi, n_iter, config, dt=1., batch_size=128):
    validate_rule(config)
    if not math.isfinite(float(xi)) or xi <= 0. or not math.isfinite(float(dt)) or dt <= 0.:
        raise ValueError('xi and dt must be finite and positive')
    levels = np.asarray(np.asarray(fixed_phase_portfolio(batch_size), dtype=np.float64) * config['scale'], dtype=np.float32)
    # Match configure_phase_lead in the source PLSB.py, including contiguous groups.
    indices = np.minimum((np.arange(batch_size) * levels.size) // batch_size, levels.size - 1)
    tau = levels[indices].astype(np.float64)
    return tau, {'rule': 'fixed_scaled', 'scale': float(config['scale']), 'xi': float(xi), 'dt': float(dt),
                 'n_iter': int(n_iter), 'batch_size': int(batch_size),
                 'portfolio_levels': levels.astype(float).tolist(),
                 'portfolio_indices': indices.tolist(), 'tau': tau.tolist(),
                 'assignment': 'contiguous equal groups, as in original PLSB',
                 'constant_across_steps': True, 'constant_across_batch': False,
                 'independent_of_graph_and_outer_round': True,
                 'uses_truth_or_archived_solution': False}


_BSB_SOURCE_SHA256 = None


def resolve_options(solver='bsb', batch_size=None, seed=None, journal=None, tau_rule=None):
    if solver not in {'bsb', 'plbsb'}:
        raise ValueError('Only bSB and coupling-only PLbSB are supported')
    if batch_size is not None and batch_size < 1:
        raise ValueError('batch size must be positive')
    if seed is not None and seed < 0:
        raise ValueError('seed must be nonnegative')
    rule = None
    if tau_rule:
        rule = json.loads(Path(tau_rule).read_text(encoding='utf-8'))
        rule = validate_rule(rule)
    if solver == 'plbsb' and rule is None:
        rule = {'rule': 'fixed_scaled', 'scale': 0.001}
    if solver == 'bsb' and rule is not None:
        raise ValueError('The bSB baseline has no lead time')
    return {'solver': solver, 'batch_size': batch_size, 'seed': seed,
            'journal': str(journal) if journal else None, 'tau_rule': rule}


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
        _BSB_SOURCE_SHA256 = hashlib.sha256(Path(iterative_dynamics.__file__).read_bytes()).hexdigest()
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
    solver_type, extra = iterative_dynamics.SB, {}
    if solver_name == 'plbsb':
        tau, metadata = automatic_tau(matrix, float(xi.item()), int(n_iter), options['tau_rule'],
                                      batch_size=int(batch_size))
        solver_type, extra = iterative_dynamics.PLbSB, {'tau': tau}
        record['tau_calculation'] = metadata
    solver = solver_type(coupling, n_iter=n_iter, xi=xi, dt=1.,
                         batch_size=batch_size, device=device, **extra)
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
    if solver_name == 'plbsb':
        record['selected_tau'] = float(tau[selected] if isinstance(tau, np.ndarray) else tau)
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
