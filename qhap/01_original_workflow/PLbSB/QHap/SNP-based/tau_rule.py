"""The original PLSB fixed-default lead portfolio, unchanged."""
import math
import numpy as np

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
