"""One constant lead time per solver call, calculated without the truth VCF."""
import math
import numpy as np


def automatic_tau(matrix, xi, coefficient):
    xi, coefficient = float(xi), float(coefficient)
    if not math.isfinite(xi) or xi <= 0:
        raise ValueError('xi must be finite and positive')
    if not math.isfinite(coefficient) or coefficient < 0:
        raise ValueError('coefficient must be finite and nonnegative')
    # ||J||_infinity bounds the spectral radius for the symmetric input graph.
    # sqrt(1 + xi*||J||_infinity) is a conservative initial curvature scale.
    radius_bound = float(np.asarray(abs(matrix).sum(axis=1)).max())
    time_scale = 2. / math.sqrt(1. + xi * radius_bound)
    tau = coefficient * time_scale
    return tau, {'rule': 'curvature_time_v1', 'coefficient': coefficient,
                 'absolute_row_sum_bound': radius_bound, 'xi': xi,
                 'time_scale': time_scale, 'tau': tau,
                 'constant_across_batch_and_steps': True}
