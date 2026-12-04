"""Graph-only genomic-prefix refinement used in the single-pass comparison.

The fixed SNP graph and genomic vertex order determine all moves.
Evaluation against the truth VCF is performed by the separate evaluator.
"""
import time
import numpy as np
from scipy.sparse import triu


def refine_prefixes(matrix, spins, node_coordinates, max_moves=10):
    """Increase the existing Ising cut by at most max_moves prefix flips.

    The cut convention is C(s)=(s.T J s-sum(J))/4. Each gain is computed from
    all edges crossing a genomic boundary. Input matrix, node order and
    supplied spins remain unchanged. Returns a new spin vector and a log.
    """
    started = time.perf_counter()
    a = matrix.astype(np.float64).tocsr()
    s = np.asarray(spins, dtype=np.float64).copy()
    coordinates = np.asarray(node_coordinates, dtype=np.int64)
    if a.shape != (len(s), len(s)) or coordinates.shape != s.shape:
        raise ValueError('Matrix, spins and original node coordinates must agree')
    if not np.all(np.isin(s, [-1., 1.])) or len(np.unique(coordinates)) != len(s):
        raise ValueError('Binary spins and unique coordinates are required')
    if type(max_moves) is not int or max_moves < 0:
        raise ValueError('max_moves must be a nonnegative integer')
    if (a - a.T).nnz or np.any(a.diagonal()) or not np.all(np.isfinite(a.data)):
        raise ValueError('The preserved finite symmetric zero-diagonal graph is required')
    upper = triu(a, 1, format='coo')
    order = np.argsort(coordinates, kind='stable')
    rank = np.empty_like(order)
    rank[order] = np.arange(len(s))
    left = np.minimum(rank[upper.row], rank[upper.col])
    right = np.maximum(rank[upper.row], rank[upper.col])
    tolerance = 64 * np.finfo(np.float64).eps * max(1., float(np.abs(upper.data).sum()))
    moves = []
    for _ in range(max_moves):
        if len(s) < 2 or not upper.nnz:
            break
        weights = -upper.data * s[upper.row] * s[upper.col]
        difference = (np.bincount(left, weights=weights, minlength=len(s)) -
                      np.bincount(right, weights=weights, minlength=len(s)))
        gains = np.cumsum(difference)[:-1]
        boundary = int(np.argmax(gains))
        gain = float(gains[boundary])
        if gain <= tolerance:
            break
        s[order[:boundary + 1]] *= -1
        moves.append(dict(left_coordinate=int(coordinates[order[boundary]]),
                          right_coordinate=int(coordinates[order[boundary + 1]]),
                          nodes_flipped=boundary + 1, predicted_cut_gain=gain))
    return s, dict(moves=moves, max_moves=max_moves, roundoff_tolerance=tolerance,
                   seconds=time.perf_counter() - started,
                   algorithm='greedy positive genomic-prefix cut gain',
                   scope='proposed extra refinement; not the coupling-only algorithm')
