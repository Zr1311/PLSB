"""Phase-leading ballistic coupling and lead-time assignment for iterative QHap-fast."""
import math

import numpy as np
import torch

from qhap.coupling_product import coupling_product
from qhap.iterative.bSB.solver import SB


DEFAULT_TAU_SCALE = 0.001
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


class PLbSB(SB):
    def __init__(self, *args, tau=0., **kwargs):
        super().__init__(*args, **kwargs)
        values = np.asarray(tau, dtype=np.float64)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError('tau must be finite and nonnegative')
        if values.ndim == 0:
            self.tau = float(values)
        elif values.shape == (self.batch_size,):
            self.tau = torch.as_tensor(values, dtype=self.x.dtype,
                                       device=self.device).reshape(1, self.batch_size)
        else:
            raise ValueError('tau must be scalar or have one entry per trajectory')
        self.zero_lead = bool(np.all(values == 0.))

    def coupling_coordinate(self):
        if self.zero_lead:
            return self.x
        return torch.clamp(self.x + self.tau * self.y, min=-1., max=1.)

    def update_b(self,beta=1):
        # beta = beta
        for i in range(self.n_iter):
            if self.tabu is None:
                self.y += (-(1 - self.p[i])*self.x + self.xi * (coupling_product(self.A, self.coupling_coordinate())+self.h)) * self.dt
            else:
                num_tabu_sample = self.tabu.shape[1]
                if num_tabu_sample > 1:
                    num_tabu = self.num_tabu
                    tabu_index = np.random.randint(0, num_tabu_sample, num_tabu)
                    # tabu_index = np.random.choice(num_tabu_sample,num_tabu,replace=False) ### 这里能重复关不关键
                    t = beta*(self.tabu[:, tabu_index].sum(dim=1, keepdim=True)/num_tabu)

                    self.y += (-(1 - self.p[i])*self.x + self.xi * (coupling_product(self.A,self.coupling_coordinate())+self.h-t)) * self.dt
                else:
                    self.y += (-(1 - self.p[i])*self.x + self.xi * (coupling_product(self.A,self.coupling_coordinate())+self.h-self.tabu)) * self.dt
            self.x += self.dt * self.y

            cond = torch.abs(self.x) > 1
            self.x = torch.where(cond, torch.sign(self.x), self.x)
            self.y = torch.where(cond, torch.zeros_like(self.y), self.y)
