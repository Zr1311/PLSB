"""Native bSB with a step-size pilot and the QHap sparse coupling product."""
import time
from types import SimpleNamespace

import torch

from solvers import SB
from qhap.coupling_product import coupling_product


class PhasingBSB(SB.BSB):
    def _matmul_torch(self, value):
        if self._dense_J is not None:
            return super()._matmul_torch(value)
        return coupling_product(self.J, value)


def create_solver(matrix, n_iter, batch_size, solve_seed, backend, started):
    args = SimpleNamespace(dt=None, n_iter=n_iter, backend=backend, device=None,
                           no_cuda_graph=False, seed=solve_seed, xi=None, mode="bSB")
    dt = SB.select_dt(matrix, None, args, solver_class=PhasingBSB)
    if backend == "gpu":
        torch.cuda.synchronize()
    pilot_seconds = time.perf_counter() - started
    solver = PhasingBSB(matrix, n_iter=n_iter, batch_size=batch_size, dt=dt,
                        backend=backend + "-float32", seed=solve_seed)
    return solver, pilot_seconds
