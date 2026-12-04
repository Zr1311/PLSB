"""Native PLbSB with endogenous parameters and the QHap sparse coupling product."""
from solvers import PLSB
from QHap.coupling_product import coupling_product


class PhasingPLBSB(PLSB.PLBSB):
    def matmul_torch(self, value):
        if self._dense_J is not None:
            return super().matmul_torch(value)
        return coupling_product(self.J, value)


def create_solver(matrix, n_iter, batch_size, solve_seed, backend):
    return PhasingPLBSB(matrix, n_iter=n_iter, batch_size=batch_size,
                       backend=backend + "-float32", seed=solve_seed)
