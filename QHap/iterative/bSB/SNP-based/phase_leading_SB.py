"""Original QHap bSB with momentum-extrapolated ballistic coupling only."""
import math
import numpy as np
import torch
from tabu_SB_gpu import SB


class PLbSB(SB):
    def __init__(self, *args, tau=0., **kwargs):
        super().__init__(*args, **kwargs)
        self.tau = float(tau)
        if not math.isfinite(self.tau) or self.tau < 0:
            raise ValueError('tau must be a finite nonnegative scalar')

    def coupling_coordinate(self):
        if self.tau == 0.:
            return self.x
        return torch.clamp(self.x + self.tau * self.y, min=-1., max=1.)

    def update_b(self,beta=1):
        # beta = beta
        for i in range(self.n_iter):
            if self.tabu is None:
                self.y += (-(1 - self.p[i])*self.x + self.xi * (torch.sparse.mm(self.A, self.coupling_coordinate())+self.h)) * self.dt
            else:
                num_tabu_sample = self.tabu.shape[1]
                if num_tabu_sample > 1:
                    num_tabu = self.num_tabu
                    tabu_index = np.random.randint(0, num_tabu_sample, num_tabu)
                    # tabu_index = np.random.choice(num_tabu_sample,num_tabu,replace=False) ### 这里能重复关不关键
                    t = beta*(self.tabu[:, tabu_index].sum(dim=1, keepdim=True)/num_tabu)

                    self.y += (-(1 - self.p[i])*self.x + self.xi * (torch.sparse.mm(self.A,self.coupling_coordinate())+self.h-t)) * self.dt
                else:
                    self.y += (-(1 - self.p[i])*self.x + self.xi * (torch.sparse.mm(self.A,self.coupling_coordinate())+self.h-self.tabu)) * self.dt
            self.x += self.dt * self.y

            cond = torch.abs(self.x) > 1
            self.x = torch.where(cond, torch.sign(self.x), self.x)
            self.y = torch.where(cond, torch.zeros_like(self.y), self.y)
