"""Ballistic simulated bifurcation in the iterative SNP-based QHap-fast workflow."""
import numpy as np
import torch

from qhap.coupling_product import coupling_product


class SB:
    def __init__(self, A, h=0, tabu=None ,dt=1.,  n_iter=1000, xi=None, sk=False, batch_size=10, num_tabu=2, device='cpu'):
        self.N = A.shape[0]
        self.A = A
        self.h = h
        self.tabu=tabu
        # self.A_sparse = csr_matrix(A)
        # The number of node
        self.batch_size = batch_size
        self.dt = dt
        self.M = 5
        self.n_iter = n_iter
        self.device = device
        self.p = np.linspace(0, 1,self.n_iter)
        self.dm = self.dt / self.M
        self.num_tabu = num_tabu
        self.sk = sk
        self.xi = xi
        if xi is None:
            if sk:
                self.xi = 0.7 * np.sqrt(self.N-1) / np.sqrt((self.A ** 2).sum())
            else:
                self.xi = 1 / np.abs(self.A.sum(axis=1)).max()


        self.initialize()

    def initialize(self):
        self.x = 0.01 * (torch.rand(self.N, self.batch_size, device=self.device)-0.5)
        self.y = 0.01 * (torch.rand(self.N, self.batch_size, device=self.device)-0.5)

    def update_b(self,beta=1):
        # beta = beta
        for i in range(self.n_iter):
            if self.tabu is None:
                self.y += (-(1 - self.p[i])*self.x + self.xi * (coupling_product(self.A, self.x)+self.h)) * self.dt
            else:
                num_tabu_sample = self.tabu.shape[1]
                if num_tabu_sample > 1:
                    num_tabu = self.num_tabu
                    tabu_index = np.random.randint(0, num_tabu_sample, num_tabu)
                    # tabu_index = np.random.choice(num_tabu_sample,num_tabu,replace=False) ### 这里能重复关不关键
                    t = beta*(self.tabu[:, tabu_index].sum(dim=1, keepdim=True)/num_tabu)

                    self.y += (-(1 - self.p[i])*self.x + self.xi * (coupling_product(self.A,self.x)+self.h-t)) * self.dt
                else:
                    self.y += (-(1 - self.p[i])*self.x + self.xi * (coupling_product(self.A,self.x)+self.h-self.tabu)) * self.dt
            self.x += self.dt * self.y

            cond = torch.abs(self.x) > 1
            self.x = torch.where(cond, torch.sign(self.x), self.x)
            self.y = torch.where(cond, torch.zeros_like(self.y), self.y)
