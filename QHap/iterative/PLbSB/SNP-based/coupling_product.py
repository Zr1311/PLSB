"""Deterministic sparse products for the QHap application solvers."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import torch

torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def coupling_product(matrix, rhs):
    if matrix.is_cuda:
        from ordered_spmm import ordered_spmm
        return ordered_spmm(matrix, rhs)
    return torch.sparse.mm(matrix, rhs)
