"""CSR product with a fixed reduction order and no atomic adds.

The default reproducible mode uses this fixed reduction order.
Each program owns one matrix row and one tile of right-hand-side columns.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _csr_product(crow, col, data, rhs, out, columns: tl.constexpr,
                 stride0: tl.constexpr, stride1: tl.constexpr,
                 BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    lanes = tl.program_id(1)*BLOCK_N + tl.arange(0, BLOCK_N)
    start = tl.load(crow+row).to(tl.int32)
    end = tl.load(crow+row+1).to(tl.int32)
    accumulator = tl.full((BLOCK_N,), 0., tl.float32)
    for begin in range(start, end, BLOCK_K):
        offsets = begin + tl.arange(0, BLOCK_K)
        valid = offsets < end
        indices = tl.load(col+offsets, valid, 0).to(tl.int32)
        weights = tl.load(data+offsets, valid, 0.)
        values = tl.load(rhs+indices[:, None]*stride0+lanes[None, :]*stride1,
                         valid[:, None] & (lanes[None, :] < columns), 0.)
        accumulator += tl.sum(weights[:, None]*values, axis=0)
    tl.store(out+row*columns+lanes, accumulator, lanes < columns)


def ordered_spmm(matrix, rhs):
    if (matrix.layout != torch.sparse_csr or not matrix.is_cuda or
            matrix.dtype != torch.float32 or rhs.dtype != torch.float32 or
            rhs.device != matrix.device or rhs.ndim != 2 or rhs.shape[0] != matrix.shape[1]):
        raise ValueError('Expected CUDA float32 CSR matrix and compatible dense RHS')
    out = torch.empty((matrix.shape[0], rhs.shape[1]), dtype=rhs.dtype, device=rhs.device)
    _csr_product[(matrix.shape[0], triton.cdiv(rhs.shape[1], 32))](
        matrix.crow_indices(), matrix.col_indices(), matrix.values(), rhs, out,
        rhs.shape[1], rhs.stride(0), rhs.stride(1), 32, 32,
        num_warps=4, enable_fp_fusion=False)
    return out
