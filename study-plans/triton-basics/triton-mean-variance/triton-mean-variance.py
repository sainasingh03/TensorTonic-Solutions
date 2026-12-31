import torch
import triton
import triton.language as tl


@triton.jit
def mean_var_kernel(x_ptr, sum_ptr, sumsq_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n

    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float64)
    origin = tl.load(x_ptr).to(tl.float64)
    delta = tl.where(mask, x - origin, 0.0)
    block_sum = tl.sum(delta, axis=0)
    block_sumsq = tl.sum(delta * delta, axis=0)

    tl.atomic_add(sum_ptr, block_sum)
    tl.atomic_add(sumsq_ptr, block_sumsq)


def solve(x: torch.Tensor, mean_out: torch.Tensor, var_out: torch.Tensor) -> None:
    n = x.numel()
    sum_buf = torch.zeros(1, device='cuda', dtype=torch.float64)
    sumsq_buf = torch.zeros(1, device='cuda', dtype=torch.float64)
    BLOCK_SIZE = 1024
    grid = ((n + BLOCK_SIZE - 1) // BLOCK_SIZE,)
    mean_var_kernel[grid](x, sum_buf, sumsq_buf, n, BLOCK_SIZE=BLOCK_SIZE)
    mean_delta = sum_buf / n
    mean = x[0].double() + mean_delta
    var = sumsq_buf / n - mean_delta * mean_delta
    mean_out.copy_(mean)
    var_out.copy_(var)
