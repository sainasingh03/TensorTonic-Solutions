import torch
import torch.nn.functional as F

def alpha_go_residual_block(x, conv1_weight, scale1, shift1, conv2_weight, scale2, shift2, epsilon):
    """
    Returns: the torch.float32 residual-block output on the input device.
    """
    def cast(value):
        return value.to(dtype=torch.float32, device=x.device)

    def conv3x3(value, weight):
        batch, _, height, width = value.shape
        patches = F.unfold(value, kernel_size=3, padding=1)
        output = cast(weight).flatten(1) @ patches
        return output.view(batch, -1, height, width)

    def batch_norm(value, scale, shift):
        mean = value.mean(dim=(0, 2, 3), keepdim=True)
        variance = (value - mean).square().mean(dim=(0, 2, 3), keepdim=True)
        normalized = (value - mean) * torch.rsqrt(variance + epsilon)
        return normalized * cast(scale).view(1, -1, 1, 1) + cast(shift).view(1, -1, 1, 1)

    source = cast(x)
    first = F.relu(batch_norm(conv3x3(source, conv1_weight), scale1, shift1))
    second = batch_norm(conv3x3(first, conv2_weight), scale2, shift2)
    return F.relu(source + second)
