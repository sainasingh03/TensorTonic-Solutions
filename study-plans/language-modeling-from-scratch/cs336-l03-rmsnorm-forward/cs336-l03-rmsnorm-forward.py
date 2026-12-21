import torch
import torch.nn.functional as F

def rmsnorm(x, g, epsilon):
    """
    Returns: RMS-normalized tensor
    """
    # The reduction can overflow before the square root brings it back into range.
    values = x.float()
    limit = torch.finfo(values.dtype)
    if (not torch.isfinite(values.square().sum(dim=-1) + epsilon).all()
            or epsilon < limit.tiny or epsilon > limit.max):
        values = x.double()
    normalized = F.rms_norm(values, (x.shape[-1],), weight=g.to(values.dtype), eps=float(epsilon))
    return normalized.to(x.dtype)
