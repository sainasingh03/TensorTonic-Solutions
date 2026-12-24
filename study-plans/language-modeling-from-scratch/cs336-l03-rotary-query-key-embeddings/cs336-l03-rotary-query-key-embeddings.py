import torch

def rotary_embed(q, k, positions, inv_freq):
    """
    Returns: dictionary containing q_rotated and k_rotated
    """
    angles = positions.float().unsqueeze(-1) * inv_freq.float()
    angles = angles.unsqueeze(-3)
    cosine = torch.cos(angles)
    sine = torch.sin(angles)
    top_row = torch.stack((cosine, -sine), dim=-1)
    bottom_row = torch.stack((sine, cosine), dim=-1)
    rotation = torch.stack((top_row, bottom_row), dim=-2)

    def rotate(tensor):
        pairs = tensor.float().reshape(*tensor.shape[:-1], -1, 2)
        rotated = torch.einsum("...ij,...j->...i", rotation, pairs)
        return rotated.flatten(-2).to(tensor.dtype)

    return {"q_rotated": rotate(q), "k_rotated": rotate(k)}
