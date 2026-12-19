import torch

def vision_transformer_patchify(images, patch_height, patch_width):
    """
    Returns: dictionary containing patch tokens and grid coordinates
    """
    batch, channels, height, width = images.shape
    windows = images.unfold(2, patch_height, patch_height)
    windows = windows.unfold(3, patch_width, patch_width)
    patch_rows, patch_columns = windows.shape[2], windows.shape[3]
    tokens = windows.permute(0, 2, 3, 1, 4, 5).reshape(
        batch,
        patch_rows * patch_columns,
        channels * patch_height * patch_width,
    )
    coordinates = torch.cartesian_prod(
        torch.arange(patch_rows, device=images.device),
        torch.arange(patch_columns, device=images.device),
    )
    return {"tokens": tokens, "coordinates": coordinates}
