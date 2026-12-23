import torch

def column_parallel_mlp(x, weight_shards, bias_shards=None):
    """
    Returns: dictionary containing local and full activations
    """
    full_weight = torch.cat(weight_shards, dim=1)
    full_activation = x @ full_weight
    if bias_shards is not None:
        full_activation = full_activation + torch.cat(bias_shards)
    shard_widths = [weight.shape[1] for weight in weight_shards]
    return {
        "local_activations": list(torch.split(full_activation, shard_widths, dim=1)),
        "full_activation": full_activation,
    }
