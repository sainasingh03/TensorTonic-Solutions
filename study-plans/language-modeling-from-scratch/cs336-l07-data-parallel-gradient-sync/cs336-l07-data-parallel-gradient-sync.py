import torch

def data_parallel_gradient_sync(parameter_replicas, gradient_replicas, learning_rate):
    """
    Returns: dictionary containing mean gradients and updated replicas
    """
    world_size = len(parameter_replicas)
    parameters = parameter_replicas[0]
    flat_gradients = torch.stack([
        torch.cat([
            torch.zeros(parameter.numel(), dtype=torch.float32, device=parameter.device)
            if gradient is None else gradient.float().reshape(-1)
            for parameter, gradient in zip(parameters, rank_gradients)
        ])
        for rank_gradients in gradient_replicas
    ])
    flat_mean = flat_gradients.mean(dim=0)
    if not torch.isfinite(flat_mean).all():
        wide_mean = flat_gradients.double().mean(dim=0).float()
        flat_mean = torch.where(torch.isfinite(flat_mean), flat_mean, wide_mean)

    sizes = [parameter.numel() for parameter in parameters]
    mean_gradients = [
        piece.reshape(parameter.shape).to(parameter.dtype)
        for piece, parameter in zip(torch.split(flat_mean, sizes), parameters)
    ]
    updated = [
        (parameter.float() - learning_rate * mean.float()).to(parameter.dtype)
        for parameter, mean in zip(parameters, mean_gradients)
    ]
    updated_replicas = [[tensor.clone() for tensor in updated] for _ in range(world_size)]
    return {"mean_gradients": mean_gradients, "updated_replicas": updated_replicas}
