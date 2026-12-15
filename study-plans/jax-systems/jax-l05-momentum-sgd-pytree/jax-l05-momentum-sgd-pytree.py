import jax

def momentum_sgd_step(params, grads, velocity, learning_rate, momentum):
    """
    Returns: (new_params, new_velocity), two pytrees shaped like params
    """
    new_velocity = jax.tree.map(lambda v, g: momentum * v + g, velocity, grads)
    new_params = jax.tree.map(lambda p, v: p - learning_rate * v, params, new_velocity)
    return new_params, new_velocity