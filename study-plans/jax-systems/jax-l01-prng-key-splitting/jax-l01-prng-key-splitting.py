import jax
import jax.numpy as jnp

def dropout_masks(seed, num_layers, shape, keep_prob):
    """
    Returns: stacked per-layer keep masks of shape (num_layers, *shape)
    """
    key = jax.random.key(seed)
    masks = []
    for _ in range(num_layers):
        key, layer_key = jax.random.split(key)
        masks.append(jax.random.bernoulli(layer_key, keep_prob, tuple(shape)))
    return jnp.stack(masks)