import jax
import jax.numpy as jnp

def masked_mean(x, mask, axis):
    """
    Returns: mean of the entries where mask is True, 0.0 for empty slices
    """
    total = jnp.sum(jnp.where(mask, x, 0.0), axis=axis)
    count = jnp.sum(mask, axis=axis)
    mean = total / jnp.maximum(count, 1)
    return jnp.where(count > 0, mean, 0.0).astype(x.dtype)