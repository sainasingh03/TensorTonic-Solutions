import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

def clip_by_global_norm(grads, max_norm):
    """
    Returns: dict with the clipped pytree and the float32 global norm
    """
    flat, unravel = ravel_pytree(grads)
    vector = flat.astype(jnp.float32)
    global_norm = jnp.sqrt(jnp.sum(jnp.square(vector)))
    scale = jnp.where(global_norm > max_norm, max_norm / global_norm, 1.0)
    clipped = unravel((vector * scale).astype(flat.dtype))
    return {"clipped": clipped, "global_norm": global_norm}
