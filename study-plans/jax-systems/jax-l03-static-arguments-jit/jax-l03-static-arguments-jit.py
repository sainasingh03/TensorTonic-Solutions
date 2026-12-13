from functools import partial

import jax
import jax.numpy as jnp


@partial(jax.jit, static_argnames="num_heads")
def per_head_rms_norm(x, num_heads):
    """
    Returns: dict with heads of shape (B, H, T, D // H) and merged of shape (B, T, D)
    """
    batch, length, width = x.shape
    head_dim = width // num_heads
    heads = x.reshape(batch, length, num_heads, head_dim).transpose(0, 2, 1, 3)
    mean_square = jnp.mean(heads * heads, axis=-1, keepdims=True)
    heads = heads * jax.lax.rsqrt(mean_square + 1e-6)
    merged = heads.transpose(0, 2, 1, 3).reshape(batch, length, width)
    return {"heads": heads, "merged": merged}