import jax
import jax.numpy as jnp

def apply_rope(q, k, positions, base):
    """
    Returns: dict with rotated q and k, same shapes, float32
    """
    dim = q.shape[-1]
    half = dim // 2
    inv_freq = base ** (-2.0 * jnp.arange(half, dtype=jnp.float32) / dim)
    angles = positions.astype(jnp.float32)[:, None] * inv_freq[None, :]
    cos = jnp.cos(angles)
    sin = jnp.sin(angles)
    rotation = jnp.stack([jnp.stack([cos, -sin], axis=-1), jnp.stack([sin, cos], axis=-1)], axis=-2)

    def rotate(x):
        pairs = jnp.stack([x[..., :half], x[..., half:]], axis=-1)
        turned = jnp.einsum("tpij,thpj->thpi", rotation, pairs)
        return jnp.concatenate([turned[..., 0], turned[..., 1]], axis=-1)

    return {"q": rotate(q), "k": rotate(k)}
