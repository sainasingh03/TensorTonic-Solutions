import jax
import jax.numpy as jnp

def gqa_decode_step(query, key_cache, value_cache, lengths):
    """
    Returns: float32 attention output of shape (B, Hq, D)
    """
    batch, query_heads, dim = query.shape
    slots, kv_heads = key_cache.shape[1], key_cache.shape[2]
    group = query_heads // kv_heads
    q = query.reshape(batch, kv_heads, group, dim)
    keys = key_cache.astype(jnp.float32)
    values = value_cache.astype(jnp.float32)
    scores = jnp.einsum("bkgd,bskd->bkgs", q, keys) / jnp.sqrt(jnp.float32(dim))
    valid = jnp.arange(slots)[None, :] < lengths[:, None]
    scores = jnp.where(valid[:, None, None, :], scores, -jnp.inf)
    weights = jax.nn.softmax(scores, axis=-1)
    out = jnp.einsum("bkgs,bskd->bkgd", weights, values)
    return out.reshape(batch, query_heads, dim)
