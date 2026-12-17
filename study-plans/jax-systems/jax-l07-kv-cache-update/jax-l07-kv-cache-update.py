import jax
import jax.numpy as jnp
from jax import lax

def kv_cache_update(key_cache, value_cache, new_keys, new_values, position):
    """
    Returns: dict with updated key_cache, value_cache and the new length
    """
    start = (0, position, 0, 0)
    keys = lax.dynamic_update_slice(key_cache, new_keys.astype(key_cache.dtype), start)
    values = lax.dynamic_update_slice(value_cache, new_values.astype(value_cache.dtype), start)
    length = (position + new_keys.shape[1]).astype(jnp.int32)
    return {"key_cache": keys, "value_cache": values, "length": length}