from functools import partial

import jax
import jax.numpy as jnp


@partial(jax.jit, static_argnames="length")
def _pad_rows(tokens, lengths, pad_id, length):
    starts = jnp.cumsum(lengths) - lengths
    positions = jnp.arange(length)
    index = jnp.clip(starts[:, None] + positions[None, :], 0, tokens.shape[0] - 1)
    mask = positions[None, :] < lengths[:, None]
    padded = jnp.where(mask, tokens[index], pad_id).astype(jnp.int32)
    return {"tokens": padded, "mask": mask}


def pad_to_bucket(tokens, lengths, buckets, pad_id):
    """
    Returns: dict with the padded int32 tokens and the bool mask, both of shape (B, L)
    """
    longest = int(jnp.max(lengths))
    length = min(size for size in buckets if size >= longest)
    return _pad_rows(tokens, lengths, pad_id, length)
