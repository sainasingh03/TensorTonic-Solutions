import jax
import jax.numpy as jnp

def beam_search_step(beam_scores, log_probs, histories, cache):
    """
    Returns: dict with scores, tokens, parents (B, K), histories (B, K, L + 1) and the reordered cache
    """
    batch, beams, vocab = log_probs.shape
    totals = (beam_scores[:, :, None] + log_probs).reshape(batch, beams * vocab)
    better = totals[:, None, :] > totals[:, :, None]
    rank = jnp.sum(better, axis=-1)
    is_pick = rank[:, None, :] == jnp.arange(beams)[None, :, None]
    flat_index = jnp.argmax(is_pick.astype(jnp.int32), axis=-1)
    scores = jnp.take_along_axis(totals, flat_index, axis=-1)
    parents = (flat_index // vocab).astype(jnp.int32)
    tokens = (flat_index % vocab).astype(jnp.int32)
    rows = jnp.arange(batch)[:, None]
    new_histories = jnp.concatenate([histories[rows, parents], tokens[:, :, None]], axis=-1)
    return {
        "scores": scores,
        "tokens": tokens,
        "parents": parents,
        "histories": new_histories,
        "cache": jax.tree_util.tree_map(lambda leaf: leaf[rows, parents], cache),
    }
