import jax
import jax.numpy as jnp

def speculative_accept(draft_tokens, draft_probs, target_probs, accept_uniforms, sample_uniforms):
    """
    Returns: dict with num_accepted (B,) int32 and tokens (B, G + 1) int32
    """
    batch, gamma = draft_tokens.shape
    vocab = draft_probs.shape[-1]
    q = jnp.take_along_axis(draft_probs, draft_tokens[..., None], axis=-1)[..., 0]
    p = jnp.take_along_axis(target_probs[:, :gamma], draft_tokens[..., None], axis=-1)[..., 0]
    passed = accept_uniforms < p / q
    num_accepted = jnp.cumprod(passed.astype(jnp.int32), axis=1).sum(axis=1)

    rows = jnp.arange(batch)
    padded_draft = jnp.concatenate([draft_probs, jnp.zeros((batch, 1, vocab), draft_probs.dtype)], axis=1)
    residual = jnp.maximum(target_probs[rows, num_accepted] - padded_draft[rows, num_accepted], 0.0)
    cdf = jnp.cumsum(residual / residual.sum(axis=-1, keepdims=True), axis=-1)
    correction = jnp.minimum(jnp.sum(cdf <= sample_uniforms[:, None], axis=-1), vocab - 1)

    positions = jnp.arange(gamma + 1)
    padded_tokens = jnp.concatenate([draft_tokens, jnp.zeros((batch, 1), draft_tokens.dtype)], axis=1)
    count = num_accepted[:, None]
    tokens = jnp.where(positions < count, padded_tokens, jnp.where(positions == count, correction[:, None], -1))
    return {"num_accepted": num_accepted.astype(jnp.int32), "tokens": tokens.astype(jnp.int32)}