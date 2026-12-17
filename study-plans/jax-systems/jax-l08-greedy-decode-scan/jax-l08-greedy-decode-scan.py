import jax
import jax.numpy as jnp
from jax import lax

def greedy_decode(params, start_tokens, h0, num_steps):
    """
    Returns: dict with tokens (B, num_steps) int32 and log_probs (B, num_steps) float32
    """
    def step(carry, _):
        hidden, token = carry
        hidden = jnp.tanh(params["embed"][token] + hidden @ params["w_hh"] + params["b_h"])
        logits = hidden @ params["w_out"] + params["b_out"]
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        next_token = jnp.argmax(logits, axis=-1).astype(jnp.int32)
        chosen = jnp.take_along_axis(log_probs, next_token[:, None], axis=-1)[:, 0]
        return (hidden, next_token), (next_token, chosen)

    _, (tokens, log_probs) = lax.scan(step, (h0, start_tokens), None, length=num_steps)
    return {"tokens": tokens.T, "log_probs": log_probs.T}