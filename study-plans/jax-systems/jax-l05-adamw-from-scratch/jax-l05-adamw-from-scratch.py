import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

def adamw_step(params, grads, state, learning_rate, b1, b2, eps, weight_decay):
    """
    Returns: dict with the updated params and the new optimizer state
    """
    step = state["step"] + 1
    p, unravel = ravel_pytree(params)
    g, _ = ravel_pytree(grads)
    m_old, _ = ravel_pytree(state["mu"])
    v_old, _ = ravel_pytree(state["nu"])
    m = b1 * m_old + (1 - b1) * g
    v = b2 * v_old + (1 - b2) * jnp.square(g)
    m_hat = m / (1 - b1 ** step)
    v_hat = v / (1 - b2 ** step)
    new_p = p - learning_rate * (m_hat / (jnp.sqrt(v_hat) + eps) + weight_decay * p)
    return {"params": unravel(new_p), "state": {"step": step, "mu": unravel(m), "nu": unravel(v)}}
