import jax
import jax.numpy as jnp
from jax import lax

def blockwise_attention(q, k, v, block_size, causal):
    """
    Returns: float32 attention output of shape (Tq, d)
    """
    tq, d = q.shape
    n_blocks = k.shape[0] // block_size
    k_blocks = k.reshape(n_blocks, block_size, d)
    v_blocks = v.reshape(n_blocks, block_size, d)
    starts = jnp.arange(n_blocks) * block_size
    q_pos = jnp.arange(tq)
    scale = 1.0 / jnp.sqrt(jnp.float32(d))

    def step(carry, block):
        m, l, acc = carry
        k_b, v_b, start = block
        s = (q @ k_b.T) * scale
        if causal:
            k_pos = start + jnp.arange(block_size)
            s = jnp.where(q_pos[:, None] >= k_pos[None, :], s, -jnp.inf)
        m_new = jnp.maximum(m, s.max(axis=1))
        p = jnp.exp(s - m_new[:, None])
        correction = jnp.exp(m - m_new)
        l = l * correction + p.sum(axis=1)
        acc = acc * correction[:, None] + p @ v_b
        return (m_new, l, acc), None

    init = (jnp.full((tq,), -jnp.inf), jnp.zeros((tq,)), jnp.zeros((tq, d)))
    (m, l, acc), _ = lax.scan(step, init, (k_blocks, v_blocks, starts))
    return acc / l[:, None]