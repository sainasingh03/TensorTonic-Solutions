import jax
import jax.numpy as jnp

def batched_attention(q: jax.Array, k: jax.Array, v: jax.Array) -> jax.Array:
    """
    Returns the attention output of shape (B, H, Tq, Dv) with the dtype of q.
    """
    def one_head_attn(q_h, k_h, v_h):
        D = k_h.shape[-1]
        qk = jax.nn.softmax(q_h@k_h.mT/jnp.sqrt(D).astype(q_h.dtype), -1) # bxq_txk_t
        print(q_h.shape, k_h.shape, k_h.mT.shape)
        print(qk.shape, v_h.shape)
        return qk@v_h

    # BxHxTxD
    return jax.vmap(
        # HxTxD
        jax.vmap(one_head_attn)
    )(q,k,v)
    