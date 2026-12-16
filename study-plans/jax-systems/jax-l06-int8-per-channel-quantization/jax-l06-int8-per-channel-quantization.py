import jax
import jax.numpy as jnp


def int8_quantized_matmul(x, w):
    """
    Returns: dict with w_q, w_scales, x_q, x_scales and y
    """
    w_absmax = jnp.max(jnp.abs(w), axis=0)
    w_scales = jnp.where(w_absmax == 0, 1.0, w_absmax / 127.0)
    x_absmax = jnp.max(jnp.abs(x), axis=1)
    x_scales = jnp.where(x_absmax == 0, 1.0, x_absmax / 127.0)
    w_q = jnp.clip(jnp.round(w / w_scales[None, :]), -127, 127).astype(jnp.int8)
    x_q = jnp.clip(jnp.round(x / x_scales[:, None]), -127, 127).astype(jnp.int8)
    sums = jax.lax.dot_general(
        x_q, w_q,
        dimension_numbers=(((1,), (0,)), ((), ())),
        preferred_element_type=jnp.int32,
    )
    y = sums.astype(jnp.float32) * (x_scales[:, None] * w_scales[None, :])
    return {"w_q": w_q, "w_scales": w_scales, "x_q": x_q, "x_scales": x_scales, "y": y}