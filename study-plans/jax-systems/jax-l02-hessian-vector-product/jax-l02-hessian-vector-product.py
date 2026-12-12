import jax
import jax.numpy as jnp

def hessian_vector_product(w, v, x, y, alpha):
    """
    Returns: float32 vector H(w) v of shape (D,)
    """
    def loss(weights):
        logits = x @ weights
        data_loss = jnp.mean(jax.nn.softplus(logits) - y * logits)
        return data_loss + 0.25 * alpha * jnp.sum(weights ** 4)

    _, product = jax.jvp(jax.grad(loss), (w,), (v,))
    return product
