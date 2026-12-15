import jax
import jax.numpy as jnp

def accumulate_gradients(params, x, y, num_microbatches):
    """
    Returns: dict with the mean loss and the mean gradient pytree
    """
    def loss_fn(p, xb, yb):
        hidden = jnp.tanh(xb @ p["w1"] + p["b1"])
        out = hidden @ p["w2"] + p["b2"]
        return jnp.mean(jnp.sum(jnp.square(out - yb), axis=-1))

    size = x.shape[0] // num_microbatches
    xs = x.reshape(num_microbatches, size, x.shape[1])
    ys = y.reshape(num_microbatches, size, y.shape[1])

    def body(carry, batch):
        loss_sum, grad_sum = carry
        loss, grads = jax.value_and_grad(loss_fn)(params, *batch)
        return (loss_sum + loss, jax.tree.map(jnp.add, grad_sum, grads)), None

    init = (jnp.zeros((), jnp.float32), jax.tree.map(jnp.zeros_like, params))
    (loss_sum, grad_sum), _ = jax.lax.scan(body, init, (xs, ys))
    return {"loss": loss_sum / num_microbatches, "grads": jax.tree.map(lambda g: g / num_microbatches, grad_sum)}