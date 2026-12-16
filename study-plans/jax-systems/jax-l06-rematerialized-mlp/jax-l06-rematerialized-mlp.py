import jax
import jax.numpy as jnp

def remat_mlp_block(params, x, y):
    """
    Returns: dict with the float32 loss and a grads dict shaped like params
    """
    def block(p, inputs):
        hidden = jnp.tanh(inputs @ p["w1"] + p["b1"])
        return inputs + hidden @ p["w2"] + p["b2"]

    def loss_fn(p):
        out = jax.checkpoint(block, policy=jax.checkpoint_policies.dots_saveable)(p, x)
        return jnp.mean((out - y) ** 2)

    loss, grads = jax.value_and_grad(loss_fn)(params)
    return {"loss": loss, "grads": grads}