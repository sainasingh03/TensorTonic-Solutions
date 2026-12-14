import jax
import jax.numpy as jnp

def ensemble_predict(params, x):
    """
    Returns: dict with outputs of shape (M, N, O) and mean of shape (N, O)
    """
    def mlp(member, inputs):
        hidden = jax.nn.relu(inputs @ member["w1"] + member["b1"])
        return hidden @ member["w2"] + member["b2"]

    outputs = jax.vmap(mlp, in_axes=(0, None))(params, x)
    return {"outputs": outputs, "mean": jnp.mean(outputs, axis=0)}