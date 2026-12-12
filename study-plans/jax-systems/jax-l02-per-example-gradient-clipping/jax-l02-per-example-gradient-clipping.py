import jax
import jax.numpy as jnp

def per_example_clipped_gradient(params, x, y, max_norm):
    """
    Returns: dict with the averaged clipped grads and the per-example norms
    """
    def example_loss(p, features, target):
        prediction = jnp.dot(features, p["w"]) + p["b"]
        return 0.5 * (prediction - target) ** 2

    per_example = jax.vmap(jax.grad(example_loss), in_axes=(None, 0, 0))(params, x, y)
    norms = jnp.sqrt(jnp.sum(per_example["w"] ** 2, axis=1) + per_example["b"] ** 2)
    scale = 1.0 / jnp.maximum(1.0, norms / max_norm)
    clipped_w = per_example["w"] * scale[:, None]
    clipped_b = per_example["b"] * scale
    grads = {"w": jnp.mean(clipped_w, axis=0), "b": jnp.mean(clipped_b)}
    return {"grads": grads, "norms": norms}
