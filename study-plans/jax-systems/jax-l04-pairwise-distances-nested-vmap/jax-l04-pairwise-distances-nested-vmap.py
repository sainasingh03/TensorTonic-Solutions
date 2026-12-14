import jax
import jax.numpy as jnp

def pairwise_metrics(a, b):
    """
    Returns: dict with sq_dist and cosine, both float32 of shape (N, M)
    """
    a = a.astype(jnp.float32)
    b = b.astype(jnp.float32)

    def one_pair(u, w):
        difference = u - w
        norms = jnp.linalg.norm(u) * jnp.linalg.norm(w)
        return jnp.sum(difference * difference), jnp.dot(u, w) / jnp.maximum(norms, 1e-8)

    over_b = jax.vmap(one_pair, in_axes=(None, 0))
    grid = jax.vmap(over_b, in_axes=(0, None))
    sq_dist, cosine = grid(a, b)
    return {"sq_dist": sq_dist, "cosine": cosine}