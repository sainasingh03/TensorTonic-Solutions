import jax
import jax.numpy as jnp

def spectral_norm(w: jax.Array, v0: jax.Array, num_iters: jax.Array) -> dict:
    """
    Returns a dict with sigma of shape (), u of shape (M,) and v of shape (N,), all float32.
    """

    def normalize(vec):
        return vec/jnp.linalg.norm(vec)
        
    def step(i, v):
        u = normalize(w  @ v)
        return normalize(w.T @ u)

    
    v = jax.lax.fori_loop(0, num_iters, step, normalize(v0))
    
    u = w@v
    sigma = jnp.linalg.norm(u)
    u = u / sigma
    
    return {
        "sigma": sigma,
        "u": u,
        "v": v
    }
    
