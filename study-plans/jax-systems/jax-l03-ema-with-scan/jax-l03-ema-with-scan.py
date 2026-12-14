import jax
import jax.numpy as jnp

def ema_scan(values: jax.Array, decay: jax.Array) -> dict:
    """
    Returns a dict with final_state of shape (D,) and corrected of shape (T, D), both float32.
    """

    def avg_fn(carry, x):
        cur_avg, cur_decay = carry
        
        new_avg = decay * cur_avg + (1-decay) * x
        corrected_avg = new_avg / (1 - cur_decay) 
        return (new_avg, cur_decay * decay), corrected_avg

    D = values.shape[-1]
    N = values.shape[0]
    final_output, corrected = jax.lax.scan(avg_fn, (jnp.zeros(D), decay), values)
    
    return {
        "final_state": final_output[0],
        "corrected": corrected
    }