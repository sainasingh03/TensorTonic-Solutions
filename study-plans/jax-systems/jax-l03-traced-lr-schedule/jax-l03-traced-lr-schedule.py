import jax
import jax.numpy as jnp

@jax.jit(static_argnames=['peak_lr', 'min_lr', 'warmup_steps', 'total_steps'])
def lr_schedule(step: jax.Array, peak_lr: float, min_lr: float, warmup_steps: int, total_steps: int) -> jax.Array:
    """
    Returns the float32 learning rate for every entry of step, with the same shape as step.
    """
    def peak_branch(s):
        return peak_lr * s / warmup_steps
    def min_branch(s):
        p = jnp.minimum((s - warmup_steps) / (total_steps - warmup_steps) , 1)
        return min_lr + (((peak_lr - min_lr) / 2) * (1 + jnp.cos(jnp.pi * p)) )
    
    return jnp.where(step >= warmup_steps, min_branch(step), peak_branch(step))
