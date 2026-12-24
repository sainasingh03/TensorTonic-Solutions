import jax
import jax.numpy as jnp
from jax import lax
from jax.sharding import AxisType, PartitionSpec as P

def data_parallel_step(w, b, x, y, lr):
    """
    Returns: dict with the updated w and b and the float32 loss before the update
    """
    mesh = jax.make_mesh((8,), ("data",), axis_types=(AxisType.Auto,))

    def shard_loss(w, b, x, y):
        residual = x @ w + b - y
        return jnp.sum(residual ** 2) / x.shape[0]

    def per_device(w, b, x, y):
        w, b = lax.pcast((w, b), "data", to="varying")
        loss, (grad_w, grad_b) = jax.value_and_grad(shard_loss, argnums=(0, 1))(w, b, x, y)
        return lax.pmean(loss, "data"), lax.pmean(grad_w, "data"), lax.pmean(grad_b, "data")

    step = jax.shard_map(
        per_device,
        mesh=mesh,
        in_specs=(P(), P(), P("data"), P("data")),
        out_specs=(P(), P(), P()),
    )
    loss, grad_w, grad_b = step(w, b, x, y)
    return {"w": w - lr * grad_w, "b": b - lr * grad_b, "loss": loss}
