import jax
import jax.numpy as jnp
from jax import lax
from jax.sharding import AxisType, PartitionSpec as P

def tensor_parallel_mlp(x, w1, b1, w2, b2):
    """
    Returns: dict with out (B, O) replicated and hidden (B, H) split by columns
    """
    mesh = jax.make_mesh((8,), ("model",), axis_types=(AxisType.Auto,))

    def per_device(x, w1_cols, b1_cols, w2_rows, b2):
        hidden = jax.nn.relu(x @ w1_cols + b1_cols)
        partial = hidden @ w2_rows
        return lax.psum(partial, "model") + b2, hidden

    layer = jax.shard_map(
        per_device,
        mesh=mesh,
        in_specs=(P(), P(None, "model"), P("model"), P("model", None), P()),
        out_specs=(P(), P(None, "model")),
    )
    out, hidden = layer(x, w1, b1, w2, b2)
    return {"out": out, "hidden": hidden}