import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding

def shard_layout(x, mesh_shape, axis_names, spec):
    """
    Returns: dict with the placed array and int32 (8, ndim) shard_shape and shard_start tables
    """
    mesh = jax.make_mesh(mesh_shape, axis_names)
    placed = jax.device_put(x, NamedSharding(mesh, spec))
    shapes = [None] * 8
    starts = [None] * 8
    for shard in placed.addressable_shards:
        shapes[shard.device.id] = shard.data.shape
        starts[shard.device.id] = [part.indices(size)[0] for part, size in zip(shard.index, x.shape)]
    return {
        "array": placed,
        "shard_shape": jnp.array(shapes, dtype=jnp.int32),
        "shard_start": jnp.array(starts, dtype=jnp.int32),
    }
