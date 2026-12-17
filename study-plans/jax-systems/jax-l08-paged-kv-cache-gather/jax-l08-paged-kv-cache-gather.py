import jax
import jax.numpy as jnp

def paged_kv_gather(k_pages, v_pages, block_tables, seq_lens):
    """
    Returns: dict with keys and values (B, max_blocks * page_size, num_heads, head_dim) and mask (B, max_blocks * page_size)
    """
    page_size = k_pages.shape[1]
    max_len = block_tables.shape[1] * page_size
    positions = jnp.arange(max_len)
    pages = block_tables[:, positions // page_size]
    slots = positions % page_size
    mask = positions[None, :] < seq_lens[:, None]
    keep = mask[:, :, None, None]
    keys = jnp.where(keep, k_pages[pages, slots], jnp.zeros((), k_pages.dtype))
    values = jnp.where(keep, v_pages[pages, slots], jnp.zeros((), v_pages.dtype))
    return {"keys": keys, "values": values, "mask": mask}
