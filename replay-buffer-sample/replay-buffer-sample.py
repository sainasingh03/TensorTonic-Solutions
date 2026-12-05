import numpy as np

def replay_buffer_sample(buffer: list, batch_size: int, seed: int) -> list:
    """
    Returns a deterministic sample of transitions.
    """
    # Write code here
    buffer = np.asarray(buffer)
    rng = np.random.RandomState(seed = seed)
    sample = sorted(rng.choice(len(buffer), size=batch_size, replace=False))
    return [buffer[s] for s in sample]
