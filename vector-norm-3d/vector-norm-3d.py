import numpy as np

def vector_norm_3d(v: list) -> float | np.ndarray:
    """
    Returns a float or a NumPy array.
    """
    # Write code here
    v = np.transpose(v) #, (3, len(v)))
    res = np.linalg.norm(v, ord=2, axis=0)

    return res