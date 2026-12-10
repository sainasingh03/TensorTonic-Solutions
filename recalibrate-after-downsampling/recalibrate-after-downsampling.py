import numpy as np

def recalibrate_after_downsampling(p: list, negative_keep_rate: float) -> np.ndarray:
    scores = np.asarray(p, dtype=float)
    return scores / (scores + (1.0 - scores) / negative_keep_rate)