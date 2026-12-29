import numpy as np

def geometric_pmf_mean(k, p):
    pmf = []
    for trials in k:
        pmf.append((1.0 - p) ** (trials - 1) * p)
    return {"pmf": np.array(pmf), "mean": float(1.0 / p)}
