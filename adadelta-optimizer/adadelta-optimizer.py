import math
import numpy as np

def adadelta_step(w, grad, E_grad_sq, E_update_sq, rho=0.9, eps=1e-6):
    if isinstance(w[0], list):
        rows = []
        for i in range(len(w)):
            rows.append(adadelta_step(w[i], grad[i], E_grad_sq[i], E_update_sq[i], rho, eps))
        return {
            "new_w": np.array([row["new_w"] for row in rows]),
            "new_E_grad_sq": np.array([row["new_E_grad_sq"] for row in rows]),
            "new_E_update_sq": np.array([row["new_E_update_sq"] for row in rows]),
        }
    new_w = []
    new_E_grad_sq = []
    new_E_update_sq = []
    for w_i, g_i, grad_sq, update_sq in zip(w, grad, E_grad_sq, E_update_sq):
        grad_sq = rho * grad_sq + (1.0 - rho) * g_i * g_i
        update = -math.sqrt(update_sq + eps) / math.sqrt(grad_sq + eps) * g_i
        update_sq = rho * update_sq + (1.0 - rho) * update * update
        new_w.append(w_i + update)
        new_E_grad_sq.append(grad_sq)
        new_E_update_sq.append(update_sq)
    return {
        "new_w": np.array(new_w, dtype=float),
        "new_E_grad_sq": np.array(new_E_grad_sq, dtype=float),
        "new_E_update_sq": np.array(new_E_update_sq, dtype=float),
    }
