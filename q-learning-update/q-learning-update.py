import numpy as np

def q_learning_update(Q, s, a, r, s_next, alpha, gamma):
    table = np.asarray(Q, dtype=float).copy()
    target = r + gamma * np.max(table[s_next])
    table[s, a] += alpha * (target - table[s, a])
    return table