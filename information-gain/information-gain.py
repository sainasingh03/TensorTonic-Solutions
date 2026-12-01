import numpy as np

def information_gain(y, split_mask):
    y = np.asarray(y)
    split_mask = np.asarray(split_mask)

    if len(y) == 0:
        return 0.0

    left = y[split_mask]
    right = y[~split_mask]

    if len(left) == 0 or len(right) == 0:
        return 0.0

    def entropy(labels):
        _, counts = np.unique(labels, return_counts=True)
        p = counts / len(labels)
        return -np.sum(p * np.log2(p))

    parent_entropy = entropy(y)
    left_entropy = entropy(left)
    right_entropy = entropy(right)

    n = len(y)
    gain = parent_entropy - (len(left) / n) * left_entropy - (len(right) / n) * right_entropy

    return float(gain)