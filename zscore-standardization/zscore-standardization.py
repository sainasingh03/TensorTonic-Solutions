import math
import numpy as np

def zscore_standardize(X, axis=0, eps=1e-12):
    """
    Returns population Z-scores as a NumPy array matching the shape of X.
    """
    def standardize(values):
        total = 0.0
        for value in values:
            total += value
        mean = total / len(values)
        squared_total = 0.0
        for value in values:
            squared_total += (value - mean) ** 2
        std = math.sqrt(squared_total / len(values))
        if std <= eps:
            return [0.0 for value in values]
        return [(value - mean) / std for value in values]

    if not isinstance(X[0], list):
        return np.array(standardize(X))
    if axis == 1:
        return np.array([standardize(row) for row in X])

    result = [[0.0] * len(X[0]) for row in X]
    for j in range(len(X[0])):
        column = standardize([row[j] for row in X])
        for i in range(len(X)):
            result[i][j] = column[i]
    return np.array(result)
