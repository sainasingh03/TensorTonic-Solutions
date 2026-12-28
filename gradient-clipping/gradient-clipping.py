import math
import numpy as np

def clip_gradients(g, max_norm):
    def sum_of_squares(values):
        if not hasattr(values, "__len__"):
            return values * values
        total = 0.0
        for item in values:
            total += sum_of_squares(item)
        return total

    def scale(values, factor):
        if not hasattr(values, "__len__"):
            return values * factor
        return [scale(item, factor) for item in values]

    norm = math.sqrt(sum_of_squares(g))
    if norm <= max_norm:
        return np.array(g, dtype=float)
    return np.array(scale(g, max_norm / norm), dtype=float)
