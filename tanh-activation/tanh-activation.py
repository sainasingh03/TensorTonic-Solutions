import math
import numpy as np

def tanh(x):
    def apply(value):
        if isinstance(value, list):
            return [apply(item) for item in value]
        if value >= 0:
            decay = math.exp(-2 * value)
            return (1 - decay) / (1 + decay)
        decay = math.exp(2 * value)
        return (decay - 1) / (decay + 1)

    return np.array(apply(x))
