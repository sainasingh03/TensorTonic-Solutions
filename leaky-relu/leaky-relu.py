import numpy as np

def leaky_relu(x, alpha=0.01):
    """
    Returns elementwise Leaky ReLU values as a NumPy array matching the input shape.
    """
    def apply(value):
        if isinstance(value, list):
            return [apply(item) for item in value]
        if value >= 0:
            return float(value)
        return float(alpha * value)

    return np.array(apply(x))
