import math

def rolling_std(values, window_size):
    """
    Returns the population standard deviation of every complete window.
    """
    result = []
    for i in range(len(values) - window_size + 1):
        window = values[i:i + window_size]
        mean = sum(window) / window_size
        var = sum((x - mean) ** 2 for x in window) / window_size
        result.append(math.sqrt(var))
    return result