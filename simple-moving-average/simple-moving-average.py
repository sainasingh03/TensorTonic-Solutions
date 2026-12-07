def simple_moving_average(values: list, window_size: int) -> list:
    """
    Returns the mean of every complete sliding window.
    """
    # Write code here
    sma = []
    for i in range(len(values) - window_size + 1):
        sum = 0
        for j in range(window_size):
            sum += values[i+j]
        sma.append((1/window_size) * sum)
    return sma