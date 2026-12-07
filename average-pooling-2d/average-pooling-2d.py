def average_pooling_2d(X: list, pool_size: int) -> list:
    """
    Returns non-overlapping average-pooled windows.
    """
    # Write code here
    H_out = (len(X) // pool_size)
    W_out = (len(X[0]) // pool_size)
    out = [[0 for j in range(W_out)] for i in range(H_out)]
    for i in range(H_out):
        for j in range(W_out):
            total = 0 
            
            for a in range(pool_size):
                for b in range(pool_size):
                    total += X[i * pool_size + a][j * pool_size + b]
            out[i][j] = total / (pool_size ** 2)

    return out