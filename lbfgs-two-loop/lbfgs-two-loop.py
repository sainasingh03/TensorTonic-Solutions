def lbfgs_direction(grad: list, s_list: list, y_list: list) -> list:
    """
    Returns the L-BFGS descent direction from the stored history.
    """
    # Vector operations in Pythonic way.
    def dot(X:list, Y:list):
        return sum(x * y for x, y in zip(X, Y))

    def scalar(X:list, alpha:float):
        return [x * alpha for x in X]

    def subtract(X:list, Y:list):
        return [x - y for x, y in zip(X, Y)]

    def add(X:list, Y:list):
        return [x + y for x, y in zip(X, Y)]

    # Curvature scale
    rho = [1 / dot(X, Y) for X, Y in zip(y_list, s_list)]

    
    q = grad.copy()
    alpha = [0] * len(s_list)
    beta = [0] * len(s_list)

    # First loop (backward from newest to oldest)
    for i in range(len(s_list) - 1, -1, -1):
        alpha[i] = rho[i] * dot(s_list[i], q)
        # Equivalent to q = q - alpha_i * y_i
        q = subtract(q, scalar(y_list[i], alpha[i])) 

    # Hessian scaling
    gamma = dot(s_list[-1], y_list[-1]) / dot(y_list[-1], y_list[-1])
    r = scalar(q, gamma)

    # Second loop (Forward from oldest to newest)
    for i in range(len(s_list)):
        beta[i] = rho[i] * dot(y_list[i], r)
        # Equivalent to r = r + s_i * (alpha_i - beta_i)
        r = add(r, scalar(s_list[i], (alpha[i] - beta[i])))

    # return negated r vector so scalar operation by -1
    return scalar(r, -1)