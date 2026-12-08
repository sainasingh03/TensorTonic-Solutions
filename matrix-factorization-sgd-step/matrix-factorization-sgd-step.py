import numpy as np

def matrix_factorization_sgd_step(U: list, V: list, r: float, lr: float, reg: float) -> list:
    """
    Returns the updated user and item vectors in a two-item list.
    """
    # Write code here
    u_arr = np.asarray(U, dtype=float)
    v_arr = np.asarray(V, dtype=float)

    e = r - float(np.dot(u_arr, v_arr))

    u_new = u_arr + lr*(e*v_arr - reg*u_arr)
    v_new = v_arr + lr*(e*u_arr - reg*v_arr)

    return [u_new.tolist(), v_new.tolist()]