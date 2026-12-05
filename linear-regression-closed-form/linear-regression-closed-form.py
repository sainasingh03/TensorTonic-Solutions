import numpy as np

def linear_regression_closed_form(X: list, y: list) -> list:
    """
    Returns the optimal weight vector as a list.
    """
    inside=np.transpose(X) @ X
    inv=np.linalg.inv(inside)
    final=inv @ np.transpose(X)
    weight= final @ y
    return weight