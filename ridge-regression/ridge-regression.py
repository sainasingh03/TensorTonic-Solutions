import numpy as np

def ridge_regression(X: list, y: list, lam: float) -> list:
    """
    Returns the ridge-regression weight vector.
    """
    # Write code here

    X , y = np.asarray(X , dtype = np.float64) , np.asarray(y , dtype = np.float64)
    o ,  f = X.shape


    inv = np.linalg.inv(X.T@X + lam*np.eye(f))

    return inv@X.T@y