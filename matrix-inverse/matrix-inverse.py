import numpy as np

def matrix_inverse(A: list) -> np.ndarray | None:
    """
    Returns the inverse as a NumPy array, or None.
    """
    # Write code here
    x = np.asarray(A, dtype=float)
    n = x.shape[0]
    # Create augmented matrix [A | I]
    I = np.eye(n)
    aug = np.concatenate((x,I),axis=1)
    # Gauss-Jordan elimination
    for i in range(n):
        # Partial pivoting
        pivot = i + np.argmax(np.abs(aug[i:, i]))
        if np.isclose(aug[pivot,i],0):
            return None
        aug[[i,pivot]] = aug[[pivot,i]]
        # Make pivot element 1
        aug[i] = aug[i] / aug[i,i]
        # Make other element pivot column zero
        for j in range(n):
            if j != i:
                factor = aug[j,i]
                aug[j] = aug[j] - factor * aug[i]
    return aug[:,n:]            