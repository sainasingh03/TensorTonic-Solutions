import numpy as np

def naive_bayes_bernoulli(X_train: list, y_train: list, X_test: list) -> np.ndarray:
    """
    Returns a NumPy array of log posteriors.
    """
    # Write code here
    X_train = np.asarray(X_train)
    X_test = np.asarray(X_test)
    y_train = np.asarray(y_train)
    N,D = X_train.shape
    classes, counts = np.unique(y_train, return_counts = True)
    P = counts / N
    theta = np.zeros((len(classes), D))
    for i, c in enumerate(classes):
        Njc = np.sum(X_train[y_train == c], axis = 0)
        theta[i] = (Njc + 1)/(counts[i] + 2)

    log_p = np.log(P) + X_test @ np.log(theta).T + (1 - X_test) @ np.log(1 - theta).T

    return log_p
                