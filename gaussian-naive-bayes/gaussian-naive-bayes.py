import math

def gaussian_naive_bayes(X_train: list, y_train: list, X_test: list) -> list:
    """
    Returns a predicted class label for every test sample.
    """
    # Epsilon factor to avoid var == 0 (causing zero division or log (0) error)
    
    eps = 1e-9

    # No.of features and total training instances
    d = len(X_train[0])
    total = len(X_train)
    
    P = {}

    # Grouping the training instances based on the output classes in map P.
    for i, c in enumerate(y_train):
        P.setdefault(c, []).append(X_train[i])

    H = sorted(P.keys())

    # Map to store the mean and variance vectors for each output class
    STATS = {}

    for c in H:
        data = P[c]
        
        n = len(data)
        mean = [0] * d
        var = [0] * d
        for j in range(d):
            for i in range(n):
                mean[j] += data[i][j]
            mean[j] /= n

            for i in range(n):
                var[j] += (data[i][j] - mean[j]) ** 2
            var[j] /= n

        STATS[c] =(mean, var)

    # To find the log likelihood of a test sample X given the Gaussian Distribution of the specific class (mean and vars of class c) 
    def find(x, mean, var):
        S = 0
        for j in range(d):
            A = -0.5 * math.log(2 * math.pi * (var[j] + eps))
            B = -((x[j] - mean[j]) ** 2 / (2 * var[j] + eps))
            S += (A + B)

        return S

    # Store the outputs of test data.
    ans = []

    
    for X in X_test:
        M, cl = -float("inf"), -1
        for c in H:
            mean, var = STATS[c]

            # Log prior probability of the given class c
            p = math.log(len(P[c]) / total)

            s = find(X, mean, var)

            # Log posterior for each class
            res = p + s

            # Assigning the output class based on maximum log posterior
            if res > M:
                M = res
                cl = c

        ans.append(cl)

    return ans
    
        
        
    