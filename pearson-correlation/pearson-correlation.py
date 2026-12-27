import math
import numpy as np

def pearson_correlation(X):
    n_samples = len(X)
    n_features = len(X[0])
    means = []
    for j in range(n_features):
        total = 0.0
        for row in X:
            total += row[j]
        means.append(X[0][j] if all(r[j] == X[0][j] for r in X) else total / n_samples)
    covariance = []
    for i in range(n_features):
        covariance_row = []
        for j in range(n_features):
            total = 0.0
            for row in X:
                total += (row[i] - means[i]) * (row[j] - means[j])
            covariance_row.append(total / (n_samples - 1))
        covariance.append(covariance_row)
    correlation = []
    for i in range(n_features):
        correlation_row = []
        for j in range(n_features):
            denominator = math.sqrt(covariance[i][i]) * math.sqrt(covariance[j][j])
            if denominator == 0:
                correlation_row.append(float("nan"))
            else:
                correlation_row.append(covariance[i][j] / denominator)
        correlation.append(correlation_row)
    return np.array(correlation)
