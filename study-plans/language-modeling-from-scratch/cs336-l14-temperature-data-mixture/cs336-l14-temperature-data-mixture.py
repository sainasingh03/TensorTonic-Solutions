import numpy as np

def temperature_data_mixture(token_counts, alpha, training_budget):
    """
    Returns: dictionary containing probabilities, tokens, and epochs
    """
    counts = np.asarray(token_counts, dtype=np.float64)
    positive = counts > 0
    probabilities = np.zeros(counts.shape, dtype=np.float64)
    if np.any(positive):
        largest = max(token_counts)
        # Subtract nearby integer counts before converting the difference to float.
        log_ratios = np.array([
            np.log1p((count - largest) / largest)
            if 2 * count >= largest else np.log(count / largest)
            for count in token_counts if count > 0
        ], dtype=np.float64)
        with np.errstate(over="ignore"):
            log_weights = float(alpha) * log_ratios
        weights = np.exp(log_weights)
        probabilities[positive] = weights / weights.sum()
    expected_tokens = probabilities * float(training_budget)
    expected_epochs = np.zeros(counts.shape, dtype=np.float64)
    expected_epochs[positive] = expected_tokens[positive] / counts[positive]
    return {
        "probabilities": probabilities,
        "expected_tokens": expected_tokens,
        "expected_epochs": expected_epochs,
    }