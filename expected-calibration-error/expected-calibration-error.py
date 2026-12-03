def expected_calibration_error(y_true, y_pred, n_bins):
    bins = [[] for _ in range(n_bins)]
    for target, probability in zip(y_true, y_pred):
        index = min(int(probability * n_bins), n_bins - 1)
        bins[index].append((target, probability))
    error = 0.0
    for entries in bins:
        if entries:
            accuracy = sum(target for target, _ in entries) / len(entries)
            confidence = sum(probability for _, probability in entries) / len(entries)
            error += len(entries) / len(y_true) * abs(accuracy - confidence)
    return error