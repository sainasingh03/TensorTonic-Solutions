import numpy as np

def streaming_minmax(D, batches, eps=1e-8):
    running_min = [float("inf")] * D
    running_max = [float("-inf")] * D
    normalized_batches = []
    for batch in batches:
        for row in batch:
            for j in range(D):
                value = float(row[j])
                if value < running_min[j]:
                    running_min[j] = value
                if value > running_max[j]:
                    running_max[j] = value
        scales = [max(running_max[j] - running_min[j], eps) for j in range(D)]
        normalized = []
        for row in batch:
            normalized.append([(row[j] - running_min[j]) / scales[j] for j in range(D)])
        normalized_batches.append(np.array(normalized))
    return {"normalized_batches": normalized_batches, "min": np.array(running_min), "max": np.array(running_max)}
