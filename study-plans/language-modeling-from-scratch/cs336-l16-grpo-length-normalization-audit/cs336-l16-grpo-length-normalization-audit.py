import torch

def grpo_length_normalization_audit(token_log_probs, advantages,
                                    token_mask):
    """
    Returns: dictionary containing sequence and token normalization results
    """
    summed_values = []
    averaged_values = []
    for row, selected, advantage in zip(
        token_log_probs.tolist(), token_mask.tolist(), advantages.tolist()
    ):
        total = 0.0
        count = 0
        for log_prob, keep in zip(row, selected):
            if keep:
                total += log_prob
                count += 1
        summed = advantage * total
        summed_values.append(summed)
        averaged_values.append(summed / count if count else 0.0)
    sequence_summed = token_log_probs.new_tensor(summed_values)
    token_averaged = token_log_probs.new_tensor(averaged_values)
    numerator = 0.0
    denominator = 0.0
    for summed, averaged in zip(
        sequence_summed.tolist(), token_averaged.tolist()
    ):
        numerator += abs(summed)
        denominator += abs(averaged)
    ratio = numerator / denominator if denominator > 0 else 0.0
    return {
        "sequence_summed": sequence_summed,
        "token_averaged": token_averaged,
        "magnitude_ratio": token_log_probs.new_tensor(ratio),
    }
