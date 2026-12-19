import math
import torch

def conditional_perplexity(logits, target_ids, response_mask):
    """
    Returns: dictionary containing response-token NLL, perplexity, and token count
    """
    total = torch.zeros((), dtype=torch.float64, device=logits.device)
    selected_token_count = 0
    for batch_index in range(logits.shape[0]):
        for position in range(logits.shape[1]):
            if response_mask[batch_index, position]:
                log_probabilities = torch.log_softmax(logits[batch_index, position], dim=0)
                target = int(target_ids[batch_index, position])
                total -= log_probabilities[target].double()
                selected_token_count += 1
    if selected_token_count == 0:
        return {
            "negative_log_likelihood": 0.0,
            "perplexity": 1.0,
            "selected_token_count": 0,
        }
    negative_log_likelihood = float(total / selected_token_count)
    return {
        "negative_log_likelihood": negative_log_likelihood,
        "perplexity": math.exp(negative_log_likelihood),
        "selected_token_count": selected_token_count,
    }
