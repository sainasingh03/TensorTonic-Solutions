import torch

def multiple_choice_likelihood(logits, token_ids, continuation_mask):
    """
    Returns: dictionary containing continuation scores and selected choices
    """
    batch, choices, tokens, _ = logits.shape
    choice_scores = logits.new_zeros(batch, choices)
    for batch_index in range(batch):
        for choice in range(choices):
            scores = logits.new_zeros(tokens, dtype=torch.float64)
            for position in range(tokens):
                if continuation_mask[batch_index, choice, position]:
                    row = logits[batch_index, choice, position].double()
                    shifted = row - row.max()
                    target = token_ids[batch_index, choice, position]
                    normalizer = torch.logsumexp(shifted.sort().values, dim=0)
                    scores[position] = shifted[target] - normalizer
            choice_scores[batch_index, choice] = scores.sort().values.sum()
    predicted_indices = choice_scores.argmax(dim=-1)
    return {
        "choice_scores": choice_scores,
        "predicted_indices": predicted_indices,
    }
