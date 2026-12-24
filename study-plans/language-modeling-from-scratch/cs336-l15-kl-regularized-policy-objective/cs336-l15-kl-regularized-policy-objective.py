import torch

def kl_regularized_policy_objective(policy_log_probs, reference_log_probs,
                                    rewards, response_mask, beta):
    """
    Returns: dictionary containing objective, penalized rewards, and divergence
    """
    batch, tokens = policy_log_probs.shape
    device = rewards.device
    sampled_divergences = torch.zeros(batch, dtype=torch.float64, device=device)
    penalized_rewards = torch.zeros(batch, dtype=torch.float64, device=device)
    total = torch.zeros((), dtype=torch.float64, device=device)
    for row in range(batch):
        for position in range(tokens):
            if response_mask[row, position]:
                difference = policy_log_probs[row, position].double() - reference_log_probs[row, position].double()
                sampled_divergences[row] += difference
        penalized_rewards[row] = rewards[row].double() - beta * sampled_divergences[row]
        total += penalized_rewards[row]
    objective = total / batch if batch > 0 else total
    return {
        "objective": objective.float(),
        "penalized_rewards": penalized_rewards.float(),
        "sampled_divergences": sampled_divergences.float(),
    }
