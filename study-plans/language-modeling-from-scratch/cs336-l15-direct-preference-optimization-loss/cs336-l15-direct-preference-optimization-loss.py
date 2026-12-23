import math
import torch

def direct_preference_optimization_loss(policy_chosen, policy_rejected,
                                        reference_chosen, reference_rejected,
                                        beta, label_smoothing=0.0):
    """
    Returns: dictionary containing DPO losses, rewards, and accuracy
    """
    def softplus(value):
        return max(value, 0.0) + math.log1p(math.exp(-abs(value)))

    batch = policy_chosen.shape[0]
    per_example_loss = torch.zeros_like(policy_chosen)
    chosen_rewards = torch.zeros_like(policy_chosen)
    rejected_rewards = torch.zeros_like(policy_chosen)
    total_loss = 0.0
    correct = 0
    for index in range(batch):
        chosen_gap = float(policy_chosen[index]) - float(reference_chosen[index])
        rejected_gap = float(policy_rejected[index]) - float(reference_rejected[index])
        logit = beta * (chosen_gap - rejected_gap)
        pair_loss = (
            (1.0 - label_smoothing) * softplus(-logit)
            + label_smoothing * softplus(logit)
        )
        per_example_loss[index] = pair_loss
        chosen_rewards[index] = beta * chosen_gap
        rejected_rewards[index] = beta * rejected_gap
        total_loss += pair_loss
        if chosen_gap > rejected_gap:
            correct += 1
    return {
        "loss": policy_chosen.new_tensor(total_loss / batch),
        "per_example_loss": per_example_loss,
        "chosen_rewards": chosen_rewards,
        "rejected_rewards": rejected_rewards,
        "preference_accuracy": policy_chosen.new_tensor(correct / batch),
    }
