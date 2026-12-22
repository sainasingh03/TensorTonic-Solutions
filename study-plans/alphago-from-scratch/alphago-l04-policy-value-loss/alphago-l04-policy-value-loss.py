import torch

def alpha_go_policy_value_loss(policy_logits, predicted_values, target_policies, target_values, parameters, l2_coefficient):
    """
    Returns: Total, policy, value, and L2 regularization scalar tensors.
    """
    batch = policy_logits.shape[0]
    policy_loss = policy_logits.new_zeros(())
    value_loss = policy_logits.new_zeros(())
    for row in range(batch):
        log_probabilities = torch.log_softmax(policy_logits[row], dim=0)
        policy_loss = policy_loss - torch.dot(target_policies[row], log_probabilities)
        value_loss = value_loss + (predicted_values[row] - target_values[row]) ** 2
    policy_loss = policy_loss / batch
    value_loss = value_loss / batch

    regularization_loss = policy_logits.new_zeros(())
    for parameter in parameters:
        regularization_loss = regularization_loss + parameter.square().sum()
    regularization_loss = regularization_loss * l2_coefficient

    total_loss = policy_loss + value_loss + regularization_loss
    return total_loss, policy_loss, value_loss, regularization_loss
