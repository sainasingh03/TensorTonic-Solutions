import torch

def squared_error_loss_gradients(predictions, targets):
    """
    Returns: the summed squared-error loss and prediction gradients
    """
    flat_predictions = predictions.reshape(-1)
    flat_targets = targets.reshape(-1)
    squared_errors = torch.zeros_like(flat_predictions)
    flat_gradients = torch.zeros_like(flat_predictions)
    for index in range(flat_predictions.shape[0]):
        error = flat_predictions[index] - flat_targets[index]
        squared_errors[index] = error * error
        flat_gradients[index] = 2 * error
    loss = squared_errors.sum()
    gradients = flat_gradients.reshape(predictions.shape)
    return (loss, gradients)
