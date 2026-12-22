import torch

def critical_batch_size(batch_sizes, steps_to_target, reached_mask):
    """
    Returns: dictionary containing examples and the critical batch estimate
    """
    examples = []
    min_steps = None
    min_examples = None
    for index in range(batch_sizes.numel()):
        if not bool(reached_mask[index]):
            examples.append(None)
            continue
        steps = float(steps_to_target[index].double())
        consumed = float(batch_sizes[index].double() * steps_to_target[index].double())
        examples.append(consumed)
        if min_steps is None or steps < min_steps:
            min_steps = steps
        if min_examples is None or consumed < min_examples:
            min_examples = consumed
    return {
        "examples": examples,
        "min_steps": min_steps,
        "min_examples": min_examples,
        "critical_batch_size": float(min_examples / min_steps),
    }
