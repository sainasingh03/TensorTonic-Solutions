import math
import torch

def clipped_grpo_surrogate(new_log_probs, old_log_probs, advantages,
                           token_mask, clip_epsilon=0.2):
    """
    Returns: dictionary containing GRPO loss and clipping diagnostics
    """
    delta = new_log_probs.double() - old_log_probs.double()
    log_rows = delta.clamp(-60.0, 60.0).tolist()
    lower, upper = 1.0 - clip_epsilon, 1.0 + clip_epsilon
    # Represent the inclusive endpoints at the precision of the supplied logs.
    bounds = new_log_probs.new_tensor([math.log1p(-clip_epsilon), math.log1p(clip_epsilon)])
    log_lower, log_upper = bounds.tolist()
    mask_rows = token_mask.tolist()
    per_sequence = []
    total = 0.0
    active_count = 0
    clipped_count = 0
    for row, selected, advantage in zip(
        log_rows, mask_rows, advantages.tolist()
    ):
        row_total = 0.0
        row_count = 0
        for log_ratio, keep in zip(row, selected):
            if not keep:
                continue
            ratio = math.exp(log_ratio)
            clipped_ratio = min(max(ratio, lower), upper)
            row_total += min(ratio * advantage, clipped_ratio * advantage)
            row_count += 1
            if log_ratio < log_lower or log_ratio > log_upper:
                clipped_count += 1
        per_sequence.append(row_total / row_count if row_count else 0.0)
        total += row_total
        active_count += row_count
    loss = -total / active_count if active_count else 0.0
    fraction = clipped_count / active_count if active_count else 0.0
    return {
        "loss": new_log_probs.new_tensor(loss),
        "per_sequence_surrogate": new_log_probs.new_tensor(per_sequence),
        "clipped_fraction": new_log_probs.new_tensor(fraction),
    }
