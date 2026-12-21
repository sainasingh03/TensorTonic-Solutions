import torch

def assistant_only_sft_mask(input_ids, role_ids, attention_mask,
                            assistant_role=1):
    """
    Returns: dictionary containing shifted labels and assistant loss mask
    """
    labels = torch.full_like(input_ids, -100)
    loss_mask = torch.zeros_like(attention_mask, dtype=torch.bool)
    tokens = input_ids.tolist()
    roles = role_ids.tolist()
    attended = attention_mask.tolist()
    for row in range(len(tokens)):
        for position in range(len(tokens[row]) - 1):
            target = position + 1
            if (
                attended[row][position]
                and attended[row][target]
                and roles[row][target] == assistant_role
            ):
                labels[row, position] = tokens[row][target]
                loss_mask[row, position] = True
    return {"labels": labels, "loss_mask": loss_mask}
