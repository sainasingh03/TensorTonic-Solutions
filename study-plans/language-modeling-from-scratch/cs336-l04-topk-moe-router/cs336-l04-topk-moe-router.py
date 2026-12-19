import torch

def topk_moe_router(x, w_router, expert_outputs, shared_output, k):
    """
    Returns: dictionary containing routed output, selections, weights, and load statistics
    """
    scores = x.float() @ w_router.float()
    tokens, experts = scores.shape
    outputs_float = expert_outputs.float()
    output = shared_output.float().clone()
    selected_experts = torch.zeros(tokens, k, dtype=torch.int64, device=x.device)
    selected_weights = torch.zeros(tokens, k, dtype=torch.float32, device=x.device)
    selection_counts = torch.zeros(experts, dtype=torch.float32, device=x.device)
    probability_total = torch.zeros(experts, dtype=torch.float32, device=x.device)

    for token in range(tokens):
        token_scores = scores[token].tolist()
        ranked = sorted(range(experts), key=lambda expert: (-token_scores[expert], expert))
        chosen = ranked[:k]
        weights = torch.softmax(scores[token, chosen], dim=0)
        for slot, expert in enumerate(chosen):
            selected_experts[token, slot] = expert
            selected_weights[token, slot] = weights[slot]
            output[token] += weights[slot] * outputs_float[token, expert]
            selection_counts[expert] += 1
        probability_total += torch.softmax(scores[token], dim=0)

    return {
        "output": output.to(x.dtype),
        "selected_experts": selected_experts,
        "selected_weights": selected_weights.to(x.dtype),
        "token_fraction": (selection_counts / tokens).to(x.dtype),
        "probability_mass": (probability_total / tokens).to(x.dtype),
    }
