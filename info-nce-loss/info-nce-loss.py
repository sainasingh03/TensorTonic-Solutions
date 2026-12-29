import math

def info_nce_loss(Z1, Z2, temperature=0.1):
    batch_size = len(Z1)
    total = 0.0
    for i in range(batch_size):
        logits = []
        for j in range(batch_size):
            similarity = 0.0
            for a, b in zip(Z1[i], Z2[j]):
                similarity += a * b
            logits.append(similarity / temperature)
        largest = max(logits)
        denominator = 0.0
        for logit in logits:
            denominator += math.exp(logit - largest)
        total += math.log(denominator) - (logits[i] - largest)
    return total / batch_size
