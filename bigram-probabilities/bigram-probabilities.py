import numpy as np

def bigram_probabilities(tokens):
    vocab = sorted(set(tokens))
    token_index = {token: index for index, token in enumerate(vocab)}
    counts = np.zeros((len(vocab), len(vocab)), dtype=int)
    for first, second in zip(tokens[:-1], tokens[1:]):
        counts[token_index[first], token_index[second]] += 1
    probabilities = (counts + 1) / (counts.sum(axis=1, keepdims=True) + len(vocab))
    return {"vocab": vocab, "counts": counts, "probabilities": probabilities}