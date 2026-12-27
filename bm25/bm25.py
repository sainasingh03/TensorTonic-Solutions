import math
from collections import Counter
import numpy as np

def bm25_score(query_tokens, docs, k1=1.2, b=0.75):
    if len(docs) == 0:
        return np.zeros(0, dtype=float)
    lengths = np.array([len(document) for document in docs], dtype=float)
    average_length = float(np.mean(lengths))
    frequencies = [Counter(document) for document in docs]
    document_frequency = Counter()
    for document in docs:
        document_frequency.update(set(document))
    scores = np.zeros(len(docs), dtype=float)
    for term in dict.fromkeys(query_tokens):
        frequency = document_frequency[term]
        if frequency == 0:
            continue
        idf = math.log((len(docs) - frequency + 0.5) / (frequency + 0.5) + 1.0)
        term_frequency = np.array([counts[term] for counts in frequencies], dtype=float)
        length_factor = 1.0 - b + b * lengths / average_length
        denominator = term_frequency + k1 * length_factor
        matched = term_frequency > 0
        scores[matched] += idf * term_frequency[matched] * (k1 + 1.0) / denominator[matched]
    return scores
