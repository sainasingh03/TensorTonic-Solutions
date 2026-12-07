import math
from collections import Counter, defaultdict

def bleu_score(candidate: list, reference: list, max_n: int) -> float:
    """
    Returns the unsmoothed BLEU score.
    """
    # If candidate list is empty, nothing to compare with so return 0.0
    if not candidate:return 0.0

    # Counts of candidate and reference lists.    
    c = len(candidate)
    r = len(reference)

    # Compute brevity penalty
    BP = 1 if c >= r else math.exp(1 - r/c)

    # Count frequencies of all n-grams of length n (using fixed sliding window)
    def find(tokens, n):
        return Counter(tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1))

    # Maps to store the n grams for each n in candidate = CH and reference RH maps
    CH = {}
    RH = {}

    # Enumeration
    for i in range(1, max_n + 1):
        CH[i] = find(candidate, i)
        RH[i] = find(reference, i)

    # To store the precisions
    P = []
    
    for i in range(1, max_n + 1):
        # Accessing maps for each i
        R, C = RH[i], CH[i]
        # Total number of n grams in candidate
        count_c = sum(C.values())
        
        S = 0
        for token in C:
            # if the token is present in both candidate and reference, then only add the min of them, else continue
            if token in R:
                S += min(C[token], R[token])

        # If sum == 0 (equivalent to precision == 0), return 0.0
        if S == 0: return 0.0

        P.append(S / count_c)

    # Find BLEU score and cap it between 0 and 1. Since it cannot be negative so cap the upper bound only.
    return min(BP * math.exp(sum(math.log(p) for p in P) / len(P)), 1)
    
        