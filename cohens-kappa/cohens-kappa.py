def cohens_kappa(rater1, rater2):
    n = len(rater1)
    observed = sum(a == b for a, b in zip(rater1, rater2)) / n
    expected = 0.0
    for label in set(rater1) | set(rater2):
        expected += (rater1.count(label) / n) * (rater2.count(label) / n)
    if expected == 1.0:
        return 1.0
    return (observed - expected) / (1 - expected)