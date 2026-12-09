def frequency_encoding(values):
    """
    Returns the relative frequency of every input value.
    """
    n = len(values)
    counts = {}
    for v in values:
        counts[v] = counts.get(v, 0) + 1
    return [counts[v] / n for v in values]