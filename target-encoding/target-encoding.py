def target_encoding(categories: list, targets: list) -> list:
    """
    Returns each category replaced by its mean target value.
    
    Parameters:
    - categories: List of categorical strings.
    - targets: List of corresponding numeric target values.
    """
    # Track cumulative target sums and occurrence counts for each unique category
    sum, count = {}, {}
    
    # First pass: pair each category with its target using zip() and accumulate stats
    for cat, y in zip(categories, targets):
        sum[cat] = sum.get(cat, 0) + y   # Default to 0 if category hasn't been seen yet
        count[cat] = count.get(cat, 0) + 1 # Increment category frequency
    
    # Second pass: map each input category to its mean target (sum / count) as a float
    tar_encode = [sum[cat] / count[cat] for cat in categories]

    return tar_encode