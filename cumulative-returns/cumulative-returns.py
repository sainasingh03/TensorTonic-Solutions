def cumulative_returns(returns):
    """
    Returns the compounded cumulative return after every period.
    """
    result = []
    cum = 1.0
    for r in returns:
        cum *= (1 + r)
        result.append(cum - 1)
    return result