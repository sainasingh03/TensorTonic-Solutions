def polynomial_features(values, degree):
    """
    Returns powers from zero through degree for every value.
    """
    return [[x ** p for p in range(degree + 1)] for x in values]