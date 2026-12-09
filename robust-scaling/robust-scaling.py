import random
def robust_scaling(values: list) -> list:
    """
    Returns values centered by the median and scaled by the interquartile range.
    """
    # Write code here
    n = len(values)
    if n == 1:
        return [0.0]

    def quickselect(nums: list, k: int) -> float:
        curr = nums
        while True:
            pivot = random.choice(curr)
            lt = [x for x in curr if x < pivot]
            eq = [x for x in curr if x == pivot]
            gt = [x for x in curr if x > pivot]
            if k < len(lt):
                curr = lt
            elif k < len(lt) + len(eq):
                return float(pivot)
            else:
                k -= len(lt) + len(eq)
                curr = gt

    def median_by_index(lo: int, hi: int) -> float:
        length = hi - lo
        mid = lo + length // 2
        if length % 2 == 1:
            return quickselect(values, mid)
        return (quickselect(values, mid - 1) + quickselect(values, mid)) / 2.0

    q2 = median_by_index(0, n)
    q1 = median_by_index(0, n // 2)
    q3 = median_by_index((n + 1) // 2, n)
    iqr = q3 - q1

    if iqr == 0:
        return [float(x - q2) for x in values]
    return [(x - q2) / iqr for x in values]