import math

def cosine_embedding_loss(x1: list, x2: list, label: int, margin: float) -> float:
    """
    Returns the cosine embedding loss as a float.
    """
    # Write code here
    dot = 0
    mag_x1 = 0
    mag_x2 = 0
    for i in range(len(x1)):
        dot = dot + (x1[i] * x2[i])
        mag_x1 += x1[i] * x1[i]
        mag_x2 += x2[i] * x2[i]
    cos_theta = float(dot / (math.sqrt(mag_x1) * (math.sqrt(mag_x2))))

    if label == int(1):
        return 1-cos_theta
    else:
        return max(0,cos_theta-float(margin))