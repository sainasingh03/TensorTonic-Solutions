import math
from statistics import NormalDist

def ab_test_conversion(control_conversions: int, control_n: int, treatment_conversions: int, treatment_n: int, alpha: float = 0.05) -> dict:
    control_rate = control_conversions / control_n
    treatment_rate = treatment_conversions / treatment_n
    lift = treatment_rate - control_rate

    pooled_rate = (control_conversions + treatment_conversions) / (control_n + treatment_n)
    pooled_se = math.sqrt(pooled_rate * (1 - pooled_rate) * (1 / control_n + 1 / treatment_n))
    if pooled_se == 0:
        z = 0.0
        p_value = 1.0
    else:
        z = lift / pooled_se
        p_value = math.erfc(abs(z) / math.sqrt(2))

    unpooled_se = math.sqrt(
        control_rate * (1 - control_rate) / control_n
        + treatment_rate * (1 - treatment_rate) / treatment_n
    )
    z_alpha = NormalDist().inv_cdf(1 - alpha / 2)
    half_width = z_alpha * unpooled_se

    return {
        "lift": lift,
        "z": z,
        "p_value": p_value,
        "ci_low": lift - half_width,
        "ci_high": lift + half_width,
        "significant": p_value < alpha,
    }