import math
import torch

def mup_invariant_diagnostics(widths, activation_rms,
                              activation_change_rms, slope_tolerance):
    """
    Returns: dictionary containing fitted slopes, ratios, and decisions
    """
    def relative_logs(values):
        anchor = values.max()
        relative = torch.where(
            values >= anchor / 2,
            torch.log1p((values - anchor) / anchor),
            values.log() - anchor.log(),
        )
        return relative, anchor.log() + relative.mean()

    x, mean_x = relative_logs(widths.double())
    centered = x - x.mean()

    def fit(values):
        logs, mean_y = relative_logs(values.double())
        if torch.all(values == values[0]):
            return mean_y, 0.0
        slope = torch.dot(centered, logs - logs.mean()) / torch.dot(centered, centered)
        return mean_y - slope * mean_x, slope

    def invariant(slope):
        return abs(slope) <= slope_tolerance or math.isclose(
            abs(slope), slope_tolerance, rel_tol=1e-14, abs_tol=1e-14
        )

    activation_fit = fit(activation_rms)
    change_fit = fit(activation_change_rms)
    activation_slope = float(activation_fit[1])
    change_slope = float(change_fit[1])
    return {
        "activation_slope": activation_slope,
        "activation_intercept": float(activation_fit[0]),
        "change_slope": change_slope,
        "change_intercept": float(change_fit[0]),
        "activation_ratio": float(activation_rms.max() / activation_rms.min()),
        "change_ratio": float(activation_change_rms.max() / activation_change_rms.min()),
        "activation_invariant": invariant(activation_slope),
        "change_invariant": invariant(change_slope),
    }