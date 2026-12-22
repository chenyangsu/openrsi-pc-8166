"""Second-order PV bias helpers (volume prior; truncated Gaussian redshift scatter)."""
import numpy as np


def vol_bias_mu(s):
    """E[5 log10 u] for p(u) ~ u^2 N(u; 1, s), u > 0 (u = H0 d / cz_obs, s = sigma_v / cz_obs)."""
    u = np.linspace(1e-4, 1 + 12 * s, 6000)
    p = u ** 2 * np.exp(-(1 - u) ** 2 / (2 * s * s))
    return float(np.trapezoid(5 * np.log10(u) * p, u) / np.trapezoid(p, u))


def host_trunc_bias(czexp, sv, czmin):
    """E[5 log10(czexp / cz_obs) | cz_obs > czmin], cz_obs ~ N(czexp, sv)."""
    v = np.linspace(czmin, czexp + 8 * sv, 6000)
    p = np.exp(-(v - czexp) ** 2 / (2 * sv * sv))
    return float(np.trapezoid(5 * np.log10(czexp / v) * p, v) / np.trapezoid(p, v))
