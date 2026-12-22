"""Shared data loading and GLS machinery for PC-8166 (SN Ia magnitude step).

All paths are relative to the work dir W (parent of code/).
Run with OMP/BLAS threads <= 4.
"""
import os
import json
import numpy as np
import pandas as pd

W = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(W, "data")
RES = os.path.join(W, "results")
INTER = os.path.join(RES, "intermediate")
FIG = os.path.join(RES, "figures")
PP = os.path.join(DATA, "pantheonplus_release")
C_KMS = 299792.458
K5 = 5.0 / np.log(10.0)


def load_table():
    df = pd.read_csv(os.path.join(PP, "Pantheon+_Data__4_DISTANCES_AND_COVAR__Pantheon+SH0ES.dat"), sep=r"\s+")
    df["CID"] = df["CID"].astype(str)
    return df


def _load_cov(name):
    cache = os.path.join(INTER, name + ".npy")
    if os.path.exists(cache):
        return np.load(cache)
    fn = {"statsys": "Pantheon+_Data__4_DISTANCES_AND_COVAR__Pantheon+SH0ES_STAT+SYS.cov",
          "stat": "Pantheon+_Data__4_DISTANCES_AND_COVAR__Pantheon+SH0ES_STATONLY.cov"}[name]
    with open(os.path.join(PP, fn)) as f:
        n = int(f.readline())
        v = np.array(f.read().split(), dtype=float)
    C = v.reshape(n, n)
    os.makedirs(INTER, exist_ok=True)
    np.save(cache, C)
    return C


def load_cov(name="statsys", order="released"):
    """Covariance in data-file row order.
    order='released': as in the file. order='repaired': rows/cols permuted with
    results/intermediate/cov_permutation.json (built by cov_order.py), so that
    row i of the returned matrix belongs to data row i."""
    C = _load_cov(name)
    if order == "released":
        return C
    perm = np.array(json.load(open(os.path.join(INTER, "cov_permutation.json")))["cov_row_for_data_row"])
    return C[np.ix_(perm, perm)]


def mu_vpec_err(z, sigv=250.0):
    """Peculiar-velocity magnitude error (Davis et al. 2011 form used by Pantheon+)."""
    return K5 * (sigv / C_KMS) * (1.0 + z) / (z * (1.0 + z / 2.0))


# --- cosmology: flat LCDM comoving distance (dimensionless, in c/H0 units) ---
_zg = np.concatenate([[0.0], np.logspace(-5, np.log10(2.5), 4000)])


def dc_over_dh(z, om):
    Ez = np.sqrt(om * (1 + _zg) ** 3 + (1 - om))
    integ = np.concatenate([[0.0], np.cumsum(0.5 * (1 / Ez[1:] + 1 / Ez[:-1]) * np.diff(_zg))])
    return np.interp(z, _zg, integ)


def mu_shape(z, zhel, om):
    """mu + 5log10(H0) ; i.e. mu = mu_shape - 5 log10 H0."""
    return 5 * np.log10((1 + zhel) * dc_over_dh(z, om) * C_KMS) + 25.0


def gls(y, X, Cinv):
    """Return beta, cov(beta), chi2 for y ~ X beta with precision Cinv."""
    A = X.T @ Cinv @ X
    b = X.T @ Cinv @ y
    covb = np.linalg.inv(A)
    beta = covb @ b
    r = y - X @ beta
    return beta, covb, float(r @ Cinv @ r)
