"""Validation 1: reproduce Riess et al. 2022 (R22) H0 from the official SH0ES linear system
(y, L, C in SH0ES_Data/, Pantheon+ DataRelease commit 82af144).
GLS: q = (L^T C^-1 L)^-1 L^T C^-1 y. R22 baseline: H0 = 73.04 +- 1.04 km/s/Mpc (arXiv:2112.04510 abstract).
Also stores the R22 Cepheid-host distance moduli (first 37 params) and their covariance from the
full fit, and the 77 calibrator-SN rows' SN-only covariance block, for later checks.
"""
import json
import os
import numpy as np
from astropy.io import fits
from common import PP, INTER

def rd(name):
    return fits.getdata(os.path.join(PP, "SH0ES_Data__" + name + "_shoes_ceph_topantheonwt6.0_112221.fits"))

y = np.asarray(rd("ally"), dtype=float).ravel()
L = np.asarray(rd("alll"), dtype=float)
C = np.asarray(rd("allc"), dtype=float)
print("shapes y", y.shape, "L", L.shape, "C", C.shape)
if L.shape[0] != y.size:
    L = L.T
Ci = np.linalg.inv(C)
A = L.T @ Ci @ L
cov = np.linalg.inv(A)
q = cov @ (L.T @ Ci @ y)
sig = np.sqrt(np.diag(cov))
ref = np.loadtxt(os.path.join(PP, "SH0ES_Data__lstsq_results.txt"))
print("max |q - lstsq_results| =", np.abs(q - ref[:, 0]).max(), " max |sig - ref| =", np.abs(sig - ref[:, 1]).max())
a = q[-1]
H0 = 10 ** (a / 5.0)
sH0 = H0 * np.log(10) / 5 * sig[-1]
print("5log10H0 = %.5f +- %.5f -> H0 = %.3f +- %.3f" % (a, sig[-1], H0, sH0))
# M_B^0 parameter: R22 lstsq row 42 (0-based) is -19.2381 in lstsq_results
iM = int(np.argmin(np.abs(ref[:, 0] - (-19.2381))))
print("M_B param index", iM, "value %.4f +- %.4f" % (q[iM], sig[iM]))
out = {"R22_H0_reproduced": H0, "R22_H0_err": sH0, "R22_5log10H0": a, "R22_5log10H0_err": float(sig[-1]),
       "R22_MB": float(q[iM]), "R22_MB_err": float(sig[iM]),
       "R22_published_H0": 73.04, "R22_published_H0_err": 1.04,
       "host_mu_R22": q[:37].tolist(), "host_mu_R22_err": sig[:37].tolist(),
       "n_rows": int(y.size), "n_params": int(q.size)}
json.dump(out, open(os.path.join(INTER, "validate_r22.json"), "w"), indent=1)
np.save(os.path.join(INTER, "r22_host_mu_cov.npy"), cov[:37, :37])
np.save(os.path.join(INTER, "r22_y.npy"), y); np.save(os.path.join(INTER, "r22_L.npy"), L)
np.save(os.path.join(INTER, "r22_C.npy"), C)
