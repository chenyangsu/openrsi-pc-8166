"""Cepheid-only GLS fit of the R22 linear system (drop all SN rows) -> Cepheid host distance
moduli mu_h and their 37x37 covariance C_Ceph. Then match R22 hosts to Pantheon+ calibrator
host groups (unique CEPH_DIST) by a one-to-one assignment on |CEPH_DIST - mu_h|.
Outputs results/intermediate/ceph_hosts.json and ceph_cov.npy (in Pantheon+ host-group order).
"""
import json, os
import numpy as np
from scipy.optimize import linear_sum_assignment
from common import INTER, load_table

y = np.load(os.path.join(INTER, "r22_y.npy")); L = np.load(os.path.join(INTER, "r22_L.npy")); C = np.load(os.path.join(INTER, "r22_C.npy"))
sn = L[:, 42] != 0
keep_r = ~sn
Lk = L[keep_r]
cols = np.where(np.abs(Lk).sum(0) > 0)[0]
print("SN rows dropped:", sn.sum(), "params kept:", len(cols), "dropped cols:", sorted(set(range(L.shape[1])) - set(cols)))
Lk = Lk[:, cols]; yk = y[keep_r]; Ck = C[np.ix_(keep_r, keep_r)]
Ci = np.linalg.inv(Ck)
cov = np.linalg.inv(Lk.T @ Ci @ Lk); q = cov @ (Lk.T @ Ci @ yk)
assert list(cols[:37]) == list(range(37))
mu = q[:37]; Cc = cov[:37, :37]
df = load_table(); cal = df.IS_CALIBRATOR.values == 1
cd = np.round(df.CEPH_DIST.values[cal], 4)
ucd, first = np.unique(cd, return_index=True)
print("Pantheon+ host groups:", len(ucd))
cost = np.abs(ucd[:, None] - mu[None, :])
r, c = linear_sum_assignment(cost)
d = ucd[r] - mu[c]
print("CEPH_DIST - mu_R22(Cepheid-only): mean %.4f rms %.4f max|.| %.4f" % (d.mean(), np.sqrt(np.mean(d ** 2)), np.abs(d).max()))
print("sigma_mu(Ceph) range %.3f - %.3f mag; mean offdiag cov %.5f mag^2" % (np.sqrt(np.diag(Cc)).min(), np.sqrt(np.diag(Cc)).max(), (Cc.sum() - np.trace(Cc)) / (37 * 36)))
Cp = Cc[np.ix_(c, c)]  # in Pantheon+ host-group order (sorted CEPH_DIST)
cid = df.CID.to_numpy(dtype=str)[cal]
hosts = []
for k, v in enumerate(ucd[r]):
    m = cd == v
    hosts.append({"ceph_dist": float(v), "r22_index": int(c[k]), "mu_r22_ceph_only": float(mu[c[k]]),
                  "sig_mu_ceph": float(np.sqrt(Cc[c[k], c[k]])), "SNe": sorted(set(cid[m].tolist()))})
json.dump({"hosts": hosts, "match_rms": float(np.sqrt(np.mean(d ** 2))), "match_max": float(np.abs(d).max())},
          open(os.path.join(INTER, "ceph_hosts.json"), "w"), indent=1)
np.save(os.path.join(INTER, "ceph_cov.npy"), Cp)
for h in hosts:
    print("%.4f %.4f %.3f %s" % (h["ceph_dist"], h["mu_r22_ceph_only"], h["sig_mu_ceph"], h["SNe"]))
