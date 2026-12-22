"""Pre-specified z_t scan (30 log-spaced values, 0.004..0.03) with look-elsewhere calibration by
20000 Gaussian null simulations of the full data vector (S2). PV-a and PV-b1 pre-specified; PV-b2 and
PV-c run as extra (post-hoc) for comparison. Om fixed at the primary null best fit for data and sims."""
import json, os
import numpy as np
from scipy.stats import chi2 as chi2d
from ladder import Ladder
from common import INTER

GRID = np.logspace(np.log10(0.004), np.log10(0.03), 30)
NSIM = 20000
rng = np.random.default_rng(20261221)
out = {"grid": GRID.tolist(), "nsim": NSIM}
for pv, sv, pre in [("a", 250.0, True), ("b1", 250.0, True), ("b2", 250.0, False), ("c", 250.0, False)]:
    lad = Ladder(pv=pv, sigv=sv)
    f0 = lad.fit(zt=0.01, fix_dm=0.0)
    om = f0["om"]
    y = lad.y(om)
    Wd = np.zeros((len(GRID), lad.N)); sd = np.zeros(len(GRID)); dm = np.zeros(len(GRID)); nL = []
    for k, zt in enumerate(GRID):
        W, covb = lad.weights(zt, om)
        Wd[k] = W[1]; sd[k] = np.sqrt(covb[1, 1]); dm[k] = W[1] @ y
        nL.append(int(((lad.kind == "FL") & (lad.x <= zt) ).sum()))
    zsc = dm / sd
    T2 = float(np.max(zsc ** 2)); T1 = float(np.max(np.clip(-zsc, 0, None) ** 2))
    L = np.linalg.cholesky(lad.C)
    B = (Wd @ L) / sd[:, None]  # z-scores of sims = B @ eps
    T2s = np.empty(NSIM); T1s = np.empty(NSIM)
    for s in range(0, NSIM, 2000):
        e = rng.standard_normal((lad.N, 2000))
        zz = B @ e
        T2s[s:s + 2000] = np.max(zz ** 2, axis=0)
        T1s[s:s + 2000] = np.max(np.clip(-zz, 0, None) ** 2, axis=0)
    p2 = (1 + np.sum(T2s >= T2)) / (1 + NSIM); p1 = (1 + np.sum(T1s >= T1)) / (1 + NSIM)
    kbest = int(np.argmax(zsc ** 2))
    # effective number of independent tests (local p at max vs global)
    r = {"prespecified": pre, "pv": pv, "Om_fixed": om, "dM": dm.tolist(), "sdM": sd.tolist(), "z": zsc.tolist(), "nL_rows": nL,
         "T2_obs": T2, "T1_obs": T1, "p_global_T2": float(p2), "p_global_T1": float(p1),
         "zt_best": float(GRID[kbest]), "dM_best": float(dm[kbest]), "sdM_best": float(sd[kbest]),
         "p_local_best": float(chi2d.sf(T2, 1)),
         "T2_null_quantiles_50_95_99": np.quantile(T2s, [0.5, 0.95, 0.99]).tolist(),
         "T1_null_quantiles_50_95_99": np.quantile(T1s, [0.5, 0.95, 0.99]).tolist(),
         "dchi2_MP_on_grid_at_0.01": None}
    np.save(os.path.join(INTER, "scan_null_T_%s.npy" % pv), np.vstack([T1s, T2s]))
    out[pv] = r
    print("%s: best zt=%.4f dM=%+.3f+-%.3f local p=%.3g | T2=%.2f p_glob=%.3f | T1=%.2f p_glob=%.3f | null T2 95%%=%.2f" % (
        pv, r["zt_best"], r["dM_best"], r["sdM_best"], r["p_local_best"], T2, p2, T1, p1, r["T2_null_quantiles_50_95_99"][1]))
json.dump(out, open(os.path.join(INTER, "scan_results.json"), "w"), indent=1)
