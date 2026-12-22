"""POST-HOC: random-split error check for PV-b1 over sigma_v in {300, 350, 400, 500} (the pre-specified
calibration ladder, applied to the pre-specified b1 scan because b1 at 250 km/s gave rms z = 1.27), and the
b1 scan + LEE at the calibrated sigma_v. Also the random-split rms of the primary for sigma_v = 300."""
import json, os
import numpy as np
from ladder import Ladder
from common import INTER

rng = np.random.default_rng(4242)
GRID = np.logspace(np.log10(0.004), np.log10(0.03), 30)


def rs_rms(lad, om, zt=0.01, nrep=2000):
    below = ((lad.kind == "FL") & (lad.x <= zt)) | (lad.kind == "H")
    keys = np.unique(lad.key[below]); X0 = lad.X(zt); y = lad.y(om); zs = []
    for _ in range(nrep):
        A = rng.choice(keys, size=len(keys) // 2, replace=False)
        col = (below & np.isin(lad.key, A)).astype(float)
        X = np.column_stack([X0, col]); Ai = np.linalg.inv(X.T @ lad.Cinv @ X); b = Ai @ (X.T @ lad.Cinv @ y)
        zs.append(b[3] / np.sqrt(Ai[3, 3]))
    return float(np.sqrt(np.mean(np.square(zs))))


def scan(lad, om, nsim=20000):
    y = lad.y(om); Wd = []; sd = []; dm = []
    for zt in GRID:
        W, cb = lad.weights(zt, om); Wd.append(W[1]); sd.append(np.sqrt(cb[1, 1])); dm.append(W[1] @ y)
    Wd = np.array(Wd); sd = np.array(sd); dm = np.array(dm); zz = dm / sd
    B = (Wd @ np.linalg.cholesky(lad.C)) / sd[:, None]
    T1s = []; T2s = []
    for _ in range(nsim // 2000):
        q = B @ rng.standard_normal((lad.N, 2000)); T2s.append(np.max(q ** 2, 0)); T1s.append(np.max(np.clip(-q, 0, None) ** 2, 0))
    T1s = np.concatenate(T1s); T2s = np.concatenate(T2s)
    T1 = np.max(np.clip(-zz, 0, None) ** 2); T2 = np.max(zz ** 2); k = int(np.argmax(zz ** 2))
    return {"zt_best": float(GRID[k]), "dM_best": float(dm[k]), "sdM_best": float(sd[k]),
            "p_global_T1": float((1 + np.sum(T1s >= T1)) / (1 + nsim)), "p_global_T2": float((1 + np.sum(T2s >= T2)) / (1 + nsim)),
            "dM": dm.tolist(), "sdM": sd.tolist()}


out = {"b1_random_split_rms": {}}
cal = None
for sv in [300.0, 350.0, 400.0, 500.0]:
    lad = Ladder(pv="b1", sigv=sv); om = lad.fit(zt=0.01, fix_dm=0.0)["om"]
    r = rs_rms(lad, om); out["b1_random_split_rms"][str(int(sv))] = r
    print("b1 sigv", sv, "rms z", round(r, 3))
    if cal is None and 0.85 <= r <= 1.15:
        cal = sv
        f = lad.fit(zt=0.01); fmp = lad.fit(zt=0.01, fix_dm=-0.2); f0 = lad.fit(zt=0.01, fix_dm=0.0)
        out["b1_calibrated"] = {"sigv": sv, "dM": f["dM"], "sdM": f["sdM"], "dchi2_MP": fmp["chi2"] - f["chi2"], "dchi2_null": f0["chi2"] - f["chi2"],
                                "scan": scan(lad, om)}
        s = out["b1_calibrated"]["scan"]
        print("calibrated b1 sigv=%d: dM=%+.3f+-%.3f dchi2_MP=%.2f | scan best zt=%.4f dM=%+.3f+-%.3f pT1=%.3f pT2=%.3f" % (
            sv, f["dM"], f["sdM"], fmp["chi2"] - f["chi2"], s["zt_best"], s["dM_best"], s["sdM_best"], s["p_global_T1"], s["p_global_T2"]))
lad = Ladder(pv="a", sigv=300.0); om = lad.fit(zt=0.01, fix_dm=0.0)["om"]
out["a_sigv300_random_split_rms"] = rs_rms(lad, om)
print("a sigv 300 rms", out["a_sigv300_random_split_rms"])
json.dump(out, open(os.path.join(INTER, "extra2_results.json"), "w"), indent=1)
