"""POST-HOC: the 20 Mpc calibrator step of arXiv:2604.12587 in this likelihood.
Split S3 (calibrators by Cepheid distance d > c z_t / 70 Mpc; SNe and hosts by redshift).
(i) C+F only: calibrators below vs above d_t, Hubble flow gives a (closest to the published test).
(ii) full C+F+L+H at d_t = 20 Mpc.  (iii) S3 scan on the 30-point grid with 20000 null sims (LEE), C+F only and full."""
import json, os
import numpy as np
from ladder import Ladder
from common import INTER, C_KMS

rng = np.random.default_rng(2604)
GRID = np.logspace(np.log10(0.004), np.log10(0.03), 30)
ZT20 = 20.0 * 70.0 / C_KMS
out = {"zt_for_20Mpc": ZT20}


def one(lad, zt, label):
    f = lad.fit(zt=zt, split="S3"); f0 = lad.fit(zt=zt, split="S3", fix_dm=0.0); fps = lad.fit(zt=zt, split="S3", fix_dm=0.192)
    nb = int((lad.kind == "C").sum() - lad.S(zt, "S3")[lad.kind == "C"].sum())
    r = {"label": label, "dM": f["dM"], "sdM": f["sdM"], "dchi2_null": f0["chi2"] - f["chi2"], "dchi2_PS_plus0.192": fps["chi2"] - f["chi2"],
         "n_cal_rows_below": nb, "n_cal_rows_above": int((lad.kind == "C").sum()) - nb, "H0": f["H0"]}
    print("%-34s dM=%+.3f+-%.3f dchi2_null=%.2f dchi2(+0.192)=%.2f cal below/above %d/%d" % (label, r["dM"], r["sdM"], r["dchi2_null"], r["dchi2_PS_plus0.192"], nb, r["n_cal_rows_above"]))
    return r


def scan(lad, nsim=20000):
    om = lad.fit(zt=0.01, split="S3", fix_dm=0.0)["om"]; y = lad.y(om)
    Wd = []; sd = []; dm = []
    for zt in GRID:
        W, cb = lad.weights(zt, om, split="S3"); Wd.append(W[1]); sd.append(np.sqrt(cb[1, 1])); dm.append(W[1] @ y)
    Wd = np.array(Wd); sd = np.array(sd); dm = np.array(dm); zz = dm / sd
    B = (Wd @ np.linalg.cholesky(lad.C)) / sd[:, None]
    T2s = []
    for _ in range(nsim // 2000):
        q = B @ rng.standard_normal((lad.N, 2000)); T2s.append(np.max(q ** 2, 0))
    T2s = np.concatenate(T2s); T2 = float(np.max(zz ** 2)); k = int(np.argmax(zz ** 2))
    return {"zt_best": float(GRID[k]), "d_best_Mpc": float(GRID[k] * C_KMS / 70), "dM_best": float(dm[k]), "sdM_best": float(sd[k]),
            "T2_obs": T2, "p_global_T2": float((1 + np.sum(T2s >= T2)) / (1 + nsim)), "dM": dm.tolist(), "sdM": sd.tolist()}


cf = Ladder(pv="a", comps=("C", "F"))
full = Ladder(pv="a")
out["CF_20Mpc"] = one(cf, ZT20, "S3 C+F only, d_t=20 Mpc")
out["full_20Mpc"] = one(full, ZT20, "S3 full (C+F+L+H), d_t=20 Mpc")
out["CF_20Mpc_b1"] = one(Ladder(pv="b1", comps=("C", "F")), ZT20, "S3 C+F only, PV-b1")
out["scan_CF"] = scan(cf); out["scan_full"] = scan(full)
for k in ["scan_CF", "scan_full"]:
    s = out[k]; print(k, "best d=%.1f Mpc dM=%+.3f+-%.3f T2=%.2f p_global=%.3f" % (s["d_best_Mpc"], s["dM_best"], s["sdM_best"], s["T2_obs"], s["p_global_T2"]))
json.dump(out, open(os.path.join(INTER, "extra3_results.json"), "w"), indent=1)
