"""POST-HOC diagnostics (not in prespec; labelled as such in results):
1. L-only / H-only components under each PV treatment at z_t = 0.01.
2. Scan for PV-b1 with sigma_v = 350 km/s (error-model check failed for b1 at 250) with 20000 null sims.
3. Leave-one-velocity-key-out at the best scan point of PV-a and PV-c.
4. Profile chi2(DeltaM) at z_t = 0.01 per PV treatment (for figures).
5. Volume-prior bias at the PV-c best scan point."""
import json, os
import numpy as np
from ladder import Ladder
from common import INTER, C_KMS

out = {}
comp = []
for pv, sv in [("a", 250.), ("b1", 250.), ("b1", 350.), ("b2", 250.), ("c", 250.)]:
    for comps, lab in [(("C", "F", "L"), "L only"), (("C", "F", "H"), "H only")]:
        lad = Ladder(pv=pv, sigv=sv, comps=comps)
        f = lad.fit(zt=0.01); fmp = lad.fit(zt=0.01, fix_dm=-0.2)
        comp.append({"pv": pv, "sigv": sv, "comp": lab, "dM": f["dM"], "sdM": f["sdM"], "dchi2_MP": fmp["chi2"] - f["chi2"], "H0": f["H0"]})
        print(pv, sv, lab, "dM=%+.3f+-%.3f dchi2_MP=%.2f H0=%.2f" % (f["dM"], f["sdM"], fmp["chi2"] - f["chi2"], f["H0"]))
out["components_by_pv"] = comp

GRID = np.logspace(np.log10(0.004), np.log10(0.03), 30)
rng = np.random.default_rng(99)
lad = Ladder(pv="b1", sigv=350.0)
om = lad.fit(zt=0.01, fix_dm=0.0)["om"]; y = lad.y(om)
Wd = []; sd = []; dm = []
for zt in GRID:
    W, cb = lad.weights(zt, om); Wd.append(W[1]); sd.append(np.sqrt(cb[1, 1])); dm.append(W[1] @ y)
Wd = np.array(Wd); sd = np.array(sd); dm = np.array(dm); zz = dm / sd
B = (Wd @ np.linalg.cholesky(lad.C)) / sd[:, None]
T1s = []; T2s = []
for s in range(10):
    e = rng.standard_normal((lad.N, 2000)); q = B @ e
    T2s.append(np.max(q ** 2, 0)); T1s.append(np.max(np.clip(-q, 0, None) ** 2, 0))
T1s = np.concatenate(T1s); T2s = np.concatenate(T2s)
T1 = np.max(np.clip(-zz, 0, None) ** 2); T2 = np.max(zz ** 2); k = int(np.argmax(zz ** 2))
out["scan_b1_sigv350"] = {"zt_best": float(GRID[k]), "dM_best": float(dm[k]), "sdM_best": float(sd[k]),
                          "p_global_T1": float((1 + np.sum(T1s >= T1)) / (1 + len(T1s))), "p_global_T2": float((1 + np.sum(T2s >= T2)) / (1 + len(T2s))),
                          "dM": dm.tolist(), "sdM": sd.tolist()}
print("scan b1 350:", {k2: v for k2, v in out["scan_b1_sigv350"].items() if k2 not in ("dM", "sdM")})

scan = json.load(open(os.path.join(INTER, "scan_results.json")))
lk = {}
for pv in ["a", "c"]:
    zt = scan[pv]["zt_best"]
    lad = Ladder(pv=pv); om = scan[pv]["Om_fixed"]
    base = lad.fit(zt=zt, om=om)
    below = ((lad.kind == "FL") & (lad.x <= zt))
    keys = np.unique(lad.key[below & (lad.x > 0.0085)])  # objects just below z_t drive the step
    res = []
    df_rows = lad.rows
    for kk in keys:
        rows = df_rows[(lad.key == kk) & (lad.kind == "FL")]
        drop = np.zeros(1701, bool); drop[rows] = True
        L2 = Ladder(pv=pv, drop_rows=drop)
        f = L2.fit(zt=zt, om=om)
        res.append({"key_zCMB": float(kk), "cids": sorted(set(lad.cid[(lad.key == kk)].tolist())), "dM": f["dM"], "sdM": f["sdM"]})
    d = np.array([r["dM"] for r in res])
    j = int(np.argmax(d))
    lk[pv] = {"zt": zt, "dM_all": base["dM"], "sdM_all": base["sdM"], "n_keys_tested": len(res), "dM_range": [float(d.min()), float(d.max())],
              "most_influential": res[j], "runs": res}
    print("LOO-key", pv, "zt=%.4f base %.3f+-%.3f range [%.3f, %.3f] most infl %s" % (zt, base["dM"], base["sdM"], d.min(), d.max(), res[j]["cids"]))
out["loo_key_at_best_zt"] = lk

prof = {}
grid = np.linspace(-0.35, 0.15, 101)
for pv, sv in [("a", 250.), ("b1", 250.), ("b1", 350.), ("b2", 250.), ("c", 250.), ("a_released", 250.)]:
    lad = Ladder(pv=pv, sigv=sv)
    om = lad.fit(zt=0.01)["om"]
    c2 = np.array([lad.fit(zt=0.01, om=om, fix_dm=g)["chi2"] for g in grid])
    prof["%s_%d" % (pv, sv)] = (c2 - c2.min()).tolist()
out["profile_grid"] = grid.tolist(); out["profiles"] = prof

# volume-prior bias at PV-c best scan z_t
from run_step_helpers import vol_bias_mu, host_trunc_bias
hj = json.load(open(os.path.join(INTER, "ceph_hosts.json")))["hosts"]
for pv in ["c", "a"]:
    zt = scan[pv]["zt_best"]; lad = Ladder(pv=pv); om = scan[pv]["Om_fixed"]
    W, _ = lad.weights(zt, om)
    b = np.zeros(lad.N)
    for i in np.where((lad.kind == "FL") & (lad.x < 0.1))[0]:
        b[i] = vol_bias_mu(250.0 / (C_KMS * lad.x[i]))
    for i in np.where(lad.kind == "H")[0]:
        b[i] = host_trunc_bias(73.0 * 10 ** ((hj[lad.host[i]]["ceph_dist"] - 25) / 5.0), 250.0, 1000.0)
    out["vol_bias_at_best_zt_%s" % pv] = {"zt": zt, "spurious_dM": float(W[1] @ b), "dM_corrected": float(scan[pv]["dM_best"] - W[1] @ b),
                                          "z_corrected": float((scan[pv]["dM_best"] - W[1] @ b) / scan[pv]["sdM_best"])}
    print("vol bias at best zt", pv, out["vol_bias_at_best_zt_%s" % pv])
json.dump(out, open(os.path.join(INTER, "extra_results.json"), "w"), indent=1)
