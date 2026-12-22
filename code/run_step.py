"""Pre-specified step tests (results/prespec.json): primary, identifiability, PV/split/sample variants,
host subsets, negative controls, second-order PV bias. Writes results/intermediate/step_results.json."""
import json, os, sys
import numpy as np
from scipy.stats import chi2 as chi2d
from ladder import Ladder, table
from common import INTER, C_KMS

ZT = 0.01
DM_MP = -0.20
rng = np.random.default_rng(8166)
OUT = {}


def summarize(lad, zt=ZT, split=None, label=""):
    f = lad.fit(zt=zt, split=split)
    f0 = lad.fit(zt=zt, fix_dm=0.0, split=split)
    fmp = lad.fit(zt=zt, fix_dm=DM_MP, split=split)
    d0 = f0["chi2"] - f["chi2"]; dmp = fmp["chi2"] - f["chi2"]
    nL = int(((lad.kind == "FL") & (lad.x <= zt)).sum())
    r = {"label": label, "zt": zt, "split": split or lad.split, "pv": lad.pv, "sigv": lad.sigv,
         "N": lad.N, "nC": lad.nC, "nFL": lad.nFL, "nL_rows": nL, "nH": lad.nH,
         "dM": f["dM"], "sdM": f["sdM"], "dM_95": [f["dM"] - 1.96 * f["sdM"], f["dM"] + 1.96 * f["sdM"]],
         "Om": f["om"], "H0_free": f["H0"], "sH0_free": f["sH0"], "M_free": f["M"],
         "H0_null": f0["H0"], "H0_MP": fmp["H0"], "M_null": f0["M"],
         "dchi2_null": d0, "p_null": float(chi2d.sf(max(d0, 0), 1)),
         "dchi2_MP": dmp, "p_MP": float(chi2d.sf(max(dmp, 0), 1)),
         "log10_BF_MP_vs_null": (f0["chi2"] - fmp["chi2"]) / (2 * np.log(10))}
    return r


def show(r):
    print("%-38s dM=%+.3f+-%.3f  95%%[%+.3f,%+.3f] dchi2_null=%5.2f dchi2_MP=%6.2f log10BF=%+.2f H0=%.2f nL=%d nH=%d" % (
        r["label"], r["dM"], r["sdM"], r["dM_95"][0], r["dM_95"][1], r["dchi2_null"], r["dchi2_MP"], r["log10_BF_MP_vs_null"], r["H0_free"], r["nL_rows"], r["nH"]))


# ---------------- primary ----------------
prim = Ladder(pv="a")
P = summarize(prim, label="PRIMARY S2 PV-a grouped repaired czmin=1000")
show(P)
# check Om profile effect: fixed Om=0.334 vs profiled
fo = prim.fit(zt=ZT, om=0.334)
P["dM_fixedOm0.334"] = fo["dM"]
OUT["primary"] = P
om0 = P["Om"]

# ---------------- identifiability ----------------
W, covb = prim.weights(ZT, om0)
w = W[1]
Cw = prim.C @ w
var = float(w @ Cw)
comp = {}
isL = (prim.kind == "FL") & (prim.x <= ZT)
isF = (prim.kind == "FL") & (prim.x > ZT)
for name, m in [("C", prim.kind == "C"), ("F", isF), ("L", isL), ("H", prim.kind == "H")]:
    comp[name] = {"n_rows": int(m.sum()), "sum_abs_w": float(np.abs(w[m]).sum()), "var_share": float(w[m] @ Cw[m] / var)}
nopv = Ladder(pv="a", sigv=0.0)
pv_share = 1 - float(w @ nopv.C @ w) / var
low = isL | (prim.kind == "H")
dy = np.zeros(prim.N); dy[low] = prim.kap[low] * 100.0 / C_KMS
lever = float(w @ dy)
# drop-component sigmas
sd_noL = Ladder(pv="a", comps=("C", "F", "H")).fit(zt=ZT)["sdM"]
sd_noH = Ladder(pv="a", comps=("C", "F", "L")).fit(zt=ZT)["sdM"]
df = table()
OUT["identifiability"] = {"components": comp, "sigma_dM": float(np.sqrt(var)), "PV_share_of_var": pv_share,
                          "dDeltaM_per_100kms_coherent_outflow_below_zt": lever,
                          "sigma_dM_without_L": sd_noL, "sigma_dM_without_H": sd_noH,
                          "n_L_unique_SN": int(len(set(prim.cid[isL]))), "n_L_unique_velocity_keys": int(len(set(prim.key[isL]))),
                          "n_hosts_H": int(prim.nH), "L_z_range": [float(prim.x[isL].min()), float(prim.x[isL].max())],
                          "top10_abs_weight_rows": [{"cid": str(prim.cid[i]), "kind": str(prim.kind[i]), "x": float(prim.x[i]), "w": float(w[i])}
                                                     for i in np.argsort(-np.abs(w))[:10]]}
print("identifiability:", json.dumps(OUT["identifiability"]["components"]), "PVshare=%.2f lever=%.3f sd_noL=%.3f sd_noH=%.3f" % (pv_share, lever, sd_noL, sd_noH))

# ---------------- variants ----------------
V = []
def run(label, **kw):
    split = kw.pop("split_fit", None)
    lad = Ladder(**kw)
    r = summarize(lad, split=split, label=label)
    show(r); V.append(r); return lad, r

run("cov released (published PV indep)", pv="a_released")
run("cov repaired, published PV indep", pv="a_published_indep")
run("PV b1 zCMB sigv=250", pv="b1", sigv=250.0)
run("PV b1 zCMB sigv=350", pv="b1", sigv=350.0)
run("PV b2 zCMB linear LCDM + 150", pv="b2")
run("PV c 2MRS (Lilow&Nusser) sigv=250", pv="c")
run("split S1 (cal by host z)", pv="a", split="S1")
run("split S3 (cal by Cepheid d)", pv="a", split="S3")
run("S1 C-above only (no L, no H)", pv="a", split="S1", comps=("C", "F"))
run("cz_min=0", pv="a", cz_min=0.0)
run("cz_min=1500", pv="a", cz_min=1500.0)
run("L only (no H)", pv="a", comps=("C", "F", "L"))
run("H only (no L)", pv="a", comps=("C", "F", "H"))
run("excl. M101,N4424,N4536", pv="a", exclude_host_sne=("2011fe", "2012cg", "1981B"))
run("excl. 3 hosts, PV b1", pv="b1", exclude_host_sne=("2011fe", "2012cg", "1981B"))
run("excl. 3 hosts, PV c", pv="c", exclude_host_sne=("2011fe", "2012cg", "1981B"))
for pvv in ["b1", "b2", "c"]:
    run("split S1, PV %s" % pvv, pv=pvv, split="S1")
# mass split of L rows
x_row = df.zHD.values
mass = df.HOST_LOGMASS.values
cal = df.IS_CALIBRATOR.values == 1
run("L mass<10 only", pv="a", keep_L=(mass > 0) & (mass < 10))
run("L mass>=10 only", pv="a", keep_L=mass >= 10)
OUT["variants"] = V

# leave-one-host-out
hj = json.load(open(os.path.join(INTER, "ceph_hosts.json")))["hosts"]
loo = []
for h in hj:
    lad = Ladder(pv="a", exclude_host_sne=tuple(h["SNe"]))
    f = lad.fit(zt=ZT, om=om0)
    fmp = lad.fit(zt=ZT, om=om0, fix_dm=DM_MP)
    loo.append({"host_SNe": h["SNe"], "dM": f["dM"], "sdM": f["sdM"], "dchi2_MP": fmp["chi2"] - f["chi2"]})
d = np.array([r["dM"] for r in loo]); sh = (d - P["dM"]) / P["sdM"]
OUT["leave_one_host_out"] = {"runs": loo, "dM_min": float(d.min()), "dM_max": float(d.max()), "max_abs_shift_over_sigma": float(np.abs(sh).max()),
                             "host_of_max_shift": loo[int(np.argmax(np.abs(sh)))]["host_SNe"],
                             "dchi2_MP_min": float(min(r["dchi2_MP"] for r in loo))}
print("LOO host: dM range [%.3f, %.3f], max|shift|/sig %.2f (%s), min dchi2_MP %.2f" % (d.min(), d.max(), np.abs(sh).max(), OUT["leave_one_host_out"]["host_of_max_shift"], OUT["leave_one_host_out"]["dchi2_MP_min"]))

# leave-one-survey-out among L rows
Lrows = (~cal) & (x_row <= ZT) & (x_row > 1000 / C_KMS)
surv = []
for s in sorted(set(df.IDSURVEY.values[Lrows].tolist())):
    drop = Lrows & (df.IDSURVEY.values == s)
    lad = Ladder(pv="a", drop_rows=drop)
    f = lad.fit(zt=ZT, om=om0); fmp = lad.fit(zt=ZT, om=om0, fix_dm=DM_MP)
    surv.append({"IDSURVEY": int(s), "n_dropped": int(drop.sum()), "dM": f["dM"], "sdM": f["sdM"], "dchi2_MP": fmp["chi2"] - f["chi2"]})
OUT["leave_one_survey_out_L"] = surv
print("LOSO: dM range [%.3f, %.3f]" % (min(r["dM"] for r in surv), max(r["dM"] for r in surv)), "min dchi2_MP %.2f" % min(r["dchi2_MP"] for r in surv))

# ---------------- negative controls ----------------
plac = []
for zt in [0.05, 0.1, 0.2, 0.4]:
    f = prim.fit(zt=zt)
    plac.append({"zt": zt, "dM": f["dM"], "sdM": f["sdM"], "z": f["dM"] / f["sdM"]})
OUT["placebo"] = plac
print("placebo z:", [round(p["z"], 2) for p in plac])


def random_split_sd(lad, nrep=2000, om=om0, zt=ZT):
    below = ((lad.kind == "FL") & (lad.x <= zt)) | (lad.kind == "H")
    keys = np.unique(lad.key[below])
    X0 = lad.X(zt)
    y = lad.y(om)
    zs = []
    for _ in range(nrep):
        A = set(rng.choice(keys, size=len(keys) // 2, replace=False).tolist())
        col = (below & np.isin(lad.key, list(A))).astype(float)
        X = np.column_stack([X0, col])
        Ai = np.linalg.inv(X.T @ lad.Cinv @ X)
        b = Ai @ (X.T @ lad.Cinv @ y)
        zs.append(b[3] / np.sqrt(Ai[3, 3]))
    zs = np.array(zs)
    return float(np.sqrt(np.mean(zs ** 2))), float(np.mean(zs)), int(len(keys))


def hemi_splits(lad, om=om0, zt=ZT):
    """post-hoc diagnostic (not pre-specified): offsets of below-zt objects in sky hemispheres."""
    below = ((lad.kind == "FL") & (lad.x <= zt)) | (lad.kind == "H")
    X0 = lad.X(zt); y = lad.y(om); out = {}
    dirs = {"gal_north": np.array([0, 0, 1.0]),
            "CMB_dipole(l=264,b=48)": np.array([np.cos(np.radians(48)) * np.cos(np.radians(264)), np.cos(np.radians(48)) * np.sin(np.radians(264)), np.sin(np.radians(48))]),
            "Virgo(l=284,b=74)": np.array([np.cos(np.radians(74)) * np.cos(np.radians(284)), np.cos(np.radians(74)) * np.sin(np.radians(284)), np.sin(np.radians(74))])}
    for k, dvec in dirs.items():
        col = (below & (lad.nvec @ dvec > 0)).astype(float)
        X = np.column_stack([X0, col]); Ai = np.linalg.inv(X.T @ lad.Cinv @ X); b = Ai @ (X.T @ lad.Cinv @ y)
        out[k] = {"offset": float(b[3]), "sigma": float(np.sqrt(Ai[3, 3])), "z": float(b[3] / np.sqrt(Ai[3, 3])), "n_in": int(col.sum())}
    return out


rs = {}
for pvv, sv in [("a", 250.0), ("b1", 250.0), ("b2", 250.0), ("c", 250.0)]:
    lad = prim if pvv == "a" else Ladder(pv=pvv, sigv=sv)
    rs[pvv] = dict(zip(["rms_z", "mean_z", "n_units"], random_split_sd(lad)))
    rs[pvv]["hemispheres_posthoc"] = hemi_splits(lad)
    print("random split", pvv, rs[pvv]["rms_z"], rs[pvv]["n_units"], {k: round(v["z"], 2) for k, v in rs[pvv]["hemispheres_posthoc"].items()})
OUT["random_splits"] = rs
# calibrated-error rule
cal_var = None
if not (0.85 <= rs["a"]["rms_z"] <= 1.15):
    for sv in [300.0, 350.0, 400.0, 500.0]:
        lad = Ladder(pv="a", sigv=sv)
        sd = random_split_sd(lad, nrep=1000)[0]
        if 0.85 <= sd <= 1.15:
            cal_var = summarize(lad, label="calibrated-error PV-a sigv=%d" % sv); cal_var["random_split_rms_z"] = sd
            show(cal_var); break
OUT["calibrated_error_variant"] = cal_var

# ---------------- second-order PV bias (volume prior) ----------------
from run_step_helpers import vol_bias_mu, host_trunc_bias


bias_out = {}
for pvv in ["a", "b1"]:
    lad = prim if pvv == "a" else Ladder(pv="b1")
    Wb, _ = lad.weights(ZT, om0)
    b = np.zeros(lad.N)
    fl = lad.kind == "FL"
    for i in np.where(fl & (lad.x < 0.1))[0]:
        b[i] = vol_bias_mu(250.0 / (C_KMS * lad.x[i]))
    hh = np.where(lad.kind == "H")[0]
    for i in hh:
        h = lad.host[i]
        czexp = 73.0 * 10 ** ((hj[h]["ceph_dist"] - 25) / 5.0)
        b[i] = host_trunc_bias(czexp, 250.0, 1000.0)  # E[y_H + a] = E[5 log10(czexp / cz_obs) | cz_obs > 1000]
    shift = float(Wb[1] @ b)
    base = P if pvv == "a" else [r for r in V if r["label"].startswith("PV b1 zCMB sigv=250")][0]
    bias_out[pvv] = {"spurious_dM_expected": shift, "dM_bias_corrected": base["dM"] - shift,
                     "dchi2_MP_bias_corrected": float(((base["dM"] - shift - DM_MP) / base["sdM"]) ** 2),
                     "mean_bias_L_rows": float(b[fl & (lad.x <= ZT)].mean()), "mean_bias_H_rows": float(b[hh].mean())}
    print("2nd-order PV bias", pvv, bias_out[pvv])
OUT["second_order_pv_bias"] = bias_out
json.dump(OUT, open(os.path.join(INTER, "step_results.json"), "w"), indent=1)
print("saved")
