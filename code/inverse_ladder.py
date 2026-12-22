"""Inverse distance ladder: M_B from DESI DR2 BAO + Pantheon+ (uncalibrated, zHD > 0.01, non-calibrators,
repaired-order published covariance) + Planck 2018 r_d prior 147.09 +- 0.26 Mpc (Planck 2018 VI, Table 2,
TT,TE,EE+lowE+lensing). Flat LCDM (primary) and flat w0waCDM (secondary). emcee sampling.
Offset vs the Cepheid-calibrated M_B (no-step Pantheon+SH0ES fit, C+F, zHD>0.01)."""
import json, os
import numpy as np
import emcee
from common import DATA, INTER, C_KMS
from ladder import Ladder

lad = Ladder(pv="a_published_indep", xmin=0.01, comps=("F",))
m_obs = lad.m_base.copy(); z = lad.x; zhel = lad.zhel; Cinv = lad.Cinv
print("SN rows:", lad.N)
bm = np.loadtxt(os.path.join(DATA, "desi_dr2_bao_cobaya", "desi_gaussian_bao_ALL_GCcomb_mean.txt"), dtype=str)
bz = bm[:, 0].astype(float); bv = bm[:, 1].astype(float); bq = bm[:, 2]
bC = np.loadtxt(os.path.join(DATA, "desi_dr2_bao_cobaya", "desi_gaussian_bao_ALL_GCcomb_cov.txt"))
bCi = np.linalg.inv(bC)
zg = np.concatenate([[0.0], np.logspace(-5, np.log10(2.5), 3000)])


def Einv(om, w0=-1.0, wa=0.0):
    de = (1 + zg) ** (3 * (1 + w0 + wa)) * np.exp(-3 * wa * zg / (1 + zg))
    return 1.0 / np.sqrt(om * (1 + zg) ** 3 + (1 - om) * de)


def dist(om, w0, wa):
    ei = Einv(om, w0, wa)
    dc = np.concatenate([[0.0], np.cumsum(0.5 * (ei[1:] + ei[:-1]) * np.diff(zg))])
    return dc, ei


def loglike(th, model):
    if model == "lcdm":
        om, H0, rd, M = th; w0, wa = -1.0, 0.0
    else:
        om, H0, rd, M, w0, wa = th
        if not (-3 < w0 < 1 and -3 < wa < 2 and w0 + wa < 0):
            return -np.inf
    if not (0.05 < om < 0.7 and 40 < H0 < 110 and 130 < rd < 165 and -21 < M < -18):
        return -np.inf
    dc, ei = dist(om, w0, wa)
    DH = C_KMS / H0
    dcz = np.interp(z, zg, dc)
    mu = 5 * np.log10((1 + zhel) * dcz * DH) + 25
    r = m_obs - M - mu
    chi = r @ Cinv @ r
    DMb = np.interp(bz, zg, dc) * DH; DHb = np.interp(bz, zg, ei) * DH
    th_b = np.where(bq == "DM_over_rs", DMb / rd, np.where(bq == "DH_over_rs", DHb / rd, (bz * DMb ** 2 * DHb) ** (1 / 3) / rd))
    rb = bv - th_b
    chi += rb @ bCi @ rb
    chi += ((rd - 147.09) / 0.26) ** 2
    return -0.5 * chi


res = {}
rng = np.random.default_rng(1)
for model, p0, sc in [("lcdm", [0.30, 68.5, 147.1, -19.40], [0.01, 0.5, 0.2, 0.02]),
                      ("w0wa", [0.31, 67.5, 147.1, -19.42, -0.8, -0.6], [0.01, 0.5, 0.2, 0.02, 0.05, 0.2])]:
    nd = len(p0); nw = 32
    start = np.array(p0) + np.array(sc) * rng.standard_normal((nw, nd)) * 0.3
    s = emcee.EnsembleSampler(nw, nd, loglike, args=(model,))
    nstep = 4000 if model == "lcdm" else 16000
    s.run_mcmc(start, nstep, progress=False)
    ch = s.get_chain(discard=nstep // 3, thin=5, flat=True)
    try:
        tau = s.get_autocorr_time(discard=nstep // 3, quiet=True).tolist()
    except Exception:
        tau = None
    names = ["Om", "H0", "rd", "M"] + (["w0", "wa"] if model == "w0wa" else [])
    st = {n: {"mean": float(ch[:, i].mean()), "sd": float(ch[:, i].std()), "q16_50_84": np.quantile(ch[:, i], [0.16, 0.5, 0.84]).tolist()} for i, n in enumerate(names)}
    st["autocorr_time"] = tau; st["n_samples"] = int(len(ch)); st["acceptance"] = float(np.mean(s.acceptance_fraction))
    st["chi2_min"] = float(-2 * np.max(s.get_log_prob(discard=nstep // 3, flat=True)))
    res[model] = st
    np.save(os.path.join(INTER, "invladder_chain_%s.npy" % model), ch)
    print(model, {n: (round(st[n]["mean"], 4), round(st[n]["sd"], 4)) for n in names}, "acc", round(st["acceptance"], 2), "tau", tau)
# Cepheid M_B (no step): C + F, zHD > 0.01; repaired order with published PV and as released
ceph = {}
for pv in ["a_published_indep", "a_released"]:
    L2 = Ladder(pv=pv, xmin=0.01, comps=("C", "F"))
    f = L2.fit(zt=0.01, step=False)
    ceph[pv] = {"M": f["M"], "sM": f["sM"], "H0": f["H0"], "sH0": f["sH0"], "Om": f["om"]}
res["M_ceph"] = ceph
Mc = ceph["a_published_indep"]
for model in ["lcdm", "w0wa"]:
    ch = np.load(os.path.join(INTER, "invladder_chain_%s.npy" % model))
    off = ch[:, 3] - Mc["M"]
    s_off = np.sqrt(off.std() ** 2 + Mc["sM"] ** 2)
    res[model]["offset_M_IL_minus_M_Ceph"] = {"mean": float(off.mean()), "sd_combined": float(s_off),
                                             "z_vs_zero": float(off.mean() / s_off), "z_vs_minus0.2": float((off.mean() + 0.2) / s_off)}
    print(model, "M_IL - M_Ceph = %.3f +- %.3f" % (off.mean(), s_off))
json.dump(res, open(os.path.join(INTER, "inverse_ladder.json"), "w"), indent=1)
