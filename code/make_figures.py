"""Figures for PC-8166 (PNG 300 dpi + PDF, fonts embedded as TrueType). Okabe-Ito palette, Arial, 6-7.5 pt
at 180 mm width (double column)."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
from ladder import Ladder
from common import INTER, FIG, C_KMS

fams = {f.name for f in font_manager.fontManager.ttflist}
FONT = "Arial" if "Arial" in fams else "DejaVu Sans"
plt.rcParams.update({"font.family": FONT, "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5,
                     "legend.fontsize": 6, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "pdf.fonttype": 42,
                     "axes.linewidth": 0.6, "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": FONT + ":italic",
                     "mathtext.bf": FONT + ":bold", "axes.unicode_minus": True})
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442", "blue": "#0072B2", "verm": "#D55E00", "purple": "#CC79A7"}
MM = 1 / 25.4
st = json.load(open(os.path.join(INTER, "step_results.json")))
sc = json.load(open(os.path.join(INTER, "scan_results.json")))
ex = json.load(open(os.path.join(INTER, "extra_results.json")))
ex2 = json.load(open(os.path.join(INTER, "extra2_results.json")))
il = json.load(open(os.path.join(INTER, "inverse_ladder.json")))
os.makedirs(FIG, exist_ok=True)
M_ = "−"  # true minus
P = st["primary"]
ILO = il["lcdm"]["offset_M_IL_minus_M_Ceph"]


def f(x, d=3):
    return ("%." + str(d) + "f") % x if x >= 0 else M_ + ("%." + str(d) + "f") % (-x)


def logx(ax, ticks):
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FixedFormatter([("%g" % t) for t in ticks]))
    ax.xaxis.set_minor_locator(NullLocator())


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


# ---------- Fig 1: low-z residuals (A) and profile chi2 (B) ----------
lad = Ladder(pv="a")
f0 = lad.fit(zt=0.01, fix_dm=0.0)
om = f0["om"]
y = lad.y(om)
res = y - (lad.X(0.01, step=False)[:, [0, 2]] @ np.array([f0["M"], f0["a"]]))
fl = lad.kind == "FL"; hh = lad.kind == "H"
sig_diag = np.sqrt(np.diag(lad.C))
fig, ax = plt.subplots(1, 2, figsize=(180 * MM, 82 * MM), gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.28})
a = ax[0]
m = fl & (lad.x < 0.05)
a.scatter(lad.x[m], res[m], s=2.5, c="0.72", lw=0, label="Pantheon+ SN light curves, non-calibrator (n=%d at z<0.05)" % m.sum(), zorder=1)
a.errorbar(lad.x[hh], res[hh], yerr=sig_diag[hh], fmt="s", ms=2.3, color=OI["verm"], ecolor=OI["verm"], elinewidth=0.5, capsize=0,
           label="Cepheid hosts, CEPH_DIST " + M_ + r" $\mu(z)$, $\pm1\sigma$ incl. PV (n=%d hosts)" % hh.sum(), zorder=3)
edges = np.array([1000 / C_KMS, 0.005, 0.0075, 0.01, 0.0133, 0.0175, 0.0233, 0.035, 0.05])
for lo, hi in zip(edges[:-1], edges[1:]):
    s = fl & (lad.x > lo) & (lad.x <= hi)
    if s.sum() < 3:
        continue
    idx = np.where(s)[0]
    Ci = np.linalg.inv(lad.C[np.ix_(idx, idx)])
    one = np.ones(len(idx)); v = 1 / (one @ Ci @ one); mu_b = v * (one @ Ci @ res[idx])
    a.errorbar(np.sqrt(lo * hi), mu_b, yerr=np.sqrt(v), fmt="o", ms=3.5, color=OI["blue"], elinewidth=0.9, capsize=1.5, zorder=4)
a.errorbar([], [], yerr=[], fmt="o", ms=3.5, color=OI["blue"], label=r"GLS bin mean of SN rows, $\pm1\sigma$ (full covariance incl. correlated PV)")
off = 5 * np.log10(P["H0_null"] / P["H0_MP"])
zz = np.array([1000 / C_KMS, 0.01, 0.01, 0.05])
a.plot(zz, [off, off, off - 0.2, off - 0.2], color=OI["orange"], lw=1.2, ls="--",
       label=r"$H_{\rm MP}$: $\Delta M$ = " + M_ + r"0.20 at $z_t$ = 0.01 (refit $H_0$ = %.1f)" % P["H0_MP"])
a.plot(zz, [0, 0, P["dM"], P["dM"]], color=OI["black"], lw=0.9, label=r"Best fit: $\Delta M$ = %s $\pm$ %.3f mag ($H_0$ = %.1f)" % (f(P["dM"]), P["sdM"], P["H0_free"]))
a.axhline(0, color="0.4", lw=0.4, ls=":")
a.axvline(0.01, color="0.5", lw=0.5, ls=":")
logx(a, [0.003, 0.005, 0.01, 0.02, 0.03, 0.05]); a.set_xlim(0.003, 0.05); a.set_ylim(-1.3, 1.3)
a.set_xlabel(r"Redshift $z_{\rm HD}$ (CMB frame, Pantheon+ VPEC-corrected)")
a.set_ylabel(r"Hubble residual vs. no-step fit (mag); $>$0: fainter / farther")
a.set_title(r"A  Low-$z$ residuals, primary analysis (no-step $H_0$ = %.1f km s$^{-1}$ Mpc$^{-1}$)" % P["H0_null"], loc="left")
a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False, fontsize=5.8, ncol=1)
b = ax[1]
g = np.array(ex["profile_grid"])
for key, lab, col, ls in [("a_250", r"PV-a: $z_{\rm HD}$, $\sigma_v$ = 250 km s$^{-1}$ (primary)", OI["black"], "-"),
                          ("a_released_250", "PV-a, covariance as released", "0.5", ":"),
                          ("b1_250", r"PV-b1: $z_{\rm CMB}$, $\sigma_v$ = 250", OI["sky"], "--"),
                          ("b1_350", r"PV-b1: $z_{\rm CMB}$, $\sigma_v$ = 350 (error-calibrated)", OI["blue"], "--"),
                          ("b2_250", r"PV-b2: $z_{\rm CMB}$, linear-theory velocity covariance", OI["green"], "-."),
                          ("c_250", r"PV-c: 2MRS reconstruction (Lilow & Nusser 2021)", OI["purple"], "-")]:
    b.plot(g, ex["profiles"][key], color=col, ls=ls, lw=1, label=lab)
for lv, t in [(3.84, "95%"), (9.0, r"3$\sigma$")]:
    b.axhline(lv, color="0.6", lw=0.5, ls=":"); b.text(-0.045, lv + 0.4, t, ha="center", fontsize=6, color="0.35")
b.axvline(-0.2, color=OI["orange"], lw=1, ls="--")
b.text(-0.205, 38.5, r"$H_{\rm MP}$", ha="right", va="top", fontsize=6.5, color=OI["orange"])
b.axvspan(ILO["mean"] - ILO["sd_combined"], ILO["mean"] + ILO["sd_combined"], color=OI["yellow"], alpha=0.4, lw=0,
          label=r"$\Delta M$ that would match the inverse ladder ($M_B^{\rm IL} - M_B^{\rm Ceph}$, $\Lambda$CDM, $\pm1\sigma$)")
b.set_xlim(-0.35, 0.15); b.set_ylim(0, 40)
b.set_xlabel(r"$\Delta M = M_B(z > 0.01) - M_B(z < 0.01)$ (mag)")
b.set_ylabel(r"$\Delta\chi^2$ (profiled over $M_B$, $H_0$; $\Omega_m$ fixed)")
b.set_title(r"B  Step amplitude at $z_t$ = 0.01 (n = %d data rows)" % P["N"], loc="left")
b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False, fontsize=5.8, ncol=1)
save(fig, "fig1_lowz_residuals_and_profile")

# ---------- Fig 2: scan ----------
fig, ax = plt.subplots(1, 2, figsize=(180 * MM, 80 * MM), gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.25})
a = ax[0]
G = np.array(sc["grid"])
A = sc["a"]; dm = np.array(A["dM"]); sd = np.array(A["sdM"])
a.fill_between(G, dm - 1.96 * sd, dm + 1.96 * sd, color="0.87", lw=0, label="PV-a 95% CI (pointwise)")
a.fill_between(G, dm - sd, dm + sd, color="0.68", lw=0, label="PV-a 68% CI (pointwise)")
a.plot(G, dm, color=OI["black"], lw=1.1, label=r"PV-a (primary, pre-specified), global $p_{T1}$ = %.2f" % A["p_global_T1"])
a.plot(G, sc["b1"]["dM"], color=OI["sky"], lw=1, ls="--", label=r"PV-b1, $\sigma_v$ = 250 (pre-specified), global $p_{T1}$ = %.3f" % sc["b1"]["p_global_T1"])
a.plot(G, ex2["b1_calibrated"]["scan"]["dM"], color=OI["blue"], lw=1, ls=":",
       label=r"PV-b1, $\sigma_v$ = 350 (error-calibrated, post hoc), global $p_{T1}$ = %.3f" % ex2["b1_calibrated"]["scan"]["p_global_T1"])
a.plot(G, sc["b2"]["dM"], color=OI["green"], lw=1, ls="-.", label=r"PV-b2, linear-theory covariance (post hoc), global $p_{T1}$ = %.2f" % sc["b2"]["p_global_T1"])
a.plot(G, sc["c"]["dM"], color=OI["purple"], lw=1, label=r"PV-c, 2MRS reconstruction (post hoc), global $p_{T1}$ = %.3f" % sc["c"]["p_global_T1"])
a.plot([0.01], [-0.2], marker="*", ms=8, color=OI["orange"], ls="none", label=r"$H_{\rm MP}$ ($z_t$ = 0.01, $\Delta M$ = " + M_ + "0.20)")
a.axvline(0.00467, color="0.5", lw=0.6, ls=":"); a.text(0.00475, 0.12, "~20 Mpc", fontsize=6, color="0.35")
a.axhline(0, color="0.4", lw=0.4)
logx(a, [0.004, 0.005, 0.007, 0.01, 0.015, 0.02, 0.03]); a.set_xlim(0.004, 0.03); a.set_ylim(-0.3, 0.15)
a.set_xlabel(r"Transition redshift $z_t$")
a.set_ylabel(r"$\hat{\Delta M}$ (mag); $<$0: SNe beyond $z_t$ brighter")
a.set_title(r"A  Step amplitude vs. $z_t$ (30-point pre-specified grid, split S2)", loc="left")
a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=False, fontsize=5.8)
b = ax[1]
bins = np.linspace(0, 16, 65)
for k, col, ls, lab in [("a", OI["black"], "-", "PV-a"), ("b1", OI["sky"], "--", r"PV-b1 ($\sigma_v$ = 250)"), ("c", OI["purple"], "-", "PV-c")]:
    T = np.load(os.path.join(INTER, "scan_null_T_%s.npy" % k))
    b.hist(T[0], bins=bins, density=True, histtype="step", color=col, ls=ls, lw=0.9, label="%s null, n = %d sims" % (lab, T.shape[1]))
    b.axvline(sc[k]["T1_obs"], color=col, ls=ls, lw=1.4, alpha=0.8)
    b.text(sc[k]["T1_obs"] + 0.3, 0.6 if k == "a" else (0.25 if k == "b1" else 0.1), "%s obs.\n$p$ = %.3f" % (lab.split(" ")[0], sc[k]["p_global_T1"]), color=col, fontsize=5.8)
b.set_yscale("log"); b.set_xlim(0, 16)
b.set_xlabel(r"$T_1 = \max_{z_t}\,[\max(0, -\hat{\Delta M}/\sigma)]^2$")
b.set_ylabel("Probability density under no-step null")
b.set_title("B  Look-elsewhere calibration (vertical lines: observed)", loc="left")
b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=False, fontsize=5.8)
save(fig, "fig2_zt_scan_lee")

# ---------- Fig 3: robustness forest (A) + inverse ladder (B) ----------
nice = {"cov released (published PV indep)": "Covariance as released (independent PV)",
        "cov repaired, published PV indep": "Repaired order, independent PV (published)",
        "PV b1 zCMB sigv=250": r"PV-b1: $z_{\rm CMB}$, $\sigma_v$ = 250",
        "PV b1 zCMB sigv=350": r"PV-b1: $z_{\rm CMB}$, $\sigma_v$ = 350",
        "PV b2 zCMB linear LCDM + 150": "PV-b2: linear-theory velocity cov.",
        "PV c 2MRS (Lilow&Nusser) sigv=250": "PV-c: 2MRS reconstruction",
        "split S1 (cal by host z)": "Split S1 (calibrators by host z)",
        "split S3 (cal by Cepheid d)": "Split S3 (calibrators by Cepheid d)",
        "S1 C-above only (no L, no H)": r"S1, calibrators above $z_t$ only (no L, H)",
        "cz_min=0": r"$cz_{\min}$ = 0", "cz_min=1500": r"$cz_{\min}$ = 1500 km s$^{-1}$",
        "L only (no H)": "Low-z SNe only (no host Hubble diagram)", "H only (no L)": "Host Hubble diagram only (no low-z SNe)",
        "excl. M101,N4424,N4536": "Excl. M101, NGC 4424, NGC 4536",
        "excl. 3 hosts, PV b1": "Excl. 3 hosts, PV-b1", "excl. 3 hosts, PV c": "Excl. 3 hosts, PV-c",
        "split S1, PV b1": "S1 + PV-b1", "split S1, PV b2": "S1 + PV-b2", "split S1, PV c": "S1 + PV-c",
        "L mass<10 only": r"Low-z SNe, host log$M_*$ < 10 only", "L mass>=10 only": r"Low-z SNe, host log$M_*$ $\geq$ 10 only"}
rows = [("PRIMARY: S2, PV-a, repaired, $cz$ > 1000", P)] + [(nice[v["label"]], v) for v in st["variants"]]
fig, ax = plt.subplots(1, 2, figsize=(180 * MM, 112 * MM), gridspec_kw={"width_ratios": [1.75, 1], "wspace": 0.08})
a = ax[0]
n = len(rows)
a.axvspan(ILO["mean"] - ILO["sd_combined"], ILO["mean"] + ILO["sd_combined"], color=OI["yellow"], alpha=0.4, lw=0)
for i, (lab, r) in enumerate(rows):
    yy = n - i
    col = OI["black"] if i == 0 else (OI["blue"] if ("PV" in lab or "ovariance" in lab or "order" in lab) else OI["green"])
    a.errorbar(r["dM"], yy, xerr=1.96 * r["sdM"], fmt="o", ms=2.8, color=col, elinewidth=0.9, capsize=1.3)
    a.text(0.235, yy, "%d / %d" % (r["nL_rows"], r["nH"]), va="center", ha="center", fontsize=5.6)
    a.text(0.33, yy, "%.1f" % r["dchi2_MP"], va="center", ha="center", fontsize=5.6)
a.text(0.235, n + 1, r"$n_L$ / $n_H$", va="center", ha="center", fontsize=5.6, fontweight="bold")
a.text(0.33, n + 1, r"$\Delta\chi^2_{\rm MP}$", va="center", ha="center", fontsize=5.6, fontweight="bold")
a.set_yticks(range(n, 0, -1)); a.set_yticklabels([lab for lab, _ in rows], fontsize=5.8)
a.axvline(0, color="0.4", lw=0.5); a.axvline(-0.2, color=OI["orange"], lw=1, ls="--")
a.text(-0.205, 0.45, r"$H_{\rm MP}$", ha="right", fontsize=6, color=OI["orange"])
a.set_xlim(-0.40, 0.37); a.set_ylim(0, n + 2.4)
a.text(-0.39, n + 1.75, r"Dashed: $H_{\rm MP}$ ($\Delta M$ = " + M_ + "0.20)\n" + r"Yellow: $\Delta M$ matching the inverse ladder ($\pm1\sigma$)", fontsize=5.6, va="center", bbox=dict(facecolor="white", edgecolor="none", pad=0.6), zorder=5)
a.set_xticks([-0.4, -0.3, -0.2, -0.1, 0, 0.1, 0.2])
a.set_xlabel(r"$\hat{\Delta M}$ at $z_t$ = 0.01 (mag), 95% CI")
a.set_title(r"A  Pre-specified variants (blue: PV/covariance; green: split/sample)", loc="left")
b = ax[1]
Mc = il["M_ceph"]["a_published_indep"]
items = [(r"Cepheid ladder, no step (C + F, $z$ > 0.01)", Mc["M"], Mc["sM"], OI["verm"]),
         (r"Inverse ladder, flat $\Lambda$CDM", il["lcdm"]["M"]["mean"], il["lcdm"]["M"]["sd"], OI["blue"]),
         (r"Inverse ladder, flat $w_0w_a$CDM", il["w0wa"]["M"]["mean"], il["w0wa"]["M"]["sd"], OI["sky"]),
         (r"Cepheid $M_B$ + $\hat{\Delta M}$ (primary): SNe beyond $z_t$", P["M_free"] + P["dM"], None, OI["black"])]
sM_beyond = float(np.sqrt(P["sdM"] ** 2 + Mc["sM"] ** 2))  # conservative (ignores negative correlation)
for i, (lab, mval, sval, col) in enumerate(items):
    sval = sM_beyond if sval is None else sval
    yy = len(items) - i
    b.errorbar(mval, yy, xerr=1.96 * sval, fmt="none", ecolor=col, elinewidth=0.6, capsize=2)
    b.errorbar(mval, yy, xerr=sval, fmt="o", color=col, ms=3.5, elinewidth=2)
    b.text(-19.47, yy + 0.22, lab, fontsize=5.8, va="bottom", ha="left")
b.set_yticks([]); b.set_xlim(-19.48, -19.15); b.set_xticks([-19.45, -19.35, -19.25, -19.15]); b.set_ylim(0.4, len(items) + 0.75)
b.set_xlabel(r"$M_B$ (mag); thick bar 68%, thin bar 95%")
b.set_title(r"B  $M_B$: Cepheid vs. inverse ladder", loc="left")
b.text(0.02, 0.02, "Inverse ladder: DESI DR2 BAO + Pantheon+ (z > 0.01)\n" + r"+ $r_d$ = 147.09 $\pm$ 0.26 Mpc (Planck 2018)" +
       "\n" + r"$M_B^{\rm IL} - M_B^{\rm Ceph}$ = %s $\pm$ %.3f mag ($\Lambda$CDM)" % (f(ILO["mean"]), ILO["sd_combined"]), transform=b.transAxes, fontsize=5.2)
save(fig, "fig3_robustness_and_inverse_ladder")
print("figures written with font", FONT)
