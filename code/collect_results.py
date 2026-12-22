"""Collect named numbers into results/results.json. Units: magnitudes (mag) for M_B and DeltaM, km/s/Mpc for H0.
DeltaM = M_B(beyond z_t) - M_B(below z_t); negative = SNe beyond z_t brighter (the H_MP direction).
Every block says whether it was pre-specified (results/prespec.json) or post hoc."""
import json, os, hashlib, datetime
from common import INTER, RES

L = lambda n: json.load(open(os.path.join(INTER, n + ".json")))
st, sc, ex, ex2, ex3, il, ilj = L("step_results"), L("scan_results"), L("extra_results"), L("extra2_results"), L("extra3_results"), L("inverse_ladder"), L("il_joint")
v1, v2 = L("validate_r22"), L("validate_pplus")
P = st["primary"]
keep = ["dM", "sdM", "dM_95", "dchi2_null", "p_null", "dchi2_MP", "p_MP", "log10_BF_MP_vs_null", "H0_free", "H0_null", "H0_MP", "Om", "N", "nL_rows", "nH"]
trim = lambda r: {k: r[k] for k in keep if k in r}
pv_variants = [v for v in st["variants"] if v["label"].startswith(("cov ", "PV "))]
min_pv = min(v["dchi2_MP"] for v in pv_variants)
scan_trim = lambda s: {k: s[k] for k in s if k not in ("dM", "sdM", "z", "nL_rows")}
R = {
    "problem": "PC-8166: sharp local step in SN Ia absolute magnitude",
    "generated_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    "conventions": {"DeltaM": "M_B(z > z_t) - M_B(z < z_t), mag; negative = SNe beyond z_t brighter (H_MP direction)",
                    "H_MP": "DeltaM = -0.20 mag at z_t = 0.01 (Marra & Perivolaropoulos 2021, arXiv:2102.06012)",
                    "intervals": "Gaussian GLS; 68% = +-1 sigma, 95% = +-1.96 sigma; Om profiled on 0.20-0.45 grid unless stated",
                    "dchi2_MP": "chi2(DeltaM = -0.20) - chi2(DeltaM_hat), M_B and H0 profiled; p from chi2 with 1 dof",
                    "log10_BF_MP_vs_null": "log10 likelihood ratio of two point hypotheses (DeltaM=-0.20 vs 0) with M_B, H0 profiled = log10 Bayes factor with flat nuisance priors (identical determinant terms in the linear Gaussian model at fixed Om)"},
    "prespec": {"file": "results/prespec.json", "written": "2026-12-21T23:09 -0800 (log.md), sha256 f29e91d2889c64c709d471e258cce2857e28dc2f1537ebe320088c2adce32a0b",
                "amendment_1": "2026-12-21T23:11:13-0800, before any step fit; grouped PV correlation", "sha256_now": hashlib.sha256(open(os.path.join(RES, "prespec.json"), "rb").read()).hexdigest(),
                "first_step_fit_output": "results/intermediate/step_results.json written 23:16:54 -0800"},
    "validation": {
        "V1_R22": {"H0": v1["R22_H0_reproduced"], "sH0": v1["R22_H0_err"], "M_B": v1["R22_MB"], "sM_B": v1["R22_MB_err"], "published_H0": "73.04 +- 1.04 (arXiv:2112.04510)", "published_M_B": "-19.253 +- 0.027"},
        "V2_PantheonPlusSH0ES": {"ours_as_released": v2["a_released"], "ours_repaired_order": v2["a_published_indep"],
                                 "official_chain_mean_sd": v2["official_chain"], "note": "sH0_fixedOm is at fixed Om; chain sd marginalizes Om"}},
    "primary_zt_0.01": dict(trim(P), dM_fixedOm_0334=P["dM_fixedOm0.334"], M_B_calibrators=P["M_free"],
                            description="S2 (all calibrators below z_t), PV-a (zHD, VPEC, sigma_v = 250 km/s, grouped PV correlation), repaired covariance order, cz > 1000 km/s; rows C (calibrator SNe), F/L (Hubble-flow / low-z SNe), H (Cepheid hosts: CEPH_DIST vs host redshift)"),
    "decision_under_prespec": {
        "H_MP": "strongly disfavored: dchi2_MP = %.1f in primary (> 9) and > 3.84 in every pre-specified PV/covariance variant (min %.2f, PV-b1 sigma_v = 350)" % (P["dchi2_MP"], min_pv),
        "support_H_MP": False, "inconclusive": False,
        "any_step_on_grid": {"PV-a (primary)": "no detected step (global p T1 = %.3f, T2 = %.3f)" % (sc["a"]["p_global_T1"], sc["a"]["p_global_T2"]),
                             "PV-b1 sigma_v=250 (pre-specified)": "hint by the rule (global p T1 = %.3f, T2 = %.3f), but its random-split rms z = %.2f is outside [0.85, 1.15]; at the error-calibrated sigma_v = 350 (post hoc use of the pre-specified ladder) global p T1 = %.3f" % (
                                 sc["b1"]["p_global_T1"], sc["b1"]["p_global_T2"], st["random_splits"]["b1"]["rms_z"], ex2["b1_calibrated"]["scan"]["p_global_T1"])},
        "error_model_check_primary": "passed: random-split rms z = %.3f (in [0.85, 1.15]); max |placebo z| = %.2f" % (st["random_splits"]["a"]["rms_z"], max(abs(p["z"]) for p in st["placebo"]))},
    "identifiability_primary": st["identifiability"],
    "variants_zt_0.01_prespecified": [dict(trim(v), label=v["label"]) for v in st["variants"]],
    "min_dchi2_MP_over_PV_variants": min_pv,
    "leave_one_host_out": {k: v for k, v in st["leave_one_host_out"].items() if k != "runs"},
    "leave_one_survey_out_L": {"dM_range": [min(r["dM"] for r in st["leave_one_survey_out_L"]), max(r["dM"] for r in st["leave_one_survey_out_L"])],
                               "min_dchi2_MP": min(r["dchi2_MP"] for r in st["leave_one_survey_out_L"]), "n_surveys": len(st["leave_one_survey_out_L"])},
    "negative_controls": {"placebo": st["placebo"], "random_split_rms_z": {k: v["rms_z"] for k, v in st["random_splits"].items()}},
    "second_order_pv_bias": st["second_order_pv_bias"],
    "scan_prespecified": {"grid": "30 log-spaced z_t in [0.004, 0.03]", "nsim": sc["nsim"], "PV-a": scan_trim(sc["a"]), "PV-b1_sigv250": scan_trim(sc["b1"])},
    "inverse_ladder": {"lcdm": il["lcdm"], "w0wa": il["w0wa"], "M_B_Ceph": il["M_ceph"],
                       "data": "DESI DR2 BAO (13 points) + Pantheon+ non-calibrators zHD > 0.01 (published covariance, repaired order) + r_d = 147.09 +- 0.26 Mpc",
                       "offset_vs_minus0.2_note": "offset_M_IL_minus_M_Ceph is the DeltaM a step beyond the calibrators would need to reconcile the two ladders"},
    "post_hoc": {
        "scan_PV-b1_sigv350_calibrated": scan_trim(ex2["b1_calibrated"]["scan"]), "b1_random_split_rms_by_sigv": ex2["b1_random_split_rms"],
        "scan_PV-b2": scan_trim(sc["b2"]), "scan_PV-c_2MRS": scan_trim(sc["c"]),
        "vol_bias_at_best_zt": {k: ex[k] for k in ex if k.startswith("vol_bias")},
        "loo_velocity_key_at_best_zt": {k: {kk: vv for kk, vv in v.items() if kk != "runs"} for k, v in ex["loo_key_at_best_zt"].items()},
        "L_only_vs_H_only_by_PV": ex["components_by_pv"],
        "inverse_ladder_imposed_on_step_fit": ilj,
        "calibrator_20Mpc_step_arXiv_2604.12587": {k: (scan_trim(v) if k.startswith("scan") else v) for k, v in ex3.items()},
        "hemisphere_offsets": {k: v["hemispheres_posthoc"] for k, v in st["random_splits"].items()}},
}
json.dump(R, open(os.path.join(RES, "results.json"), "w"), indent=1)
print("results.json written;", R["decision_under_prespec"]["H_MP"])
