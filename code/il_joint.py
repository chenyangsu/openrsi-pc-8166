"""POST-HOC: consistency of the local step data with the inverse-ladder M_B.
Adds the inverse-ladder constraint M_B + DeltaM = M_IL +- sigma_IL (SNe beyond z_t = Hubble-flow SNe) as one
pseudo-row to the z_t = 0.01 step GLS (Om fixed at the primary value) and reports the step that the joint fit
needs and the chi2 cost of imposing it on the Cepheid + low-z data. The IL chain is independent of the
calibrators; its SN part reuses the F rows, so this double-counts F (small effect: F mostly fixes the slope)."""
import json, os
import numpy as np
from ladder import Ladder
from common import INTER

il = json.load(open(os.path.join(INTER, "inverse_ladder.json")))
st = json.load(open(os.path.join(INTER, "step_results.json")))
out = {}
for pv, sv in [("a", 250.), ("b1", 350.), ("b2", 250.), ("c", 250.)]:
    lad = Ladder(pv=pv, sigv=sv)
    om = lad.fit(zt=0.01)["om"]
    X = lad.X(0.01); y = lad.y(om); Ci = lad.Cinv
    A = X.T @ Ci @ X; bvec = X.T @ Ci @ y
    beta = np.linalg.solve(A, bvec); r = y - X @ beta; chi0 = r @ Ci @ r
    for model in ["lcdm", "w0wa"]:
        mil, sil = il[model]["M"]["mean"], il[model]["M"]["sd"]
        xr = np.array([1.0, 1.0, 0.0])
        A2 = A + np.outer(xr, xr) / sil ** 2; b2 = bvec + xr * mil / sil ** 2
        beta2 = np.linalg.solve(A2, b2); r2 = y - X @ beta2
        chi = r2 @ Ci @ r2 + (mil - xr @ beta2) ** 2 / sil ** 2
        cov2 = np.linalg.inv(A2)
        out["%s_%d_%s" % (pv, sv, model)] = {"dM_joint": float(beta2[1]), "sdM_joint": float(np.sqrt(cov2[1, 1])),
                                             "M_joint": float(beta2[0]), "H0_joint": float(10 ** (beta2[2] / 5)),
                                             "dchi2_imposing_IL": float(chi - chi0), "dM_local_only": float(beta[1])}
        print(pv, sv, model, {k: round(v, 3) for k, v in out["%s_%d_%s" % (pv, sv, model)].items()})
json.dump(out, open(os.path.join(INTER, "il_joint.json"), "w"), indent=1)
