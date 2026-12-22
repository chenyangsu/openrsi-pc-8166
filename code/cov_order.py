"""Derive a within-tied-zHD-group row permutation for the Pantheon+ covariance.

Background: PantheonPlusSH0ES/DataRelease issue #17 (opened 2026-12-20) reports that
.cov rows are out of the .dat row order for some light curves sharing a printed zHD.
We derive our own permutation from public columns only:
  pred_i = biasCor_m_b_COVSCALE * m_b_corr_err_RAW^2 + biasCor_m_b_COVADD
           + m_b_corr_err_VPEC^2 (non-calibrators only)
which should equal diag(STATONLY). Within each group of rows with identical zHD we solve
a one-to-one assignment (Hungarian) minimising |pred_i - T_jj|, with a secondary term
that rewards STATONLY off-diagonal structure matching same-CID duplicates.
Output: results/intermediate/cov_permutation.json with cov_row_for_data_row.
"""
import json
import os
import numpy as np
from scipy.optimize import linear_sum_assignment
from common import load_table, _load_cov, INTER

df = load_table()
T = _load_cov("stat")
V = _load_cov("statsys")
n = len(df)
cal = df.IS_CALIBRATOR.values == 1
pred = df.biasCor_m_b_COVSCALE.values * df.m_b_corr_err_RAW.values ** 2 + df.biasCor_m_b_COVADD.values
pred = pred + np.where(cal, 0.0, df.m_b_corr_err_VPEC.values ** 2)
dT = np.diag(T)
dd = df.m_b_corr_err_DIAG.values

z = df.zHD.values
_, inv, counts = np.unique(z, return_inverse=True, return_counts=True)
tied = counts[inv] > 1
res_unique = dT[~tied] - pred[~tied]
print("unique-zHD rows: n=%d rms(diagT-pred)=%.5f max=%.5f" % ((~tied).sum(), np.sqrt(np.mean(res_unique ** 2)), np.abs(res_unique).max()))
print("  noncal only: rms=%.5f ; cal only (n=%d): rms=%.5f" % (
    np.sqrt(np.mean(res_unique[~cal[~tied]] ** 2)), (cal & ~tied).sum(),
    np.sqrt(np.mean(res_unique[cal[~tied]] ** 2)) if (cal & ~tied).any() else np.nan))

perm = np.arange(n)
cid = df.CID.to_numpy(dtype=str)
changed_groups = []
for g in np.unique(inv[tied]):
    rows = np.where(inv == g)[0]
    k = len(rows)
    cost = np.abs(pred[rows][:, None] - dT[rows][None, :])
    # exact plotting-column test for non-calibrators (issue #17 comment):
    # float(format(sqrt(T_jj + V_jj), '.6g')) == m_b_corr_err_DIAG_i
    for a, i in enumerate(rows):
        if not cal[i]:
            for b, j in enumerate(rows):
                ok = float(format(np.sqrt(T[j, j] + V[j, j]), ".6g")) == dd[i]
                cost[a, b] = (0.0 if ok else 1.0) + cost[a, b]
    # secondary: off-diagonal structure in STATONLY; for a candidate assignment the
    # pattern of nonzero off-diagonals among assigned cov rows should match same-CID pairs.
    # Use exhaustive search for small groups, else Hungarian on diagonal cost only.
    best = None
    if k <= 7:
        import itertools
        for p in itertools.permutations(range(k)):
            c1 = sum(cost[a, p[a]] for a in range(k))
            sub = T[np.ix_(rows[list(p)], rows[list(p)])]
            same = cid[rows][:, None] == cid[rows][None, :]
            off = ~np.eye(k, dtype=bool)
            mism = np.sum((np.abs(sub) > 1e-6) & off & ~same) + np.sum((np.abs(sub) <= 1e-6) & off & same)
            tot = c1 + 1e-5 * mism
            if best is None or tot < best[0] - 1e-12:
                best = (tot, p, c1, mism)
        p = np.array(best[1])
    else:
        _, p = linear_sum_assignment(cost)
    newrows = rows[p]
    if np.any(newrows != rows):
        changed_groups.append({"zHD": float(z[rows[0]]), "data_rows": rows.tolist(), "CID": cid[rows].tolist(),
                               "IDSURVEY": df.IDSURVEY.values[rows].tolist(), "IS_CAL": cal[rows].astype(int).tolist(),
                               "cov_rows": newrows.tolist(),
                               "diag_cost_released": float(np.trace(cost)), "diag_cost_repaired": float(cost[np.arange(k), p].sum())})
    perm[rows] = newrows

assert sorted(perm.tolist()) == list(range(n))
r_rel = dT - pred
r_rep = dT[perm] - pred
print("tied rows n=%d: rms released=%.5f max=%.4f | repaired rms=%.5f max=%.4f" % (
    tied.sum(), np.sqrt(np.mean(r_rel[tied] ** 2)), np.abs(r_rel[tied]).max(),
    np.sqrt(np.mean(r_rep[tied] ** 2)), np.abs(r_rep[tied]).max()))
moved = int(np.sum(perm != np.arange(n)))
print("rows moved:", moved, "groups changed:", len(changed_groups))
for gch in changed_groups:
    print("  z=%.5f" % gch["zHD"], list(zip(gch["CID"], gch["IDSURVEY"], gch["IS_CAL"])), "->", gch["cov_rows"])
# check positive definiteness after removing VPEC variance from non-cal rows (repaired)
Vr = V[np.ix_(perm, perm)].copy()
Vr[np.diag_indices(n)] -= np.where(cal, 0.0, df.m_b_corr_err_VPEC.values ** 2)
ev_min_rep = np.linalg.eigvalsh(Vr).min()
Vx = V.copy()
Vx[np.diag_indices(n)] -= np.where(cal, 0.0, df.m_b_corr_err_VPEC.values ** 2)
ev_min_rel = np.linalg.eigvalsh(Vx).min()
print("min eigenvalue of STAT+SYS minus VPEC^2: released=%.3e repaired=%.3e" % (ev_min_rel, ev_min_rep))
out = {"cov_row_for_data_row": perm.tolist(), "rows_moved": moved, "groups_changed": changed_groups,
       "diag_test_unique_rms": float(np.sqrt(np.mean(res_unique ** 2))),
       "diag_test_tied_rms_released": float(np.sqrt(np.mean(r_rel[tied] ** 2))),
       "diag_test_tied_rms_repaired": float(np.sqrt(np.mean(r_rep[tied] ** 2))),
       "min_eig_noPV_released": float(ev_min_rel), "min_eig_noPV_repaired": float(ev_min_rep)}
json.dump(out, open(os.path.join(INTER, "cov_permutation.json"), "w"), indent=1)
