#!/bin/sh
# Full pipeline for PC-8166. Run from W/code. Data must already be in W/data (see each SOURCE.txt).
set -e
cd "$(dirname "$0")"
PY="$PWD/../.venv/bin/python"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4
$PY cov_order.py          # within-tied-zHD covariance row-order repair -> intermediate/cov_permutation.json
$PY validate_r22.py       # V1: R22 H0, M_B from SH0ES y, L, C
$PY r22_cepheid_only.py   # Cepheid-only host distances + covariance (C_Ceph)
$PY validate_pplus.py     # V2: Pantheon+SH0ES H0, Om, M vs official chain
$PY pv_fields.py          # 2MRS (CORAS) cosmological redshifts, linear-theory PV correlation tables
$PY run_step.py           # pre-specified tests at z_t = 0.01, variants, LOO, controls, 2nd-order PV bias
$PY run_scan.py           # 30-point z_t scan, 20000 null sims per PV treatment (LEE)
$PY run_extra.py          # post-hoc diagnostics (labelled post hoc)
$PY inverse_ladder.py     # DESI DR2 BAO + Pantheon+ + Planck r_d -> M_B
$PY run_extra2.py         # post hoc: PV-b1 error calibration + calibrated scan
$PY run_extra3.py         # post hoc: 20 Mpc calibrator step (arXiv:2604.12587) with full covariance + LEE
$PY il_joint.py           # post hoc: step fit with the inverse-ladder M_B imposed
$PY make_figures.py
$PY collect_results.py    # results/results.json
