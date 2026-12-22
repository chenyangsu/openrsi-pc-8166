# PC-8166 | Is there a sharp local step in Type Ia supernova absolute magnitude?

At z_t = 0.01, Pantheon+SH0ES gives **ΔM = -0.036 ± 0.036 mag** (95% CI [-0.107, +0.035]). The pre-specified rule strongly disfavors a step of -0.20 mag (Δχ² = 20.4, p = 6.4e-6). The primary scan detected no step after the look-elsewhere correction (global p = 0.117 one-sided and 0.233 two-sided).

**The main limitation is how peculiar velocities are modelled.** The weakest pre-specified test at z_t = 0.01 gave Δχ² = 6.79 (p = 0.009). It used CMB-frame redshifts without a flow correction and a velocity dispersion of 350 km/s (PV-b1).

## What the local data measure

ΔM is the standardized B-band absolute magnitude beyond the transition minus the magnitude below it. A negative value means the more distant supernovae are brighter. The primary fit assigns all Cepheid calibrators to the near side. It assumes that the transition leaves Cepheid distances unchanged.

The fit combines 77 calibrator light curves, 1580 Hubble-flow light curves, 43 nearby light curves from 33 supernovae and the Hubble diagram of 32 Cepheid hosts. The redshift cut is cz > 1000 km/s for non-calibrators and host redshifts. The fit includes the covariance of the Cepheid distances and their covariance with the calibrator residuals.

We used generalized least squares in flat ΛCDM and profiled over the matter density. Δχ² measures the increase in χ² relative to a freely fitted step. To classify -0.20 mag as strongly disfavored, the rule required Δχ² > 9 in the primary fit and Δχ² > 3.84 in every pre-specified velocity variant. Fixing ΔM at zero gave Δχ² = 1.0. The log₁₀ likelihood ratio for -0.20 mag versus zero was -4.2.

We wrote and hashed `results/prespec.json` before any step fit. We amended it once to group shared velocity errors and hashed it again before fitting. The chronology is in `log.md`.

## Peculiar velocities and covariance

The primary model (PV-a) uses Pantheon+ flow-corrected redshifts and σ_v = 250 km/s. It assumes fully correlated velocity errors for light curves that share a CMB-frame redshift, including repeat measurements and supernovae in the same host or group. The alternatives use uncorrected CMB-frame redshifts (PV-b1), linear-theory velocity covariance (PV-b2) or the 2MRS reconstruction (PV-c).

[DataRelease issue 17](https://github.com/PantheonPlusSH0ES/DataRelease/issues/17) documents the known covariance row-order problem among rows with tied redshifts. The primary fit uses an order inferred from the published variance columns. The data owners have not confirmed that permutation.

| Covariance at z_t = 0.01 | ΔM (mag) | Δχ² for -0.20 mag |
| --- | ---: | ---: |
| As released | -0.006 ± 0.033 | 33.7 |
| Repaired order, independent velocity errors | +0.009 | 36.9 |
| Repaired order, grouped velocity errors | -0.036 ± 0.036 | 20.4 |

At fixed matter density, the Cepheid-host Hubble diagram accounts for 56% of the variance in ΔM and the nearby supernovae for 36%. Across these data sources, peculiar velocities account for 69% of the variance. In a linear sensitivity test, a coherent +100 km/s outflow applied to the nearby supernovae and host rows shifts ΔM by -0.090 mag.

An analytic volume-prior correction for velocity bias and the host redshift cut gives ΔM = -0.021 mag and Δχ² = 24.4. This calculation assumes Gaussian velocities. It does not simulate survey selection. The local fit treats velocity errors as Gaussian in magnitude space and tests only a sharp transition in Pantheon+SH0ES.

## Search over transition redshift

We scanned 30 logarithmically spaced redshifts from 0.004 to 0.03. For the look-elsewhere correction, we repeated the scan on 20000 Gaussian simulations with no step, the full covariance and fixed matter density. The one-sided test searches for brighter supernovae beyond the transition. The two-sided test allows either sign.

The primary scan peaked at z_t = 0.013 with ΔM = -0.065 ± 0.030 mag (local p = 0.032). The primary random-split check passed (rms z = 1.145). The pre-specified PV-b1 scan at σ_v = 250 km/s gave a hint of a step (one-sided global p = 0.023), but its random-split rms z of 1.27 fell outside [0.85, 1.15]. **Post hoc**, calibrating PV-b1 to σ_v = 350 km/s gave rms z = 1.06 and one-sided global p = 0.067. The fixed-redshift test at that dispersion was pre-specified.

## Comparison with earlier work

- **Dong et al. (arXiv:2610.31181)** compared the Cepheid-host and supernova intercepts. We fit a step amplitude and interval and measured its sensitivity to velocities. Excluding M101, NGC 4424 and NGC 4536 gave ΔM = -0.038 ± 0.036 mag. We did not reproduce their exact intercept estimator.
- **Hu et al. (arXiv:2612.12937)** scanned for steps using only zHD > 0.01. We include the nearby supernovae and the Cepheid-host Hubble diagram with its distance covariance. In a **post hoc** 2MRS scan, a feature near their preferred redshift appeared at z_t = 0.013 (ΔM = -0.092 ± 0.030 mag, one-sided global p = 0.012). It disappeared in the **post hoc** linear-theory scan (one-sided global p = 0.33).
- **Perivolaropoulos and Stamou (arXiv:2604.12587)** reported brighter calibrators below 20 Mpc. Our **post hoc** check split calibrators by Cepheid distance. Their split used m_B + 19.253. With the full covariance for calibrator and Hubble-flow rows, we obtained ΔM = +0.081 ± 0.050 mag. The **post hoc** distance scan gave a two-sided global p = 0.21.

## How large a step would reconcile the ladders?

The Cepheid calibration gives M_B = -19.244 ± 0.029 mag. The inverse ladder combines Pantheon+ non-calibrators at zHD > 0.01 with the Gaussian DESI DR2 baryon acoustic oscillation likelihood and the Planck sound-horizon prior r_d = 147.09 ± 0.26 Mpc. We assume standard distance duality.

| Model | Inverse-ladder M_B (mag) | Inverse ladder minus Cepheid calibration (mag) |
| --- | ---: | ---: |
| Flat ΛCDM | -19.403 ± 0.013 | -0.158 ± 0.032 |
| Flat w₀wₐCDM | -19.416 ± 0.015 | -0.172 ± 0.033 |

The offset is the step needed to reconcile the calibrations. We added the calibration variances to estimate its uncertainty. The offset alone cannot locate a transition or establish whether selection, calibration or local motions explain the discrepancy.

In a **post hoc** joint fit, imposing the flat ΛCDM inverse-ladder M_B beyond z_t = 0.01 cost Δχ² = 7.0 under PV-a and 2.2 under PV-b1 at σ_v = 350 km/s. This fit uses the Hubble-flow supernova rows twice, so it cannot serve as an independent test.

## Reproduction

Run from the repository root in a checkout whose path contains no spaces. The shell script uses `.venv/bin/python`. Use the Python version listed in `code/requirements.txt` to create the environment.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r code/requirements.txt
mkdir -p results/intermediate
python code/download_data.py
sh code/run_all.sh
```

The download script checks the inputs against the `SOURCE.txt` files in `data/`. Run it first. The shell script starts with the covariance repair and validation checks. It then runs the fits and simulations, generates the figures and writes `results/results.json`.

## File layout

| Path | Contents |
| --- | --- |
| `code/` | Download script, dependencies, fitting and validation code, pipeline and plotting scripts |
| `data/` | Input manifests and downloaded Pantheon+SH0ES, DESI and CORAS files |
| `results/prespec.json` | Local pre-specification and amendment |
| `results/results.json` | Estimates, checks, decisions and separate `post_hoc` block |
| `results/intermediate/` | Covariance permutation, individual fits, null simulations and inverse-ladder chains |
| `results/figures/` | `fig1_lowz_residuals_and_profile`, `fig2_zt_scan_lee` and `fig3_robustness_and_inverse_ladder` in PDF and PNG |
| `notes/` | Claims, sources and comparisons with earlier work |
| `log.md` | Analysis chronology |

## Sources used

- [Brout et al., Pantheon+ cosmological constraints](https://arxiv.org/abs/2202.04077)
- [Cobaya maintainers, DESI DR2 BAO likelihood data](https://github.com/CobayaSampler/bao_data)
- [Dong et al., local distance-ladder intercepts](https://arxiv.org/abs/2610.31181)
- [Hu et al., redshift-dependent Type Ia luminosity](https://arxiv.org/abs/2612.12937)
- [Jia et al., local void and magnitude transitions](https://arxiv.org/abs/2504.13380) (abstract only)
- [Lilow, CORAS documentation and 2MRS reconstruction](https://github.com/rlilow/CORAS)
- [Marra and Perivolaropoulos, proposed local transition](https://arxiv.org/abs/2102.06012)
- [Meyers, covariance row order in DataRelease issue 17](https://github.com/PantheonPlusSH0ES/DataRelease/issues/17)
- [Pantheon+ and SH0ES teams, data, covariance matrices and reference chain](https://github.com/PantheonPlusSH0ES/DataRelease)
- [Perivolaropoulos and Skara, magnitude homogeneity in Pantheon+](https://arxiv.org/abs/2301.01024)
- [Perivolaropoulos and Stamou, the 20 Mpc transition](https://arxiv.org/abs/2604.12587)
- [Planck Collaboration, cosmological parameters and sound horizon](https://arxiv.org/abs/1807.06209)
- [Riess et al., SH0ES calibration and host identifications](https://arxiv.org/abs/2112.04510)
- [Shao and Bengaly, Hubble-flow uniformity](https://arxiv.org/abs/2510.19945) (abstract only)
- [Tiwari et al., distance duality](https://arxiv.org/abs/2607.08654) (abstract only)
