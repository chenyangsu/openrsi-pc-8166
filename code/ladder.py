"""Extended distance-ladder likelihood with a magnitude step (PC-8166).

Rows:
  C : calibrator light curves, y = m - CEPH_DIST,            X = [1, S_C, 0]
  FL: non-calibrator light curves with x > xmin,             y = m - mu_shape(x, zhel; Om), X = [1, S, -1]
  H : Cepheid hosts with x_h > xmin (one row per host),       y = CEPH_DIST_h - mu_shape(x_h, zhel_h; Om), X = [0, 0, -1]
Parameters beta = (M_B, DeltaM, a = 5 log10 H0). Linear GLS at fixed Om.
"""
import json
import os
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from common import (load_table, load_cov, INTER, C_KMS, K5, mu_shape)

_DF = None
_CC = {}


def table():
    global _DF
    if _DF is None:
        _DF = load_table()
    return _DF


def cov(name, order):
    k = (name, order)
    if k not in _CC:
        _CC[k] = load_cov(name, order)
    return _CC[k]


def kappa(x):
    return K5 * (1 + x) / (x * (1 + x / 2.0))


def host_table():
    """Per-host info in the sorted-CEPH_DIST order used by ceph_cov.npy."""
    hj = json.load(open(os.path.join(INTER, "ceph_hosts.json")))["hosts"]
    Cc = np.load(os.path.join(INTER, "ceph_cov.npy"))
    return hj, Cc


def load_alt_z(pv):
    fn = {"c": "z_2mrs.json"}.get(pv)
    if fn is None:
        return None
    return json.load(open(os.path.join(INTER, fn)))


class Ladder:
    def __init__(self, pv="a", order="repaired", cz_min=1000.0, xmin=None, split="S2",
                 comps=("C", "F", "L", "H"), sigv=250.0, grouped=True, exclude_host_sne=(),
                 drop_rows=None, keep_L=None, zt_for_comps=0.01, pv_cov_extra=None):
        df = table()
        n = len(df)
        self.pv, self.split, self.sigv = pv, split, sigv
        cal = df.IS_CALIBRATOR.values == 1
        cid = df.CID.to_numpy(dtype=str)
        hj, Cc = host_table()
        cd4 = np.round(df.CEPH_DIST.values, 4)
        host_of_row = -np.ones(n, dtype=int)
        for h, rec in enumerate(hj):
            host_of_row[cal & (cd4 == round(rec["ceph_dist"], 4))] = h
        assert np.all(host_of_row[cal] >= 0)
        # split / Hubble-diagram redshift
        if pv in ("a", "a_released", "a_published_indep"):
            x = df.zHD.values.copy()
        elif pv in ("b1", "b2"):
            x = df.zCMB.values.copy()
        elif pv == "c":
            alt = load_alt_z("c")
            x = np.array(alt["z_cos_row"], dtype=float)
        else:
            raise ValueError(pv)
        zhel = df.zHEL.values
        if xmin is None:
            xmin = cz_min / C_KMS
        excl_hosts = set(host_of_row[np.isin(cid, list(exclude_host_sne)) & cal].tolist())
        rowmask_C = cal & ~np.isin(host_of_row, list(excl_hosts))
        rowmask_FL = (~cal) & (x > xmin)
        if drop_rows is not None:
            rowmask_FL &= ~drop_rows
            rowmask_C &= ~drop_rows
        if "L" not in comps:
            rowmask_FL &= x > zt_for_comps
        if "F" not in comps:
            rowmask_FL &= x <= zt_for_comps
        if keep_L is not None:  # boolean over rows: which L (x<=zt) rows to keep
            rowmask_FL &= (x > zt_for_comps) | keep_L
        if "C" not in comps:
            rowmask_C[:] = False
        iC = np.where(rowmask_C)[0]
        iFL = np.where(rowmask_FL)[0]
        # host rows
        nh = len(hj)
        xh = np.zeros(nh); zhelh = np.zeros(nh); cdh = np.zeros(nh); ezh = np.zeros(nh); zcmbh = np.zeros(nh)
        for h in range(nh):
            r = np.where(host_of_row == h)[0]
            xh[h] = x[r[0]]; zhelh[h] = zhel[r[0]]; cdh[h] = df.CEPH_DIST.values[r[0]]
            zcmbh[h] = df.zCMB.values[r[0]]
            ezh[h] = np.sqrt(max(df.zHDERR.values[r[0]] ** 2 - (250.0 / C_KMS) ** 2, 0.0))
        hmask = (xh > xmin) & ~np.isin(np.arange(nh), list(excl_hosts))
        if "H" not in comps:
            hmask[:] = False
        iH = np.where(hmask)[0]
        self.iC, self.iFL, self.iH = iC, iFL, iH
        self.nC, self.nFL, self.nH = len(iC), len(iFL), len(iH)
        N = self.nC + self.nFL + self.nH
        self.N = N
        # metadata
        self.kind = np.array(["C"] * self.nC + ["FL"] * self.nFL + ["H"] * self.nH)
        self.x = np.concatenate([x[iC], x[iFL], xh[iH]])
        self.xhost_C = np.array([xh[host_of_row[i]] for i in iC])
        self.dceph_C = 10 ** ((df.CEPH_DIST.values[iC] - 25) / 5.0)
        self.zhel = np.concatenate([zhel[iC], zhel[iFL], zhelh[iH]])
        self.rows = np.concatenate([iC, iFL, -1 - iH])
        self.host = np.concatenate([host_of_row[iC], -np.ones(self.nFL, int), iH])
        self.cid = np.concatenate([cid[iC], cid[iFL], np.array(["HOST%d" % h for h in iH])])
        self.survey = np.concatenate([df.IDSURVEY.values[iC], df.IDSURVEY.values[iFL], -np.ones(self.nH, int)])
        self.mass = np.concatenate([df.HOST_LOGMASS.values[iC], df.HOST_LOGMASS.values[iFL], -9 * np.ones(self.nH)])
        key_row = df.zCMB.values
        self.key = np.concatenate([key_row[iC], key_row[iFL], zcmbh[iH]])
        nv = np.load(os.path.join(INTER, "nvec_gal.npy"))
        hrow = np.array([np.where(host_of_row == h)[0][0] for h in range(nh)])
        self.nvec = np.concatenate([nv[iC], nv[iFL], nv[hrow[iH]]])
        self.zcmb = np.concatenate([df.zCMB.values[iC], df.zCMB.values[iFL], zcmbh[iH]])
        self.m_base = np.concatenate([df.m_b_corr.values[iC] - df.CEPH_DIST.values[iC], df.m_b_corr.values[iFL],
                                      cdh[iH]])
        # ---- covariance ----
        if pv == "a_released":
            Csn = cov("statsys", "released")
            Cfull = Csn
            pv_mode = "published"
        elif pv == "a_published_indep":
            Cfull = cov("statsys", "repaired")
            pv_mode = "published"
        else:
            Cfull = cov("statsys", "repaired").copy()
            Cfull[np.diag_indices(n)] -= np.where(cal, 0.0, df.m_b_corr_err_VPEC.values ** 2)
            pv_mode = "grouped"
        idx_sn = np.concatenate([iC, iFL])
        Cm = np.zeros((N, N))
        nsn = len(idx_sn)
        Cm[:nsn, :nsn] = Cfull[np.ix_(idx_sn, idx_sn)]
        # Cepheid host covariance for H rows and cross with C rows
        hC = host_of_row[iC]
        Cm[nsn:, nsn:] += Cc[np.ix_(iH, iH)]
        cross = -Cc[np.ix_(hC, iH)]
        Cm[:self.nC, nsn:] += cross
        Cm[nsn:, :self.nC] += cross.T
        # PV terms
        kap = np.zeros(N)
        isFLH = np.r_[np.zeros(self.nC, bool), np.ones(self.nFL + self.nH, bool)]
        kap[isFLH] = kappa(self.x[isFLH])
        self.kap = kap
        ez = np.concatenate([np.zeros(self.nC),
                             np.sqrt(np.clip(df.zHDERR.values[iFL] ** 2 - (250.0 / C_KMS) ** 2, 0, None)), ezh[iH]])
        if pv_mode == "published":
            # FL rows already contain the PV term (independent); H rows: add independent PV + z error
            sel = np.arange(nsn, N)
            Cm[sel, sel] += kap[sel] ** 2 * ((sigv / C_KMS) ** 2 + ez[sel] ** 2)
        else:
            Cm[np.diag_indices(N)] += kap ** 2 * ez ** 2
            if pv == "b2":
                Cv = (pv_cov_extra or linear_pv_cov)(self)  # (N,N) velocity covariance (km/s)^2
                Cm += np.outer(kap, kap) * Cv / C_KMS ** 2
            else:
                keys = self.key
                same = (keys[:, None] == keys[None, :]) & isFLH[:, None] & isFLH[None, :]
                Cm += np.where(same, np.outer(kap, kap), 0.0) * (sigv / C_KMS) ** 2
        self.C = Cm
        self.cf = cho_factor(Cm, lower=True)
        self.Cinv = cho_solve(self.cf, np.eye(N))
        self._mu_cache = {}

    # ---- design ----
    def S(self, zt, split=None):
        split = split or self.split
        s = np.zeros(self.N)
        fl = self.kind == "FL"
        s[fl] = self.x[fl] > zt
        c = self.kind == "C"
        if split == "S1":
            s[c] = self.xhost_C > zt
        elif split == "S3":
            s[c] = self.dceph_C > C_KMS * zt / 70.0
        return s

    def X(self, zt, step=True, split=None):
        X = np.zeros((self.N, 3))
        X[self.kind != "H", 0] = 1.0
        X[:, 1] = self.S(zt, split) if step else 0.0
        X[self.kind != "C", 2] = -1.0
        return X

    def y(self, om):
        if om not in self._mu_cache:
            mu = np.zeros(self.N)
            sel = self.kind != "C"
            mu[sel] = mu_shape(self.x[sel], self.zhel[sel], om)
            self._mu_cache[om] = mu
        return self.m_base - self._mu_cache[om]

    def fit(self, zt=0.01, om=None, step=True, fix_dm=None, split=None, om_grid=None):
        """GLS fit. If fix_dm is given, DeltaM is fixed to that value. Om profiled on om_grid if om None."""
        if om is None:
            grid = om_grid if om_grid is not None else np.arange(0.20, 0.4501, 0.005)
            res = [self.fit(zt, o, step, fix_dm, split) for o in grid]
            best = min(res, key=lambda r: r["chi2"])
            # parabolic refinement of chi2 minimum in Om
            k = int(np.argmin([r["chi2"] for r in res]))
            best["om_profiled"] = True
            return best
        X = self.X(zt, step=step, split=split)
        y = self.y(om)
        if fix_dm is not None:
            y = y - fix_dm * X[:, 1]
            X = X[:, [0, 2]]
        elif not step:
            X = X[:, [0, 2]]
        A = X.T @ self.Cinv @ X
        covb = np.linalg.inv(A)
        beta = covb @ (X.T @ self.Cinv @ y)
        r = y - X @ beta
        chi2 = float(r @ self.Cinv @ r)
        out = {"om": float(om), "chi2": chi2, "N": int(self.N)}
        if step and fix_dm is None:
            out.update(M=float(beta[0]), dM=float(beta[1]), a=float(beta[2]),
                       sM=float(np.sqrt(covb[0, 0])), sdM=float(np.sqrt(covb[1, 1])), sa=float(np.sqrt(covb[2, 2])))
        else:
            out.update(M=float(beta[0]), a=float(beta[1]), sM=float(np.sqrt(covb[0, 0])), sa=float(np.sqrt(covb[1, 1])),
                       dM=float(fix_dm if fix_dm is not None else 0.0))
        out["H0"] = 10 ** (out["a"] / 5.0)
        out["sH0"] = out["H0"] * np.log(10) / 5 * out["sa"]
        return out

    def weights(self, zt, om, split=None):
        """GLS weight vectors (rows of (X^T C^-1 X)^-1 X^T C^-1)."""
        X = self.X(zt, split=split)
        A = X.T @ self.Cinv @ X
        covb = np.linalg.inv(A)
        return covb @ X.T @ self.Cinv, covb


def linear_pv_cov(lad, zmax=0.1, sig_nl=150.0, sig_far=250.0):
    """Velocity covariance (km/s)^2 for treatment b2: linear-theory LCDM between all FL/H rows with
    zCMB < zmax (positions r = c zCMB / 100 Mpc/h along the SN direction), plus sig_nl^2 for rows
    sharing a zCMB key; sig_far^2 (same-key correlated) for rows with zCMB >= zmax; zero for C rows."""
    t = np.load(os.path.join(INTER, "psi_linear.npz"))
    N = lad.N
    Cv = np.zeros((N, N))
    isv = lad.kind != "C"
    near = isv & (lad.zcmb < zmax)
    far = isv & ~near
    idx = np.where(near)[0]
    pos = lad.nvec[idx] * (C_KMS * lad.zcmb[idx] / 100.0)[:, None]
    d = pos[:, None, :] - pos[None, :, :]
    r = np.linalg.norm(d, axis=-1)
    rhat = np.where(r[..., None] > 0, d / np.maximum(r, 1e-9)[..., None], 0.0)
    pp = np.interp(r, t["r"], t["psi_perp"]); pl = np.interp(r, t["r"], t["psi_par"])
    ni = lad.nvec[idx]
    cos = ni @ ni.T
    a1 = np.einsum("ijk,ik->ij", rhat, ni)
    a2 = np.einsum("ijk,jk->ij", rhat, ni)
    Cv[np.ix_(idx, idx)] = pp * cos + (pl - pp) * a1 * a2
    same = (lad.key[:, None] == lad.key[None, :])
    Cv += np.where(same & near[:, None] & near[None, :], sig_nl ** 2, 0.0)
    Cv += np.where(same & far[:, None] & far[None, :], sig_far ** 2, 0.0)
    return Cv
