"""PV inputs for treatments c (2MRS reconstruction, Lilow & Nusser 2021) and b2 (linear-theory LCDM
velocity covariance).

c : z_cos per data row. Non-calibrators: solve cz_CMB = 100 r + v_los(r) (r in Mpc/h, damped fixed point
    from r0 = cz/100); calibrators: v_los at r = d_Ceph[Mpc] * 0.73. z_cos = (1+zCMB)/(1+v/c) - 1.
    Rows with r > 190 Mpc/h keep zHD.
b2: psi_perp(r), psi_par(r) tables from an Eisenstein & Hu (1998) no-wiggle P(k) (Om=0.315, Ob=0.049,
    h=0.674, ns=0.965, sigma8=0.811), f = Om^0.55; units (km/s)^2 with r in Mpc/h.
"""
import json, os, time
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates
from astropy.coordinates import SkyCoord
import astropy.units as u
from common import load_table, DATA, INTER, C_KMS

df = load_table()
n = len(df)
cal = df.IS_CALIBRATOR.values == 1
ra = df.RA.values.astype(float); dec = df.DEC.values.astype(float)
sc = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs").galactic
l = sc.l.rad; b = sc.b.rad
nvec = np.stack([np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)], axis=1)
np.save(os.path.join(INTER, "nvec_gal.npy"), nvec)

# ---------- c: 2MRS ----------
t0 = time.time()
fn = os.path.join(DATA, "coras_2mrs_lilow_nusser2021", "cartesian_grid_velocity_zCMB.dat")
V = pd.read_csv(fn, sep="\t", comment="#", header=None, engine="c", dtype=np.float32).values
V = V.reshape(201, 201, 201, 3)  # line l = (i*201 + j)*201 + k -> [i, j, k]
print("2MRS grid loaded %.1fs; |v| median %.0f km/s; mean vector (r<40 Mpc/h) computed below" % (time.time() - t0, np.median(np.linalg.norm(V, axis=-1))))
g = np.arange(-200, 201, 2.0)
X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
R = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
inner = R < 40
print("mean v (r<40 Mpc/h):", V[inner].mean(0))


def vlos(pos):  # pos (m,3) Mpc/h galactic cartesian
    idx = (pos + 200.0) / 2.0
    out = np.zeros((len(pos), 3))
    for c in range(3):
        out[:, c] = map_coordinates(V[..., c], idx.T, order=1, mode="nearest")
    return out


def vlos_r(i, r):
    return float(vlos((nvec[i] * r)[None, :])[0] @ nvec[i])


zc = df.zCMB.values
zcos = df.zHD.values.copy()
vused = np.full(n, np.nan)
rsol = np.full(n, np.nan)
for i in range(n):
    if cal[i]:
        r = 10 ** ((df.CEPH_DIST.values[i] - 25) / 5.0) * 0.73
        if r > 190:
            continue
        v = vlos_r(i, r)
    else:
        cz = C_KMS * zc[i]
        r = cz / 100.0
        if r > 190:
            continue
        for _ in range(200):
            v = vlos_r(i, r)
            rn = (cz - v) / 100.0
            rn = max(rn, 0.5)
            if abs(rn - r) < 1e-3:
                r = rn
                break
            r = 0.5 * r + 0.5 * rn
        v = vlos_r(i, r)
    vused[i] = v; rsol[i] = r
    zcos[i] = (1 + zc[i]) / (1 + v / C_KMS) - 1
ok = np.isfinite(vused)
low = ok & (zc < 0.03)
print("2MRS v_los: rows with field %d; z<0.03 rows: median |v| %.0f km/s" % (ok.sum(), np.median(np.abs(vused[low]))))
print("corr(v_2MRS, VPEC Pantheon+) z<0.03 non-cal: %.3f" % np.corrcoef(vused[low & ~cal], df.VPEC.values[low & ~cal])[0, 1])
print("rms(v_2MRS - VPEC) z<0.03 non-cal: %.0f km/s" % np.sqrt(np.mean((vused[low & ~cal] - df.VPEC.values[low & ~cal]) ** 2)))
json.dump({"z_cos_row": zcos.tolist(), "v_2mrs_row": [None if not np.isfinite(v) else float(v) for v in vused],
           "r_row_Mpc_h": [None if not np.isfinite(v) else float(v) for v in rsol],
           "note": "2MRS (Lilow&Nusser 2021) zCMB-based grid; rows without field value keep zHD"},
          open(os.path.join(INTER, "z_2mrs.json"), "w"))
del V

# ---------- b2: linear theory psi tables ----------
Om, Ob, h, ns, s8 = 0.315, 0.049, 0.674, 0.965, 0.811


def T_EH_nowiggle(k):  # k in h/Mpc
    kk = k * h  # 1/Mpc
    om0h2 = Om * h * h; ob = Ob / Om
    s = 44.5 * np.log(9.83 / om0h2) / np.sqrt(1 + 10 * (Ob * h * h) ** 0.75)
    alpha = 1 - 0.328 * np.log(431 * om0h2) * ob + 0.38 * np.log(22.3 * om0h2) * ob ** 2
    gam = Om * h * (alpha + (1 - alpha) / (1 + (0.43 * kk * s) ** 4))
    theta = 2.7255 / 2.7
    q = k * theta ** 2 / gam
    L0 = np.log(2 * np.e + 1.8 * q); C0 = 14.2 + 731 / (1 + 62.5 * q)
    return L0 / (L0 + C0 * q * q)


k = np.logspace(-5, 2, 20000)
P = k ** ns * T_EH_nowiggle(k) ** 2
W8 = 3 * (np.sin(8 * k) - 8 * k * np.cos(8 * k)) / (8 * k) ** 3
sig2 = np.trapezoid(P * W8 ** 2 * k ** 2, k) / (2 * np.pi ** 2)
P *= s8 ** 2 / sig2
f = Om ** 0.55
pref = (f * 100.0) ** 2 / (2 * np.pi ** 2)
rg = np.concatenate([[0.0], np.logspace(-2, np.log10(800), 1500)])
psi_perp = np.zeros_like(rg); psi_par = np.zeros_like(rg)
for j, r in enumerate(rg):
    x = k * r
    if r == 0:
        j0 = np.ones_like(k); j1x = np.full_like(k, 1 / 3.0)
    else:
        j0 = np.sin(x) / x
        j1x = np.where(x > 1e-3, (np.sin(x) / x ** 2 - np.cos(x) / x) / x, 1 / 3.0 - x ** 2 / 30.0)
    psi_perp[j] = pref * np.trapezoid(P * j1x, k)
    psi_par[j] = pref * np.trapezoid(P * (j0 - 2 * j1x), k)
print("linear sigma_1D = %.0f km/s; psi_par(30 Mpc/h)/psi(0) = %.2f; psi_perp(30)/psi(0)=%.2f" % (
    np.sqrt(psi_perp[0]), np.interp(30, rg, psi_par) / psi_par[0], np.interp(30, rg, psi_perp) / psi_perp[0]))
np.savez(os.path.join(INTER, "psi_linear.npz"), r=rg, psi_perp=psi_perp, psi_par=psi_par, f=f, s8=s8)
