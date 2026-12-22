"""Validation 2: Pantheon+SH0ES flat LCDM (C + F rows, zHD > 0.01, as-released covariance, no step)
vs the official Pantheon+SH0ES_FlatLambdaCDM emcee chain (DataRelease 5_COSMOLOGY/chains)."""
import gzip, json, os
import numpy as np
from common import PP, INTER
from ladder import Ladder

out = {}
for order in ["a_released", "a_published_indep"]:
    lad = Ladder(pv=order, xmin=0.01, comps=("C", "F"))
    grid = np.arange(0.25, 0.42, 0.001)
    res = [lad.fit(om=o, step=False) for o in grid]
    chi = np.array([r["chi2"] for r in res])
    k = int(np.argmin(chi))
    # Om 1-sigma from profile chi2
    ok = grid[chi <= chi[k] + 1]
    b = res[k]
    out[order] = {"N": lad.N, "nC": lad.nC, "nF": lad.nFL, "Om": float(grid[k]), "Om_lo": float(ok.min()), "Om_hi": float(ok.max()),
                  "H0": b["H0"], "sH0_fixedOm": b["sH0"], "M": b["M"], "sM": b["sM"], "chi2": b["chi2"]}
    print(order, json.dumps(out[order]))
fn = os.path.join(PP, "Pantheon+_Data__5_COSMOLOGY__chains__Pantheon+SH0ES__Pantheon+SH0ES_FlatLambdaCDM.txt.gz")
ch = np.loadtxt(gzip.open(fn, "rt"))
w = ch[:, -1]
def wstat(v):
    m = np.average(v, weights=w); s = np.sqrt(np.average((v - m) ** 2, weights=w)); return float(m), float(s)
out["official_chain"] = {"Om": wstat(ch[:, 0]), "h0": wstat(ch[:, 1]), "M": wstat(ch[:, 2]), "n_samples": int(len(ch))}
print("official chain:", out["official_chain"])
json.dump(out, open(os.path.join(INTER, "validate_pplus.json"), "w"), indent=1)
