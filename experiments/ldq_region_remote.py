"""Diaphragm-region accuracy on Lung-DIR-QA from the stored per-landmark errors (reviewer R2 M8). CPU only, no registration rerun.

For each pair, the fixed-image landmarks are split by their head-foot position into the lower third of the lung (near the
diaphragm) and the upper two thirds. The boundary is fixed at one third of the head-foot extent of the fixed lung mask.
Reports the per-pair mean error in each region for every method, matching the statistics of Table 5.
Usage: ldq_region_remote.py     Output: results_official/ldq_region_diaphragm.json
"""
import json, sys
from pathlib import Path
import numpy as np
R = Path("/path/to/bioslide_workspace"); sys.path[:0] = [str(R / "src"), str(R / "tools_official")]
D = R / "data/lung_dir_qa"; PT = R / "results_official/ldq_points"; OUT = R / "results_official/ldq_region_diaphragm.json"
cases = sorted(D.glob("case*.npz"))
methods = sorted({p.name.split("_", 1)[1][:-4] for c in cases for p in PT.glob(f"{c.stem}_*.npy")})
res = {"boundary": "lower third of the fixed-lung head-foot extent", "per_case": {}, "methods": methods}
for p in cases:
    z = np.load(p); lf = z["lf"].astype(np.float64)              # (N, 3) in z, y, x voxel index
    fm = z["f_mask"]; zz = np.where(fm.sum(axis=(1, 2)) > 0)[0]; z0, z1 = zz.min(), zz.max()
    # head-foot is the z axis; in all 30 volumes the lung base and the abdomen lie at low z (checked on coronal views)
    t = (lf[:, 0] - z0) / max(z1 - z0, 1); lower = t <= 1 / 3          # lower third = near the diaphragm
    res["per_case"][p.stem] = {"n_lower": int(lower.sum()), "n_upper": int((~lower).sum())}
    for m in methods:
        f = PT / f"{p.stem}_{m}.npy"
        if not f.exists(): continue
        e = np.load(f)
        if len(e) != len(lf): continue
        res["per_case"][p.stem][m] = {"diaphragm_mm": float(e[lower].mean()) if lower.any() else None, "upper_mm": float(e[~lower].mean()) if (~lower).any() else None}
OUT.write_text(json.dumps(res, indent=1))
# summary
for m in methods:
    d = [res["per_case"][c][m]["diaphragm_mm"] for c in res["per_case"] if m in res["per_case"][c] and res["per_case"][c][m]["diaphragm_mm"] is not None]
    u = [res["per_case"][c][m]["upper_mm"] for c in res["per_case"] if m in res["per_case"][c] and res["per_case"][c][m]["upper_mm"] is not None]
    if d: print(f"{m:22s} diaphragm {np.mean(d):.3f} (n={len(d)})  upper {np.mean(u):.3f}")
from scipy.stats import wilcoxon
o = np.array([res["per_case"][c]["BioSlide"]["diaphragm_mm"] for c in sorted(res["per_case"])])
P = {}
for m in methods:
    if m in ("BioSlide", "Identity"): continue
    t_ = np.array([res["per_case"][c][m]["diaphragm_mm"] for c in sorted(res["per_case"])]); P[m] = (float(wilcoxon(t_ - o).pvalue), int((t_ > o).sum()), float(t_.mean()))
base = [m for m in P if m != "BioSlide_nogate"]; srt = sorted(base, key=lambda m: P[m][0]); H, mx = {}, 0
for i, m in enumerate(srt): mx = max(mx, min(1.0, P[m][0] * (len(srt) - i))); H[m] = mx
res["stats_diaphragm"] = {m: dict(p=P[m][0], wins=P[m][1], mean=P[m][2], holm=H.get(m)) for m in P}; OUT.write_text(json.dumps(res, indent=1))
for m in P: print(f"  vs {m:20s} mean {P[m][2]:.3f} ours-better {P[m][1]}/30 p {P[m][0]:.4f} holm {H.get(m)}")
print("REGION_DONE", len(cases), "cases,", len(methods), "methods")
