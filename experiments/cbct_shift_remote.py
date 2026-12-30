"""Mean keypoint displacement (moving minus fixed) per axis for every ThoraxCBCT pair with public correspondences (CPU only)."""
import json, numpy as np
from pathlib import Path
T = Path("/path/to/bioslide_workspace/data/thoraxcbct/unpacked/ThoraxCBCT"); out = {}
for k in ("01", "02"):
    for f in sorted((T / f"keypoints{k}Tr").glob(f"*_00{k}.csv")):
        p = f.name.split("_")[1]
        a = np.loadtxt(f, delimiter=","); b = np.loadtxt(f.with_name(f"ThoraxCBCT_{p}_0000.csv"), delimiter=",")
        d = b - a; out[f"{p}_{k}"] = dict(n=len(a), mean_xyz=d.mean(0).round(3).tolist(), median_xyz=np.median(d, 0).round(3).tolist(), tre=round(float(np.linalg.norm(d, axis=1).mean()), 3))
Path("/path/to/bioslide_workspace/results_official/cbct_shift.json").write_text(json.dumps(out, indent=1))
for c, r in out.items(): print(c, r)
