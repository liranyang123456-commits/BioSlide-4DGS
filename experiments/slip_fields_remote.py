"""Save the LungCT displacement fields of the full method and of the variants without gate / without lung-surface terms.

The jump across the lung surface is analysed afterwards on the CPU (slip_analysis_remote.py). The solver, the variants and the seed are
those of clean_ablations_remote.py; the landmark error is recomputed here to confirm that the same solution was obtained.
"""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, "/path/to/bioslide_workspace/tools_official")
import clean_ablations_remote as CA
OUT = CA.ROOT / "outputs" / "slip_fields"; OUT.mkdir(parents=True, exist_ok=True)
gt = CA.ROOT / "repos/L2R_eval/ground-truth"
ref = json.loads(CA.OUT.read_text())["lungct"]
for c in (1, 2, 3):
    tag = f"LungCT_{c:04d}"
    f_v, sp, _ = CA.TB.load_nifti_zyx(gt / "imagesTr" / f"{tag}_0000.nii.gz"); m_v, _, _ = CA.TB.load_nifti_zyx(gt / "imagesTr" / f"{tag}_0001.nii.gz")
    f_m = (CA.TB.load_nifti_zyx(gt / "masksTr" / f"{tag}_0000.nii.gz")[0] > 0.5).astype(np.float32)
    lf, lm = (np.loadtxt(str(gt / "landmarksTr" / f"{tag}_{s}.csv"), delimiter=",")[:, ::-1].copy() for s in ("0000", "0001"))
    for name in ("full", "gate_off", "surface_off"):
        p = OUT / f"{tag}_{name}.npz"
        if p.exists(): continue
        CA.LCT.ABL.clear(); CA.LCT.ABL.update({} if name == "full" else {name: 1})
        d, rt, _ = CA.run_guarded(lambda: CA.LCT.register_lungct_validated_lowvram(f_v, m_v, sp, f_m, seed=42)[0], f"{tag}/{name}")
        e = CA.compute_tre_mm(lf, lm, d, sp)["TRE_mean_mm"]
        np.savez_compressed(p, d=d.astype(np.float16), sp=np.asarray(sp, float), tre=e)
        CA.log(f"[SAVED] {tag} {name} LM={e:.3f} (ablation {ref[tag][name]['TRE_lm_mm']:.3f}) {rt:.0f}s"); del d; CA.torch.cuda.empty_cache()
CA.log("SLIP_FIELDS_DONE")
