"""CPU check of the pre-alignment on fold-A dev pairs only: translation, keypoint TRE identity vs translation-only."""
import sys, time, json, numpy as np
from pathlib import Path
R = Path("/path/to/bioslide_workspace"); sys.path[:0] = [str(R / "src"), str(R / "tools_official")]
from train_bioslide import load_nifti_zyx
from metrics_l2r import compute_tre_mm
from cbct_prealign import estimate_translation, shift_moving, add_translation
TB = R / "data/thoraxcbct/unpacked/ThoraxCBCT"
res = {}
for s in range(3):
    for mod, kd in (("0001", "keypoints01Tr"), ("0002", "keypoints02Tr")):
        sid = f"{s:04d}"; f_v, sp, _ = load_nifti_zyx(TB / "imagesTr" / f"ThoraxCBCT_{sid}_{mod}.nii.gz"); m_v, _, _ = load_nifti_zyx(TB / "imagesTr" / f"ThoraxCBCT_{sid}_0000.nii.gz")
        kf, km = (np.loadtxt(str(TB / kd / f"ThoraxCBCT_{sid}_{q}.csv"), delimiter=",")[:, ::-1].copy() for q in (mod, "0000"))
        t0 = time.time(); t, mv = estimate_translation(f_v, m_v, sp)
        z = np.zeros((3,) + f_v.shape, np.float32)
        id_ = compute_tre_mm(kf, km, z, sp)["TRE_mean_mm"]; tr = compute_tre_mm(kf, km, add_translation(z, t), sp)["TRE_mean_mm"]
        kpm = ((km - kf) * np.asarray(sp)).mean(0)
        if s == 0 and mod == "0001":
            ms = shift_moving(m_v, t, sp); print("shift check minmax", m_v.min(), ms.min(), ms.max())
        res[f"ThoraxCBCT_{sid}_{mod[-2:]}"] = dict(t_zyx_mm=[float(x) for x in t], kp_mean_zyx_mm=[float(x) for x in kpm], TRE_identity_mm=float(id_), TRE_translation_mm=float(tr), MI=mv)
        print(f"{sid}_{mod[-2:]} t_zyx={np.round(t,2)} kp_mean_zyx={np.round(kpm,2)} TRE id {id_:.2f} -> trans {tr:.2f} MI {mv:.3f} fmin {f_v.min():.0f} mmin {m_v.min():.0f} {time.time()-t0:.0f}s", flush=True)
(R / "results_official/cbct_prealign_test.json").write_text(json.dumps(res, indent=1)); print("PREALIGN_DONE")
