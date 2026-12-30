"""pairs() and load() of cbct_cv_remote.py, importable without running the experiment."""
from pathlib import Path
import numpy as np
from train_bioslide import load_nifti_zyx
TB = Path("/path/to/bioslide_workspace/data/thoraxcbct/unpacked/ThoraxCBCT")


def pairs(subjects):
    return [(f"{s:04d}", m, k) for s in subjects for m, k in (("0001", "keypoints01Tr"), ("0002", "keypoints02Tr"))]


def load(sid, mod, kd):
    f_v, sp, fa = load_nifti_zyx(TB / "imagesTr" / f"ThoraxCBCT_{sid}_{mod}.nii.gz"); m_v, _, ma = load_nifti_zyx(TB / "imagesTr" / f"ThoraxCBCT_{sid}_0000.nii.gz")
    kf, km = (np.loadtxt(str(TB / kd / f"ThoraxCBCT_{sid}_{q}.csv"), delimiter=",")[:, ::-1].copy() for q in (mod, "0000"))
    return f_v, m_v, sp, fa, ma, kf, km
