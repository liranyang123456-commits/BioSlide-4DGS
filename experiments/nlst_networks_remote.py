"""Zero-shot NLST evaluation of the four networks trained on LungCT (VoxelMorph, LapIRN, TransMorph, CorrMLP).

Same checkpoints, preprocessing, resampling and metrics as the LungCT experiment. Runs on the CPU so that the shared
GPU is not touched. Before NLST, the three LungCT subjects are re-evaluated and compared with the logged GPU values.
If the in-plane axis directions of NLST and LungCT differ, NLST volumes are flipped to the LungCT convention for the
network and the displacement is flipped back.
"""
import json, os, sys, time
from pathlib import Path
import numpy as np, nibabel as nib, torch
torch.set_num_threads(int(os.environ.get("NT", "16")))
torch.cuda.synchronize = lambda *a, **k: None
torch.Tensor.cuda = lambda self, *a, **k: self          # the LapIRN code calls .cuda() on its sampling grids
torch.nn.Module.cuda = lambda self, *a, **k: self
sys.path.insert(0, "/path/to/bioslide_workspace/src"); sys.path.insert(0, "/path/to/bioslide_workspace/tools_official")
import baselines_m2 as B                                                             # noqa: E402
from metrics_l2r import compute_dice, compute_regularity_metrics, compute_tre_mm     # noqa: E402
from train_bioslide import load_nifti_zyx                                            # noqa: E402
from scipy.ndimage import map_coordinates                                            # noqa: E402
R = Path("/path/to/bioslide_workspace"); CK = R / "checkpoints_official"; arch = sys.argv[1]
OUT = R / "results_official" / f"nlst_net_{arch}.json"
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
dev = torch.device("cpu")
if arch == "LapIRN":
    B._ensure_repo_paths()
    from miccai2020_model_stage import (Miccai2020_LDR_laplacian_unit_add_lvl1 as L1, Miccai2020_LDR_laplacian_unit_add_lvl2 as L2,
                                        Miccai2020_LDR_laplacian_unit_add_lvl3 as L3)
    ws = B.DEEP_WORK_SHAPES["LapIRN"]; s = lambda k: tuple(w // k for w in ws)
    a = L1(2, 3, 7, is_train=True, imgshape=s(4), range_flow=0.4); b = L2(2, 3, 7, is_train=True, imgshape=s(2), range_flow=0.4, model_lvl1=a)
    net = L3(2, 3, 7, is_train=True, imgshape=ws, range_flow=0.4, model_lvl2=b); net.load_state_dict(torch.load(str(CK / "lungct_LapIRN.pt"), map_location="cpu")); net.is_train = False
else:
    net = B.build_official_deep_registrator(arch, dev); net.load_state_dict(torch.load(str(CK / f"lungct_{arch}.pt"), map_location="cpu"))
net.eval()


def infer(f, m, sp, flips):
    ax = [i for i, k in enumerate(flips) if k]
    g = (lambda v: np.flip(v, ax).copy()) if ax else (lambda v: v)
    with torch.no_grad():
        d, _ = B.infer_deep_baseline_pair(arch, net, g(f), g(m), sp, device="cpu")
    if ax:
        d = np.flip(d, [i + 1 for i in ax]).copy()
        for i in ax: d[i] *= -1
    return d


pts = lambda p: np.loadtxt(str(p), delimiter=",")[:, ::-1].copy()
res = {"check_lungct": {}, "per_case": {}}
gt = R / "repos/L2R_eval/ground-truth"
ref = json.load(open(R / "results_official" / "lungct_official_baselines.json"))["per_case"]
ax_l = nib.aff2axcodes(nib.load(str(gt / "imagesTr/LungCT_0001_0000.nii.gz")).affine)
for i in (1, 2, 3):
    c = f"LungCT_000{i}"; f, sp, _ = load_nifti_zyx(gt / f"imagesTr/{c}_0000.nii.gz"); m, _, _ = load_nifti_zyx(gt / f"imagesTr/{c}_0001.nii.gz")
    d = infer(f, m, sp, (0, 0, 0)); t = compute_tre_mm(pts(gt / f"keypointsTr/{c}_0000.csv"), pts(gt / f"keypointsTr/{c}_0001.csv"), d, sp)["TRE_mean_mm"]
    res["check_lungct"][c] = {"cpu": t, "logged": ref[c][arch]["TRE_kp_mm"]}; log(arch, c, f"kp {t:.3f} logged {ref[c][arch]['TRE_kp_mm']:.3f}")
N = R / "data/nlst/NLST"
for i in range(101, 111):
    c = f"NLST_{i:04d}"; f, sp, af = load_nifti_zyx(N / f"imagesTr/{c}_0000.nii.gz"); m, _, _ = load_nifti_zyx(N / f"imagesTr/{c}_0001.nii.gz")
    fm = (load_nifti_zyx(N / f"masksTr/{c}_0000.nii.gz")[0] > 0.5).astype(np.float32); mm = (load_nifti_zyx(N / f"masksTr/{c}_0001.nii.gz")[0] > 0.5).astype(np.float32)
    ax_n = nib.aff2axcodes(af); fl = tuple(int(ax_n[k] != ax_l[k]) for k in (2, 1, 0))
    d = infer(f, m, sp, fl); t = compute_tre_mm(pts(N / f"keypointsTr/{c}_0000.csv"), pts(N / f"keypointsTr/{c}_0001.csv"), d, sp)
    Z, Y, X = f.shape; zz, yy, xx = np.meshgrid(np.arange(Z), np.arange(Y), np.arange(X), indexing="ij")
    wm = (map_coordinates(mm, np.stack([zz + d[0] / sp[0], yy + d[1] / sp[1], xx + d[2] / sp[2]], 0), order=1, mode="constant", cval=0.0) >= 0.5).astype(np.float32)
    vz = np.where(fm > 0)[0]; z0, z1 = int(vz.min()), int(vz.max())
    res["per_case"][c] = {"TRE_kp_mm": t["TRE_mean_mm"], "TRE_kp_median_mm": t["TRE_median_mm"], "TRE_kp_p90_mm": t["TRE_p90_mm"],
                          "ValidZ_Dice": float(compute_dice(wm[z0:z1 + 1], fm[z0:z1 + 1])), "axcodes": "".join(ax_n), "flips_zyx": fl, **compute_regularity_metrics(d, sp, lung_mask=fm)}
    r = res["per_case"][c]; log(arch, c, r["axcodes"], fl, f"kp {r['TRE_kp_mm']:.3f} NDV {r['NDV_pct']:.4f}"); OUT.write_text(json.dumps(res, indent=1))
log("NLST_NET_DONE", arch)
