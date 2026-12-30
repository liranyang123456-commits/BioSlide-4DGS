"""Control experiment for the temporal claim: pairwise convexAdam followed by a post-hoc least-squares
fit of its nine phase displacements to the SAME shifted periodic basis used by BioSlide-4DGS.

Question answered: does joint optimization add anything beyond temporal smoothing of pairwise fields?
Metrics are computed by the same functions as in bioslide_extended_remote.py.
Output: results_official/4dct_convexadam_periodic_fit.json
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from scipy.ndimage import map_coordinates

sys.path.insert(0, "/path/to/bioslide_workspace/src")
from baselines_m2 import _ensure_repo_paths  # noqa: E402
from metrics_l2r import compute_dice, compute_regularity_metrics  # noqa: E402
from train_bioslide import extract_body_and_lung_masks, normalize_ct  # noqa: E402

_ensure_repo_paths()
from convexAdam.convex_adam_MIND import convex_adam_pt  # noqa: E402

SIX = os.environ.get("SIX") == "1"        # all six patients, with the error at the corrField correspondences
sys.path.insert(0, "/path/to/bioslide_workspace/tools_official")
from ct4d_tre import tre4d  # noqa: E402
CUR = {"key": None}
OUT = Path("/path/to/bioslide_workspace/results_official/" + ("4dct_six_periodic_fit.json" if SIX else "4dct_convexadam_periodic_fit.json"))
UNP = Path("/path/to/bioslide_workspace/data/multibreath_4dct/unpacked")
CFG = dict(lambda_weight=0.65, grid_sp=4, disp_hw=6, selected_niter=50, selected_smooth=3)
T = 10


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_ds2(p):
    im = sitk.ReadImage(str(p))
    a = sitk.GetArrayFromImage(im).astype(np.float32)
    sx, sy, sz = im.GetSpacing()
    a = 0.25 * (a[:, 0::2, 0::2] + a[:, 1::2, 0::2] + a[:, 0::2, 1::2] + a[:, 1::2, 1::2])
    return a.astype(np.float32), (float(sz), float(sy) * 2.0, float(sx) * 2.0)


def lung_mask(v):
    fn, ff = normalize_ct(v, extrapolate_fov=False)
    return (extract_body_and_lung_masks(v, fn, ff)[1] > 0.5).astype(np.float32)


def convexadam_pair(f_v, m_v, sp):
    d = convex_adam_pt(img_fixed=torch.from_numpy(np.transpose(f_v, (2, 1, 0)).copy()),
                       img_moving=torch.from_numpy(np.transpose(m_v, (2, 1, 0)).copy()),
                       mind_r=1, mind_d=2, grid_sp_adam=2, ic=True, use_mask=False, **CFG)
    return np.stack([d[..., 2].transpose(2, 1, 0) * sp[0], d[..., 1].transpose(2, 1, 0) * sp[1],
                     d[..., 0].transpose(2, 1, 0) * sp[2]], 0).astype(np.float32)


def smoother(H):
    """T x T matrix projecting phase samples onto span{1-cos(2 pi h t/T), sin(2 pi h t/T)}, h=1..H."""
    ph = np.arange(T) / T
    B = np.stack([f for h in range(1, H + 1) for f in (1 - np.cos(2 * np.pi * h * ph), np.sin(2 * np.pi * h * ph))], 1)
    return (B @ np.linalg.pinv(B)).astype(np.float32)


def evaluate(disps, masks, sp, pool):
    Z, Y, X = masks[0].shape
    zz, yy, xx = np.meshgrid(np.arange(Z), np.arange(Y), np.arange(X), indexing="ij")
    ref = masks[0]

    def one(t):
        d = disps[t]
        sc = np.stack([zz + d[0] / sp[0], yy + d[1] / sp[1], xx + d[2] / sp[2]], 0)
        wm = (map_coordinates(masks[t], sc, order=1, mode="constant", cval=0.0) >= 0.5).astype(np.float32)
        rg = compute_regularity_metrics(d, sp, lung_mask=ref)
        return compute_dice(wm, ref), rg["NDV_pct"], rg["SDlogJ"], rg["min_detJ"]

    r = np.array(list(pool.map(one, range(1, T))))
    li = ref > 0.5
    dl = disps[:, :, li]
    acc = [np.linalg.norm(dl[(k + 1) % T] - 2 * dl[k] + dl[(k - 1) % T], axis=0).mean() for k in range(T)]
    return {"MultiPhase_Dice": float(r[:, 0].mean()), "PeakInsp_ph5_Dice": float(r[4, 0]),
            "Temporal_Accel_mm_ph2": float(np.mean(acc)), "NDV_pct": float(r[:, 1].mean()),
            "SDlogJ": float(r[:, 2].mean()), "min_detJ": float(r[:, 3].min()), **(tre4d(disps, sp, CUR["key"]) if SIX else {})}


res = json.loads(OUT.read_text()) if OUT.exists() else {}
with ThreadPoolExecutor(5) as pool:
    for pid in os.environ.get("PIDS", "P112,P107,P113").split(","):
        for b in [int(x) for x in os.environ.get("BREATHS", "1,2,3,4,5").split(",")]:
            key = f"{pid}_MP{b}"
            if key in res:
                continue
            t0 = time.time(); CUR["key"] = key
            loaded = list(pool.map(load_ds2, [UNP / pid / f"MP{b}_ph{p}_masked.mha" for p in range(T)]))
            vols, sp = [v for v, _ in loaded], loaded[0][1]
            masks = list(pool.map(lung_mask, vols))
            d = np.stack([np.zeros((3,) + vols[0].shape, np.float32)] + [convexadam_pair(vols[0], vols[t], sp) for t in range(1, T)])
            torch.cuda.empty_cache()
            out = {"raw": evaluate(d, masks, sp, pool)}
            for H in (1, 2, 3):
                out[f"H{H}"] = evaluate(np.tensordot(smoother(H), d, axes=(1, 0)), masks, sp, pool)
            res[key] = out
            OUT.write_text(json.dumps(res, indent=1))
            log(key, " ".join(f"{k}:Dice={v['MultiPhase_Dice']:.4f},acc={v['Temporal_Accel_mm_ph2']:.3f},NDV={v['NDV_pct']:.4f}" for k, v in out.items()), f"{time.time()-t0:.0f}s")
log("ALL_PERIODIC_FIT_DONE")
