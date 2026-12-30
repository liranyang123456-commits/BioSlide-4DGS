"""Run the 4 missing ThoraxCBCT mechanistic ablations across all 5 remaining pairs
(0000_02, 0001_01, 0001_02, 0002_01, 0002_02) and diagnose ThoraxCBCT_0002_01.

Uses the exact same protocol, seed=42, checkpoints, and metric functions as
run_m2_full_experiments.py (read-only loading of cbct_CrossModalMINDPrior3D_v3.pt
and cbct_CrossModalPyramidPrior3D_v3.pt). Checkpoints after every pair.
Writes ONLY /path/to/bioslide_workspace/results_official/cbct_6pair_ablations.json.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/path/to/bioslide_workspace/src")
from baselines_m2 import (  # noqa: E402
    CrossModalMINDPrior3D,
    CrossModalPyramidPrior3D,
    DualScaleCrossModalPrior3D,
)
from metrics_l2r import compute_regularity_metrics, compute_tre_mm  # noqa: E402
from train_bioslide import (  # noqa: E402
    extract_body_and_lung_masks,
    load_nifti_zyx,
    normalize_ct,
    register_pair_bioslide,
)

RES = Path("/path/to/bioslide_workspace/results_official")
RES.mkdir(parents=True, exist_ok=True)
OUT = RES / "cbct_6pair_ablations.json"
DIAG_ONLY = os.environ.get("DIAG_ONLY", "0") == "1"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _eval_cbct(kp_f, kp_m, d, sp, body):
    tre = compute_tre_mm(kp_f, kp_m, d, sp)
    rg = compute_regularity_metrics(d, sp, lung_mask=body)
    return {**tre, **rg}


def _kp_disp_stats(kp_f, kp_m, sp):
    delta = (kp_m - kp_f) * np.asarray(sp, dtype=np.float64)[None, :]
    nrm = np.linalg.norm(delta, axis=1)
    return {
        "n_kp": int(len(kp_f)),
        "init_mean_zyx_mm": [float(x) for x in delta.mean(axis=0)],
        "init_median_zyx_mm": [float(x) for x in np.median(delta, axis=0)],
        "init_std_zyx_mm": [float(x) for x in delta.std(axis=0)],
        "init_norm_mean_mm": float(nrm.mean()),
        "init_norm_p90_mm": float(np.percentile(nrm, 90)),
        "init_norm_max_mm": float(nrm.max()),
    }


def _eval_disp_stats(kp_f, kp_m, d, sp):
    from scipy.ndimage import map_coordinates
    coords = kp_f.T
    pred = np.stack([map_coordinates(d[c], coords, order=1, mode="nearest") for c in range(3)], axis=1)
    gt = (kp_m - kp_f) * np.asarray(sp, dtype=np.float64)[None, :]
    err = np.linalg.norm(pred - gt, axis=1)
    cos = float(np.sum(pred * gt) / (np.linalg.norm(pred) * np.linalg.norm(gt) + 1e-8))
    return {
        "pred_mean_zyx_mm": [float(x) for x in pred.mean(axis=0)],
        "pred_norm_mean_mm": float(np.linalg.norm(pred, axis=1).mean()),
        "cosine_align": cos,
        "frac_improved": float(np.mean(err < np.linalg.norm(gt, axis=1))),
        "mean_err_mm": float(err.mean()),
    }


def _load_cbct_prior_readonly(ckpt_dir: Path, dev: torch.device) -> DualScaleCrossModalPrior3D:
    """Load the 4 pre-trained disjoint (0003..0010) checkpoints directly without scanning training volumes."""
    g_v3 = CrossModalMINDPrior3D(in_ch=30).to(dev)
    g_v3.load_state_dict(torch.load(str(ckpt_dir / "cbct_CrossModalMINDPrior3D_v3.pt"), map_location=dev))
    g_v3.eval()
    p_v3 = CrossModalPyramidPrior3D(in_single_ch=15).to(dev)
    p_v3.load_state_dict(torch.load(str(ckpt_dir / "cbct_CrossModalPyramidPrior3D_v3.pt"), map_location=dev))
    p_v3.eval()
    bg_p = ckpt_dir / "cbct_CrossModalMINDPrior3D.pt"
    bp_p = ckpt_dir / "cbct_CrossModalPyramidPrior3D_v2.pt"
    base_g = base_p = None
    if bg_p.exists() and bp_p.exists():
        base_g = CrossModalMINDPrior3D(in_ch=28).to(dev)
        base_g.load_state_dict(torch.load(str(bg_p), map_location=dev))
        base_g.eval()
        base_p = CrossModalPyramidPrior3D(in_single_ch=14).to(dev)
        base_p.load_state_dict(torch.load(str(bp_p), map_location=dev))
        base_p.eval()
    dual = DualScaleCrossModalPrior3D(g_v3, p_v3, base_g, base_p).to(dev)
    dual.eval()
    return dual


def main():
    tb = Path("/path/to/bioslide_workspace/data/thoraxcbct/unpacked/ThoraxCBCT")
    logged = json.loads(Path("/path/to/bioslide_workspace/results/part2_thoraxcbct_sota_and_ablations.json").read_text())["per_pair"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cbct_prior = _load_cbct_prior_readonly(Path("/path/to/bioslide_workspace/checkpoints"), dev)
    log("Loaded DualScaleCrossModalPrior3D read-only (v3 + v2 base checkpoints)")

    data = json.loads(OUT.read_text()) if OUT.exists() else {"per_pair": {}, "diagnostics": {}}
    pairs = [(s, m) for s in ("0000", "0001", "0002") for m in ("0001", "0002")]

    for sid, fmod in pairs:
        tag = f"ThoraxCBCT_{sid}_{fmod[-2:]}"
        kd = "keypoints01Tr" if fmod == "0001" else "keypoints02Tr"
        f_v, sp, _ = load_nifti_zyx(tb / "imagesTr" / f"ThoraxCBCT_{sid}_{fmod}.nii.gz")
        m_v, _, _ = load_nifti_zyx(tb / "imagesTr" / f"ThoraxCBCT_{sid}_0000.nii.gz")
        kp_f = np.loadtxt(str(tb / kd / f"ThoraxCBCT_{sid}_{fmod}.csv"), delimiter=",")[:, ::-1].copy()
        kp_m = np.loadtxt(str(tb / kd / f"ThoraxCBCT_{sid}_0000.csv"), delimiter=",")[:, ::-1].copy()
        fn, ff = normalize_ct(f_v)
        mn, mf = normalize_ct(m_v)
        body_f, lung_f = extract_body_and_lung_masks(f_v, fn, ff)
        body_m, lung_m = extract_body_and_lung_masks(m_v, mn, mf)

        diag = {
            "shape_zyx": list(f_v.shape),
            "spacing_zyx": [float(x) for x in sp],
            "f_min_hu": float(f_v.min()),
            "m_min_hu": float(m_v.min()),
            "f_fov_frac": float(ff.mean()),
            "m_fov_frac": float(mf.mean()),
            "body_f_frac": float((body_f > 0.5).mean()),
            "lung_f_frac": float((lung_f > 0.5).mean()),
            "lung_m_frac": float((lung_m > 0.5).mean()),
            **_kp_disp_stats(kp_f, kp_m, sp),
        }
        data["diagnostics"][tag] = diag
        log(f"DIAG {tag}: init_mean_zyx={np.round(diag['init_mean_zyx_mm'], 2).tolist()} norm={diag['init_norm_mean_mm']:.2f} lung_f={diag['lung_f_frac']:.3f} lung_m={diag['lung_m_frac']:.3f} fov_f={diag['f_fov_frac']:.3f}")

        if DIAG_ONLY:
            continue

        cur = data["per_pair"].get(tag, {})
        # Reuse logged BioSlide_4DGS_Full and 0000_01 ablations without duplicating work.
        for existing_k in ("BioSlide_4DGS_Full", "BioSlide_4DGS_ZeroShot", "wo_NeoHookean_Barrier", "wo_PleuralSliding", "wo_MIND_SSC"):
            if existing_k in logged[tag] and existing_k not in cur:
                cur[existing_k] = logged[tag][existing_k]

        specs = [
            ("BioSlide_4DGS_ZeroShot", dict(cbct_prior_net=None)),
            ("wo_NeoHookean_Barrier", dict(cbct_prior_net=cbct_prior, use_neohookean=False)),
            ("wo_PleuralSliding", dict(cbct_prior_net=cbct_prior, use_sliding_decoupling=False)),
            ("wo_MIND_SSC", dict(cbct_prior_net=None, use_mind=False)),
        ]
        for aname, kw in specs:
            if aname in cur:
                log(f"skip {tag} {aname} (already present: {cur[aname]['TRE_mean_mm']:.3f})")
                continue
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            d_a, _ = register_pair_bioslide(f_v, m_v, sp, fixed_mask=None, num_gaussians=640, steps=180, seed=42, **kw)
            torch.cuda.synchronize()
            rt = time.time() - t0
            vr = torch.cuda.max_memory_allocated() / 1024 ** 3
            r = {"runtime_s": rt, "peak_vram_GB": vr, **_eval_cbct(kp_f, kp_m, d_a, sp, body_f)}
            r["disp_align"] = _eval_disp_stats(kp_f, kp_m, d_a, sp)
            cur[aname] = r
            log(f"{tag} {aname}: TRE={r['TRE_mean_mm']:.3f} med={r['TRE_median_mm']:.2f} NDV={r['NDV_pct']:.4f} SDJ={r['SDlogJ']:.4f} minJ={r['min_detJ']:.3f} cos={r['disp_align']['cosine_align']:.3f} VRAM={vr:.2f}G {rt:.1f}s")
            del d_a
            torch.cuda.empty_cache()

        data["per_pair"][tag] = cur
        OUT.write_text(json.dumps(data, indent=2))
        log(f"[CHECKPOINT] {tag} saved")

    OUT.write_text(json.dumps(data, indent=2))
    log("[DONE]", str(OUT))


if __name__ == "__main__":
    main()
