"""BioSlide-4DGS with automatic lung masks for BOTH images, LungCT (n=3) and NLST-val (n=10).

In the main experiments the fixed-image mask of LungCT and NLST is the one distributed with the data. Here it is replaced
by the output of the automatic extractor that is always used for the moving image. Solver, settings and seed are unchanged.
All metrics are computed with the reference fixed-image mask, as in the main experiments.
"""
import json, os, sys, time
from pathlib import Path
import numpy as np, torch
ROOT = Path("/path/to/bioslide_workspace")
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tools_official"))
import nlst_val_eval_remote as NE            # noqa: E402
import bioslide_lungct_lowvram as LV         # noqa: E402
OUT = ROOT / "results_official" / "bioslide_automask.json"
MIN_FREE = float(os.environ.get("MIN_FREE_GB", "6.5"))


def lungct(c):
    import nibabel as nib
    g = ROOT / "repos/L2R_eval/ground-truth"; t = f"LungCT_{c:04d}"
    rd = lambda d, s: NE.load_nifti_zyx(g / d / f"{t}_{s}.nii.gz")
    f_v, sp, _ = rd("imagesTr", "0000"); m_v = rd("imagesTr", "0001")[0]; f_m = (rd("masksTr", "0000")[0] > .5).astype(np.float32)
    mm = np.asarray(nib.load(str(ROOT / f"data/lungct/train/training/lungMasks/case_{c:03d}_insp.nii.gz")).get_fdata())[::-1, ::-1, :]
    mm = np.transpose((mm > .5).astype(np.float32), (2, 1, 0)).copy()
    pt = lambda d, s: np.loadtxt(str(g / d / f"{t}_{s}.csv"), delimiter=",")[:, ::-1].copy()
    return t, f_v, m_v, sp, f_m, mm, pt("keypointsTr", "0000"), pt("keypointsTr", "0001"), pt("landmarksTr", "0000"), pt("landmarksTr", "0001")


def main():
    data = json.loads(OUT.read_text()) if OUT.exists() else {}
    jobs = [("lungct", i) for i in (1, 2, 3)] + [("nlst", i) for i in range(101, 111)]
    for kind, i in jobs:
        tag = f"NLST_{i:04d}" if kind == "nlst" else f"LungCT_{i:04d}"
        if tag in data:
            continue
        if kind == "nlst":
            _, f_v, m_v, sp, _, _, f_m, mm, kf, km = NE.load_case(i); lf = lm = None
        else:
            _, f_v, m_v, sp, f_m, mm, kf, km, lf, lm = lungct(i)
        f_auto = LV.extract_unsupervised_lung_mask_ct(f_v).astype(np.float32); d2 = float(2 * (f_auto * (f_m > .5)).sum() / (f_auto.sum() + (f_m > .5).sum()))
        for att in range(60):
            while torch.cuda.mem_get_info()[0] / 1024 ** 3 < MIN_FREE:
                time.sleep(60)
            try:
                torch.cuda.reset_peak_memory_stats()
                d, st = LV.register_lungct_validated_lowvram(f_v, m_v, sp, f_auto, seed=42); break
            except torch.cuda.OutOfMemoryError:
                print("OOM", tag, att, flush=True)
            torch.cuda.empty_cache(); time.sleep(90)
        else:
            raise SystemExit(f"gave up on {tag}")
        r = NE.eval_case(f_m, mm, kf, km, sp, d, st["runtime_s"], torch.cuda.max_memory_allocated() / 1024 ** 3)
        if lf is not None:
            r["TRE_lm_mm"] = NE.compute_tre_mm(lf, lm, d, sp)["TRE_mean_mm"]
        r["fixed_auto_vs_ref_dice"] = d2; data[tag] = r; OUT.write_text(json.dumps(data, indent=1))
        print(time.strftime("%H:%M:%S"), f"[DONE] {tag} both masks automatic, fixed Dice {d2:.4f}: KP={r['TRE_kp_mm']:.3f} LM={r.get('TRE_lm_mm', float('nan')):.3f} Dice={r['ValidZ_Dice']:.4f} NDV={r['NDV_pct']:.4f} minJ={r['min_detJ']:.3f} {r['runtime_s']:.0f}s", flush=True)
        del d; torch.cuda.empty_cache()
    print("ALL_AUTOMASK_DONE", flush=True)


if __name__ == "__main__":
    main()
