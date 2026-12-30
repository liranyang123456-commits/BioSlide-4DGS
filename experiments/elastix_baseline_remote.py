"""Conventional B-spline registration with Elastix (SimpleITK 2.6.0), as asked by reviewers R1 M2 and R2 M9. CPU only.

Configuration fixed before the first run and not tuned on any evaluation case:
  B-spline transform, 4 resolutions (image pyramid 8/4/2/1, grid 8/4/2/1 x final grid), final grid spacing 8 mm,
  metric AdvancedNormalizedCorrelation (CT to CT) plus TransformBendingEnergyPenalty (weight 0.05),
  ASGD optimizer 500 iterations per resolution, 5000 random samples per iteration, intensities clipped to [-1000, 200] HU, seed 42.
Variants:
  Elastix_raw  : no mask
  Elastix_mask : fixed-image lung mask as the elastix fixed mask (the same fixed mask that BioSlide-4DGS receives); samples only in the lung,
                 the usual way to let the lung move independently of the chest wall with one B-spline field
Usage: elastix_baseline_remote.py ldq|nlst|lungct [threads]     Output: results_official/elastix_<stage>.json
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
R = Path("/path/to/bioslide_workspace"); T_ = R / "tools_official"; sys.path[:0] = [str(R / "src"), str(T_)]
import SimpleITK as sitk  # noqa: E402
from metrics_l2r import compute_regularity_metrics  # noqa: E402
STAGE = sys.argv[1]; NT = int(sys.argv[2]) if len(sys.argv) > 2 else 16
OUT = R / f"results_official/elastix_{STAGE}.json"; res = json.loads(OUT.read_text()) if OUT.exists() else {}
say = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(NT)


def pmap():
    p = sitk.GetDefaultParameterMap("bspline", 4, 8.0)
    kv = ({"Metric": ["AdvancedNormalizedCorrelation", "TransformBendingEnergyPenalty"], "Metric0Weight": ["1.0"], "Metric1Weight": ["0.05"],
              "Registration": ["MultiMetricMultiResolutionRegistration"], "MaximumNumberOfIterations": ["500"], "NumberOfSpatialSamples": ["5000"],
              "ImageSampler": ["RandomCoordinate"], "NewSamplesEveryIteration": ["true"], "RandomSeed": ["42"], "FinalGridSpacingInPhysicalUnits": ["8.0"],
              "GridSpacingSchedule": ["8", "4", "2", "1"], "FixedImagePyramidSchedule": [str(v) for v in (8, 8, 8, 4, 4, 4, 2, 2, 2, 1, 1, 1)],
              "MovingImagePyramidSchedule": [str(v) for v in (8, 8, 8, 4, 4, 4, 2, 2, 2, 1, 1, 1)], "WriteResultImage": ["false"], "ErodeMask": ["false"],
              "MaximumNumberOfSamplingAttempts": ["10"], "AutomaticTransformInitialization": ["false"]})
    for k, v in kv.items(): p[k] = v
    return p


def img(v, sp):
    i = sitk.GetImageFromArray(np.clip(v, -1000, 200).astype(np.float32)); i.SetSpacing((float(sp[2]), float(sp[1]), float(sp[0]))); return i


def register(f, m, sp, fmask=None):
    t = time.time(); e = sitk.ElastixImageFilter(); e.SetNumberOfThreads(NT); e.LogToConsoleOff(); e.LogToFileOff()
    e.SetFixedImage(img(f, sp)); e.SetMovingImage(img(m, sp)); e.SetParameterMap(pmap())
    if fmask is not None:
        k = sitk.GetImageFromArray((fmask > .5).astype(np.uint8)); k.SetSpacing((float(sp[2]), float(sp[1]), float(sp[0]))); e.SetFixedMask(k)
    e.Execute(); tx = sitk.TransformixImageFilter(); tx.LogToConsoleOff(); tx.LogToFileOff()
    tx.SetTransformParameterMap(e.GetTransformParameterMap()); tx.ComputeDeformationFieldOn(); tx.SetMovingImage(img(m, sp)); tx.Execute()
    a = sitk.GetArrayFromImage(tx.GetDeformationField())            # (z, y, x, 3) with components (dx, dy, dz) in mm
    return np.ascontiguousarray(np.stack([a[..., 2], a[..., 1], a[..., 0]]).astype(np.float32)), time.time() - t


def run(tag, f, m, sp, fmask, ev):
    for name, mk in (("Elastix_raw", None), ("Elastix_mask", fmask)):
        if name in res.get(tag, {}): continue
        d, rt = register(f, m, sp, mk); r = ev(d); r["runtime_s"] = float(rt); r["threads"] = NT
        res.setdefault(tag, {})[name] = r; OUT.write_text(json.dumps(res, indent=1))
        say(tag, name, " ".join(f"{k} {v:.4f}" for k, v in r.items() if isinstance(v, float) and ("TRE" in k or "NDV" in k or "Dice" in k or k == "runtime_s")))


if STAGE == "ldqpts":                                    # rerun of ldq that also stores per-landmark errors in ldq_points/ (separate JSON)
    import ldq_eval_remote_lib as Q
    PT = R / "results_official/ldq_points"
    for p in sorted((R / "data/lung_dir_qa").glob("case*.npz")):
        if all(n in res.get(p.stem, {}) and (PT / f"{p.stem}_{n}.npy").exists() for n in ("Elastix_raw", "Elastix_mask")): continue
        c = Q.load(p)
        def ev(d, c=c, stem=p.stem):
            r = Q.metrics(c, d); e = Q.errors(c, d); k = "Elastix_raw" if "Elastix_raw" not in res.get(stem, {}) else "Elastix_mask"
            np.save(PT / f"{stem}_{k}.npy", e.astype(np.float32)); return r
        run(p.stem, c["f"], c["m"], c["sp"], c["fm"], ev)
elif STAGE == "ldq":
    import ldq_eval_remote_lib as Q
    for p in sorted((R / "data/lung_dir_qa").glob("case*.npz")):
        if all(n in res.get(p.stem, {}) for n in ("Elastix_raw", "Elastix_mask")): continue
        c = Q.load(p); run(p.stem, c["f"], c["m"], c["sp"], c["fm"], lambda d, c=c: Q.metrics(c, d))
elif STAGE == "nlst":
    import nlst_val_eval_remote as NE
    for i in range(101, 111):
        tag = f"NLST_{i:04d}"
        if all(n in res.get(tag, {}) for n in ("Elastix_raw", "Elastix_mask")): continue
        _, f_v, m_v, sp, _, _, f_m, mm, kf, km = NE.load_case(i)
        run(tag, f_v, m_v, sp, f_m, lambda d: {k: v for k, v in NE.eval_case(f_m, mm, kf, km, sp, d, 0.0).items() if not k.startswith("ROI_")})
elif STAGE == "lungct":
    import nlst_val_eval_remote as NE, bioslide_automask_remote as BA
    for i in (1, 2, 3):
        tag, f_v, m_v, sp, f_m, mm, kf, km, lf, lm = BA.lungct(i)
        if all(n in res.get(tag, {}) for n in ("Elastix_raw", "Elastix_mask")): continue
        def ev(d):
            r = {k: v for k, v in NE.eval_case(f_m, mm, kf, km, sp, d, 0.0).items() if not k.startswith("ROI_")}; r["TRE_lm_mm"] = NE.compute_tre_mm(lf, lm, d, sp)["TRE_mean_mm"]; return r
        run(tag, f_v, m_v, sp, f_m, ev)
say("ELASTIX_DONE", STAGE)
