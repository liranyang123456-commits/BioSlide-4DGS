"""Seed variability of BioSlide-4DGS (reviewer R3 M7), with whole-image folding (R2 M7) and dedicated-GPU timing (R3 M8).

Settings, solver and masks are those of the main experiments; only the seed changes. Seed 42 is the seed of the paper.
  ldq    : Lung-DIR-QA, 30 pairs, same automatic masks as ldq_eval_remote.py (seed 42 is in ldq_core.json, rerun here as a check)
  nlst   : NLST-val, 10 pairs, reference mask of the fixed image, corrected automatic mask of the moving image (lung_mask_truncation)
  lungct : LungCT, 3 pairs, same masks as the main experiment
  cbct   : ThoraxCBCT fold A, 6 pairs, prior of the main experiment fixed (solver seed only)
Usage: seeds_remote.py ldq|nlst|lungct|cbct 42,1,2,3,4      Output: results_official/seeds_<stage>.json, key "<case>|s<seed>"
"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
R = Path("/path/to/bioslide_workspace"); T_ = R / "tools_official"; sys.path[:0] = [str(R / "src"), str(T_)]
from metrics_l2r import compute_regularity_metrics, compute_tre_mm  # noqa: E402
STAGE = sys.argv[1]; SEEDS = [int(s) for s in sys.argv[2].split(",")]
OUT = R / f"results_official/seeds_{STAGE}.json"; res = json.loads(OUT.read_text()) if OUT.exists() else {}
say = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)


def guard(f, *a, need=6.0, **k):
    for _ in range(300):
        while torch.cuda.mem_get_info()[0] / 1024 ** 3 < need: time.sleep(10)
        try:
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t = time.time(); out = f(*a, **k); torch.cuda.synchronize()
            return out, time.time() - t, torch.cuda.max_memory_allocated() / 1024 ** 3
        except torch.cuda.OutOfMemoryError: torch.cuda.empty_cache(); time.sleep(30)
    raise SystemExit("no memory")


def whole(d, sp, body):
    """folding over the whole image and inside the body, not only in the lung"""
    a = compute_regularity_metrics(d, sp, lung_mask=np.ones(d.shape[1:], np.float32)); b = compute_regularity_metrics(d, sp, lung_mask=body.astype(np.float32))
    return dict(NDV_all_pct=a["NDV_pct"], min_detJ_all=a["min_detJ"], NDV_body_pct=b["NDV_pct"], min_detJ_body=b["min_detJ"])


def save(key, r):
    res[key] = r; OUT.write_text(json.dumps(res, indent=1))
    say(key, " ".join(f"{k} {v:.4f}" for k, v in r.items() if isinstance(v, float) and ("TRE" in k or "NDV" in k or k in ("runtime_s", "peak_vram_GB"))))
    torch.cuda.empty_cache()


import bioslide_lungct_lowvram as LV  # noqa: E402
from train_bioslide import extract_body_and_lung_masks, normalize_ct  # noqa: E402
if STAGE == "ldq":
    import ldq_eval_remote_lib as Q   # load() and evaluate() of ldq_eval_remote.py without running it
    for p in sorted((R / "data/lung_dir_qa").glob("case*.npz")):
        c = None
        for s in SEEDS:
            key = f"{p.stem}|s{s}"
            if key in res: continue
            c = c or Q.load(p); sp = tuple(float(x) for x in c["sp"]); LV.extract_unsupervised_lung_mask_ct = lambda v, _m=c["mm"]: _m.copy()
            (d, st), wall, vr = guard(LV.register_lungct_validated_lowvram, c["f"], c["m"], sp, c["fm"], seed=s)
            r = Q.metrics(c, d); body = extract_body_and_lung_masks(c["f"], *normalize_ct(c["f"]))[0]
            save(key, dict(runtime_s=float(st["runtime_s"]), wall_s=float(wall), peak_vram_GB=float(vr), **r, **whole(d, sp, body)))
elif STAGE in ("nlst", "lungct"):
    import nlst_val_eval_remote as NE
    from lung_mask_truncation import lung_mask_ct
    if STAGE == "nlst":
        LV.extract_unsupervised_lung_mask_ct = lung_mask_ct; cases = [(f"NLST_{i:04d}", i) for i in range(101, 111)]
    else:
        import bioslide_automask_remote as BA; cases = [(f"LungCT_{i:04d}", i) for i in (1, 2, 3)]
    for tag, i in cases:
        data = None
        for s in SEEDS:
            key = f"{tag}|s{s}"
            if key in res: continue
            if data is None:
                if STAGE == "nlst": _, f_v, m_v, sp, _, _, f_m, mm, kf, km = NE.load_case(i); lf = lm = None
                else: _, f_v, m_v, sp, f_m, mm, kf, km, lf, lm = BA.lungct(i)
                data = 1; body = extract_body_and_lung_masks(f_v, *normalize_ct(f_v))[0]
            (d, st), wall, vr = guard(LV.register_lungct_validated_lowvram, f_v, m_v, sp, f_m, seed=s)
            r = NE.eval_case(f_m, mm, kf, km, sp, d, st["runtime_s"], vr)
            if lf is not None: r["TRE_lm_mm"] = NE.compute_tre_mm(lf, lm, d, sp)["TRE_mean_mm"]
            r = {k: v for k, v in r.items() if not k.startswith("ROI_")}    # ROI_* fields are not valid (README)
            save(key, dict(wall_s=float(wall), **r, **whole(d, sp, body)))
            del d
elif STAGE == "cbct":
    from cbct_6pair_ablations_remote import _load_cbct_prior_readonly
    from train_bioslide import register_pair_bioslide
    import cbct_cv_remote_lib as CV
    prior = _load_cbct_prior_readonly(R / "checkpoints", torch.device("cuda")); assert prior.base_global_net is not None
    for sid, mod, kd in CV.pairs(range(0, 3)):
        tag = f"ThoraxCBCT_{sid}_{mod[-2:]}"; data = None
        for s in SEEDS:
            key = f"{tag}|s{s}"
            if key in res: continue
            if data is None:
                f_v, m_v, sp, fa, ma, kf, km = CV.load(sid, mod, kd); body = extract_body_and_lung_masks(f_v, *normalize_ct(f_v))[0]; data = 1
            assert min(f_v.min(), m_v.min()) < -1150, "not the CBCT branch"
            (d, st), wall, vr = guard(register_pair_bioslide, f_v, m_v, sp, fixed_mask=None, num_gaussians=640, steps=180, seed=s, cbct_prior_net=prior)
            save(key, dict(runtime_s=float(st["runtime_s"]), wall_s=float(wall), peak_vram_GB=float(vr), **compute_tre_mm(kf, km, d, sp), **compute_regularity_metrics(d, sp, lung_mask=body), **whole(d, sp, body)))
say("SEEDS_DONE", STAGE, SEEDS)
