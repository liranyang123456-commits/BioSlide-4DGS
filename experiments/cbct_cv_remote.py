"""Patient-wise cross-validation on ThoraxCBCT: all 11 patients with public keypoints, 22 pairs.

fold A: test 0000-0002 (the evaluation of the paper), training 0003-0010, existing networks
fold B: test 0003-0006, training 0000-0002 and 0007-0010
fold C: test 0007-0010, training 0000-0006
No setting is changed: network sizes, losses, learning rates, epochs, solver parameters and seeds are those of fold A. The
patients of folds B and C were not looked at when the settings were fixed.

Usage: cbct_cv_remote.py prior|ours|free|gdir|nets|ug [folds, e.g. BC] [architectures]
fold "A*" repeats fold A with a retrained second pair of prior networks (check of the training recipe)
"""
import inspect, json, os, sys, time
from pathlib import Path
import numpy as np, torch
R = Path("/path/to/bioslide_workspace"); sys.path[:0] = [str(R / "src"), str(R / "tools_official")]
STAGE = sys.argv[1]; FOLDS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["B", "C"]
OUT = R / "results_official" / f"cbct_cv_{STAGE}.json"; CK = R / "checkpoints_cv"
TB = R / "data/thoraxcbct/unpacked/ThoraxCBCT"
TEST = {"A": range(0, 3), "A*": range(0, 3), "B": range(3, 7), "C": range(7, 11)}
from metrics_l2r import compute_regularity_metrics, compute_tre_mm  # noqa: E402
from train_bioslide import extract_body_and_lung_masks, load_nifti_zyx, normalize_ct  # noqa: E402
say = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
res = json.loads(OUT.read_text()) if OUT.exists() else {}


def wait(need):
    while torch.cuda.mem_get_info()[0] / 1024 ** 3 < need: time.sleep(10)


def guard(f, *a, need=5.0, **k):
    for _ in range(300):
        wait(need)
        try: return f(*a, **k)
        except torch.cuda.OutOfMemoryError: torch.cuda.empty_cache(); time.sleep(30)
    raise SystemExit("no memory")


def pairs(subjects):
    return [(f"{s:04d}", m, k) for s in subjects for m, k in (("0001", "keypoints01Tr"), ("0002", "keypoints02Tr"))]


def load(sid, mod, kd):
    f_v, sp, fa = load_nifti_zyx(TB / "imagesTr" / f"ThoraxCBCT_{sid}_{mod}.nii.gz"); m_v, _, ma = load_nifti_zyx(TB / "imagesTr" / f"ThoraxCBCT_{sid}_0000.nii.gz")
    kf, km = (np.loadtxt(str(TB / kd / f"ThoraxCBCT_{sid}_{q}.csv"), delimiter=",")[:, ::-1].copy() for q in (mod, "0000"))
    return f_v, m_v, sp, fa, ma, kf, km


def training(fold):
    out = []
    for sid, mod, kd in pairs([s for s in range(11) if s not in TEST[fold]]):
        f_v, m_v, _, _, _, kf, km = load(sid, mod, kd); out.append((f_v, m_v, kf.astype(np.float32), km.astype(np.float32)))
    return out


def put(tag, name, d, rt, kf, km, sp, body, vr=0.0):
    r = {"runtime_s": float(rt), "peak_vram_GB": float(vr), **compute_tre_mm(kf, km, d, sp), **compute_regularity_metrics(d, sp, lung_mask=body)}
    res.setdefault(tag, {})[name] = r; OUT.write_text(json.dumps(res, indent=1)); say(tag, name, f"TRE {r['TRE_mean_mm']:.3f} med {r['TRE_median_mm']:.2f} NDV {r['NDV_pct']:.5f} minJ {r['min_detJ']:.3f} {rt:.0f}s {vr:.1f}G"); torch.cuda.empty_cache()


def ckdir(fold):
    return CK / fold.replace("*", "rep")


if STAGE == "prior":
    import baselines_m2 as B
    src = inspect.getsource(B.train_or_load_cbct_prior_disjoint)
    sub = [("def train_or_load_cbct_prior_disjoint", "def train_plain"), ("in_ch=30", "in_ch=28"), ("in_single_ch=15", "in_single_ch=14"), (", fl_w=flw_g, ml_w=mlw_g", ""),
           (", augment=True, lung_w=flw_g", ", augment=True"), (", augment=True, lung_w=mlw_g", ", augment=True"),
           ('"cbct_CrossModalMINDPrior3D_v3.pt"', '"cbct_CrossModalMINDPrior3D.pt"'), ('"cbct_CrossModalPyramidPrior3D_v3.pt"', '"cbct_CrossModalPyramidPrior3D_v2.pt"')]
    for a, b in sub:
        assert a in src, a; src = src.replace(a, b)
    src = src.split("    base_g, base_p = None, None")[0] + "    return None\n"; exec(compile(src, "plain", "exec"), B.__dict__)   # same recipe, networks without the lung-mask input
    for fold in FOLDS:
        d = ckdir(fold); d.mkdir(parents=True, exist_ok=True); p = d / "cbct_CrossModalMINDPrior3D_v3.pt"
        if fold == "A*":
            for n in ("cbct_CrossModalMINDPrior3D_v3.pt", "cbct_CrossModalPyramidPrior3D_v3.pt"):
                if not (d / n).exists(): os.symlink(R / "checkpoints" / n, d / n)
        if len(list(d.glob("*Prior3D*.pt"))) == 4: continue
        tr = training(fold); say(fold, len(tr), "training pairs"); t = time.time(); guard(B.train_plain, tr, ckpt_path=p, epochs=75, seed=42, need=6.0); say(fold, "pair without mask input", round(time.time() - t), "s"); torch.cuda.empty_cache()
        t = time.time(); guard(B.train_or_load_cbct_prior_disjoint, tr, ckpt_path=p, epochs=75, seed=42, need=6.0); say(fold, "pair with mask input", round(time.time() - t), "s"); del tr; torch.cuda.empty_cache()
elif STAGE == "nets":
    from baselines_m2 import infer_deep_baseline_pair, train_deep_baseline_disjoint
    LR = {"VoxelMorph": 4e-4, "LapIRN": 1e-4, "TransMorph": 1e-4, "CorrMLP": 1e-4}
    for arch in sys.argv[3].split(","):
        for fold in FOLDS:
            todo = [p for p in pairs(TEST[fold]) if arch not in res.get(f"{fold}|ThoraxCBCT_{p[0]}_{p[1][-2:]}", {})]
            if not todo: continue
            d = ckdir(fold); d.mkdir(parents=True, exist_ok=True); tr = training(fold) if not (d / f"cbct_{arch}.pt").exists() else []; t = time.time(); n_ep = max(1, 6000 // max(len(tr), 1))
            net = guard(train_deep_baseline_disjoint, arch, [(f, m, None) for f, m, _, _ in tr], is_cross_modal=True, epochs=n_ep, lr=LR[arch], reg_weight=0.8, ckpt_path=d / f"cbct_{arch}.pt", seed=42, train_keypoints=[(a, b) for _, _, a, b in tr], need=6.5)
            say(fold, arch, "trained", n_ep * len(tr), "iterations", round(time.time() - t), "s"); del tr
            for sid, mod, kd in todo:
                f_v, m_v, sp, fa, ma, kf, km = load(sid, mod, kd); body, _ = extract_body_and_lung_masks(f_v, *normalize_ct(f_v)); d_, st = guard(infer_deep_baseline_pair, arch, net, f_v, m_v, sp); put(f"{fold}|ThoraxCBCT_{sid}_{mod[-2:]}", arch, d_, st["runtime_s"], kf, km, sp, body)
            del net; torch.cuda.empty_cache()
else:
    if STAGE == "ours": from cbct_6pair_ablations_remote import _load_cbct_prior_readonly; from train_bioslide import register_pair_bioslide
    elif STAGE == "free": import nlst_val_eval_remote as NE; NE.CA_CFG = dict(lambda_weight=0.75, grid_sp=6, disp_hw=4, selected_niter=40, selected_smooth=5)
    elif STAGE == "gdir": import nlst_val_eval_remote as G
    elif STAGE == "ug": import itk; from unigradicon_eval_remote import load_net, run_pair
    UG = (("uniGradICON_noIO", "uniGradICON", "lncc", None), ("multiGradICON_noIO", "multiGradICON", "lncc2", None), ("uniGradICON_IO50", "uniGradICON", "lncc", 50), ("multiGradICON_IO50", "multiGradICON", "lncc2", 50))
    for cfg in (UG if STAGE == "ug" else (None,)):
        net = None
        for fold in FOLDS:
            prior = None
            for sid, mod, kd in pairs(TEST[fold]):
                tag = f"{fold}|ThoraxCBCT_{sid}_{mod[-2:]}"; have = res.get(tag, {})
                want = {"ours": ["BioSlide", "BioSlide_noprior"] if fold != "A*" else ["BioSlide"], "free": ["Identity", "convexAdam_raw", "convexAdam_lung"], "gdir": ["GaussianDIR"], "ug": [cfg[0]] if cfg else []}[STAGE]
                if all(w in have for w in want): continue
                f_v, m_v, sp, fa, ma, kf, km = load(sid, mod, kd); body, lung = extract_body_and_lung_masks(f_v, *normalize_ct(f_v)); torch.cuda.reset_peak_memory_stats()
                if STAGE == "ours":
                    assert min(f_v.min(), m_v.min()) < -1150, "not the CBCT branch"
                    prior = prior or _load_cbct_prior_readonly(ckdir(fold), torch.device("cuda")); assert prior.base_global_net is not None
                    for w, net_ in zip(want, (prior, None)):
                        if w not in have: d, st = guard(register_pair_bioslide, f_v, m_v, sp, fixed_mask=None, num_gaussians=640, steps=180, seed=42, cbct_prior_net=net_, need=6.0); put(tag, w, d, st["runtime_s"], kf, km, sp, body, torch.cuda.max_memory_allocated() / 1024 ** 3)
                elif STAGE == "free":
                    lm = extract_body_and_lung_masks(m_v, *normalize_ct(m_v))[1]; put(tag, "Identity", np.zeros((3,) + f_v.shape, np.float32), 0, kf, km, sp, body)
                    d, dt, vr = guard(NE.run_convexadam, f_v, m_v, sp, fa, ma); put(tag, "convexAdam_raw", d, dt, kf, km, sp, body, vr)
                    d, dt, vr = guard(NE.run_convexadam, f_v, m_v, sp, fa, ma, lung, lm, use_mask=True); put(tag, "convexAdam_lung", d, dt, kf, km, sp, body, vr)
                elif STAGE == "gdir":
                    d, dt, vr = guard(G.run_gdir, f_v, m_v, sp, body); put(tag, "GaussianDIR", d, dt, kf, km, sp, body, vr)
                else:
                    net = net or load_net(cfg[1], cfg[2]); fi, mi = (itk.imread(str(TB / "imagesTr" / f"ThoraxCBCT_{sid}_{q}.nii.gz")) for q in (mod, "0000"))
                    d, rt, vr = guard(run_pair, net, fi, mi, sp, cfg[3], need=6.0 if cfg[3] else 3.5); put(tag, cfg[0], d, rt, kf, km, sp, body, vr)
        del net; torch.cuda.empty_cache()
say("CV_DONE", STAGE, FOLDS)
