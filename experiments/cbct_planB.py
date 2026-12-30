"""Plan B: retrain the CBCT dual-scale prior with a wider craniocaudal relative-shift augmentation.

Rationale fixed on fold-A dev data only: dev pair 0002_01 has a mean keypoint CC displacement of 7.5 mm,
just outside the current relative-shift augmentation (+-0.048 normalised = +-7.2 mm over 300 mm).
Variant "wide": dtm_z range +-0.048 -> +-0.10 (+-15 mm). Variant "ctrl": unchanged recipe, retrained,
to separate retraining noise from the augmentation effect. Same recipe/seed/epochs as cbct_cv_remote.py.

Pre-registered decision (fold A dev pairs only, refinement config = devscan winner):
  adopt "wide" iff mean dev TRE(wide) < mean dev TRE(ctrl) and body NDV == 0 on all 6 dev pairs.
Then B/C: retrain fold priors with the adopted recipe (or reuse existing B/C priors if not adopted)
and run once with the devscan-winner refinement. Nothing is tuned on B/C.

Usage: cbct_planB.py train <variant> <fold>   |   cbct_planB.py eval <variant> <fold>
variant "orig" in eval = existing priors (checkpoints/ for A, checkpoints_cv/<fold> for B, C)
Writes checkpoints_dev/<variant>_<fold>/ and results_official/cbct_planB.json
"""
import inspect, json, sys, time
from pathlib import Path
import numpy as np, torch

R = Path("/path/to/bioslide_workspace"); sys.path[:0] = [str(R / "src"), str(R / "tools_official")]
import baselines_m2 as B
import train_bioslide as TB
from cbct_cv_remote_lib import load, pairs
from metrics_l2r import compute_regularity_metrics, compute_tre_mm
from train_bioslide import extract_body_and_lung_masks, normalize_ct

STAGE, VAR, FOLD = sys.argv[1], sys.argv[2], sys.argv[3]
TEST = {"A": range(0, 3), "B": range(3, 7), "C": range(7, 11)}
OUT = R / "results_official" / "cbct_planB.json"
say = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)


def sub1(s, a, b):
    assert s.count(a) == 1, (a, s.count(a)); return s.replace(a, b)


def ckdir(var, fold):
    if var == "orig":
        return R / "checkpoints" if fold == "A" else R / "checkpoints_cv" / fold
    return R / "checkpoints_dev" / f"{var}_{fold}"


def wait(need):
    while torch.cuda.mem_get_info()[0] / 1024 ** 3 < need: time.sleep(10)


def guard(f, *a, need=6.0, **k):
    for _ in range(300):
        wait(need)
        try: return f(*a, **k)
        except torch.cuda.OutOfMemoryError: torch.cuda.empty_cache(); time.sleep(30)
    raise SystemExit("no memory")


if STAGE == "train":
    assert VAR in ("wide", "ctrl")
    if VAR == "wide":
        a = inspect.getsource(B._apply_3d_spatial_aug_pair)
        a = sub1(a, "float(np.random.uniform(-0.048, 0.048))", "float(np.random.uniform(-0.10, 0.10))")
        exec(compile(a, "aug_wide", "exec"), B.__dict__)
    src = inspect.getsource(B.train_or_load_cbct_prior_disjoint)   # identical substitutions to cbct_cv_remote.py "prior"
    for x, y in [("def train_or_load_cbct_prior_disjoint", "def train_plain"), ("in_ch=30", "in_ch=28"), ("in_single_ch=15", "in_single_ch=14"), (", fl_w=flw_g, ml_w=mlw_g", ""),
                 (", augment=True, lung_w=flw_g", ", augment=True"), (", augment=True, lung_w=mlw_g", ", augment=True"),
                 ('"cbct_CrossModalMINDPrior3D_v3.pt"', '"cbct_CrossModalMINDPrior3D.pt"'), ('"cbct_CrossModalPyramidPrior3D_v3.pt"', '"cbct_CrossModalPyramidPrior3D_v2.pt"')]:
        assert x in src, x; src = src.replace(x, y)
    src = src.split("    base_g, base_p = None, None")[0] + "    return None\n"; exec(compile(src, "plain", "exec"), B.__dict__)
    d = ckdir(VAR, FOLD); d.mkdir(parents=True, exist_ok=True); p = d / "cbct_CrossModalMINDPrior3D_v3.pt"
    if len(list(d.glob("*Prior3D*.pt"))) < 4:
        tr = []
        for sid, mod, kd in pairs([s for s in range(11) if s not in TEST[FOLD]]):
            f_v, m_v, _, _, _, kf, km = load(sid, mod, kd); tr.append((f_v, m_v, kf.astype(np.float32), km.astype(np.float32)))
        say(VAR, FOLD, len(tr), "training pairs")
        t = time.time(); guard(B.train_plain, tr, ckpt_path=p, epochs=75, seed=42); say(VAR, FOLD, "pair without mask input", round(time.time() - t), "s"); torch.cuda.empty_cache()
        t = time.time(); guard(B.train_or_load_cbct_prior_disjoint, tr, ckpt_path=p, epochs=75, seed=42); say(VAR, FOLD, "pair with mask input", round(time.time() - t), "s")
    say("TRAIN_DONE", VAR, FOLD, sorted(x.name for x in d.glob("*.pt")))

elif STAGE == "eval":
    from cbct_6pair_ablations_remote import _load_cbct_prior_readonly
    dev = json.loads((R / "results_official" / "cbct_devscan_A.json").read_text())
    cfg, win = dev["winner_cfg"], dev["winner"]
    TB.CFG = {}
    s = inspect.getsource(TB.register_pair_bioslide)
    s = sub1(s, "w_mind_eff = 0.14", "w_mind_eff = CFG.get('w_mind_eff', 0.14)")
    s = sub1(s, "teth_w = 420.0", "teth_w = CFG.get('teth_w', 420.0)")
    s = sub1(s, "            u_tgt_g = F.interpolate(u_tgt_2, size=(Zg, Yg, Xg)",
             "            if CFG.get('prior_polish'):\n"
             "                _p = F.interpolate(u_tgt_2, size=(Z, Y, X), mode='trilinear', align_corners=True)[0].detach().cpu().numpy()\n"
             "                _dmm = (_p * L_half.cpu().numpy().reshape(3, 1, 1, 1)).astype(np.float32)\n"
             "                _dmm = enforce_exact_1x_diffeomorphic_polish(_dmm, spacing_zyx, mask_np=body_f, min_det_target=0.14)\n"
             "                return _dmm, {'runtime_s': float(time.time() - t0)}\n"
             "            u_tgt_g = F.interpolate(u_tgt_2, size=(Zg, Yg, Xg)")
    exec(compile(s, "register_pair_patched", "exec"), TB.__dict__)
    TB.CFG.update(cfg)
    prior = _load_cbct_prior_readonly(ckdir(VAR, FOLD), torch.device("cuda")); assert prior.base_global_net is not None
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    name = f"{VAR}+{win}"
    for sid, mod, kd in pairs(TEST[FOLD]):
        tag = f"{FOLD}|ThoraxCBCT_{sid}_{mod[-2:]}"
        if name in res.get(tag, {}): continue
        f_v, m_v, sp, _, _, kf, km = load(sid, mod, kd); body, _ = extract_body_and_lung_masks(f_v, *normalize_ct(f_v))
        assert min(f_v.min(), m_v.min()) < -1150
        t = time.time(); d, _ = guard(TB.register_pair_bioslide, f_v, m_v, sp, fixed_mask=None, num_gaussians=640, steps=180, seed=42, cbct_prior_net=prior)
        r = {**compute_tre_mm(kf, km, d, sp), **compute_regularity_metrics(d, sp, lung_mask=body), "runtime_s": time.time() - t, "refine_cfg": cfg}
        res = json.loads(OUT.read_text()) if OUT.exists() else {}
        res.setdefault(tag, {})[name] = r; OUT.write_text(json.dumps(res, indent=1))
        say(tag, name, f"TRE {r['TRE_mean_mm']:.3f} med {r['TRE_median_mm']:.2f} p90 {r['TRE_p90_mm']:.2f} NDV {r['NDV_pct']:.5f} minJ {r['min_detJ']:.3f}")
        del d; torch.cuda.empty_cache()
    say("EVAL_DONE", name, FOLD)
