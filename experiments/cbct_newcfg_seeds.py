"""Seed variability, runtime and whole-image folding of the adopted CBCT configuration
(learned prior + final diffeomorphic polish, no Gaussian refinement; selected on fold-A dev pairs, cbct_devscan_A.json).

Runs fold A (6 pairs, main-split prior) and folds B, C (16 pairs, fold priors), seeds 42,1,2,3,4.
Same metric functions as seeds_remote.py. Output: results_official/seeds_cbct_newcfg.json, key "<fold>|<case>|s<seed>".
"""
import inspect, json, sys, time
from pathlib import Path
import numpy as np, torch

R = Path("/path/to/bioslide_workspace"); sys.path[:0] = [str(R / "src"), str(R / "tools_official")]
import train_bioslide as TB
import cbct_cv_remote_lib as CV
from cbct_6pair_ablations_remote import _load_cbct_prior_readonly
from metrics_l2r import compute_regularity_metrics, compute_tre_mm
from train_bioslide import extract_body_and_lung_masks, normalize_ct

SEEDS = [int(s) for s in (sys.argv[1] if len(sys.argv) > 1 else "42,1,2,3,4").split(",")]
OUT = R / "results_official/seeds_cbct_newcfg.json"; res = json.loads(OUT.read_text()) if OUT.exists() else {}
TEST = {"A": range(0, 3), "B": range(3, 7), "C": range(7, 11)}
CK = {"A": R / "checkpoints", "B": R / "checkpoints_cv/B", "C": R / "checkpoints_cv/C"}
say = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)


def sub1(s, a, b):
    assert s.count(a) == 1, (a, s.count(a)); return s.replace(a, b)


s = inspect.getsource(TB.register_pair_bioslide)
s = sub1(s, "            u_tgt_g = F.interpolate(u_tgt_2, size=(Zg, Yg, Xg)",
         "            if prior_polish:\n"
         "                _p = F.interpolate(u_tgt_2, size=(Z, Y, X), mode='trilinear', align_corners=True)[0].detach().cpu().numpy()\n"
         "                _dmm = (_p * L_half.cpu().numpy().reshape(3, 1, 1, 1)).astype(np.float32)\n"
         "                _dmm = enforce_exact_1x_diffeomorphic_polish(_dmm, spacing_zyx, mask_np=body_f, min_det_target=0.14)\n"
         "                return _dmm, {'runtime_s': float(time.time() - t0)}\n"
         "            u_tgt_g = F.interpolate(u_tgt_2, size=(Zg, Yg, Xg)")
s = sub1(s, "    device: str = \"cuda\",\n) ->", "    device: str = \"cuda\",\n    prior_polish: bool = False,\n) ->")
exec(compile(s, "register_pair_newcfg", "exec"), TB.__dict__)


def guard(f, *a, need=6.0, **k):
    for _ in range(300):
        while torch.cuda.mem_get_info()[0] / 1024 ** 3 < need: time.sleep(10)
        try:
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t = time.time(); out = f(*a, **k); torch.cuda.synchronize()
            return out, time.time() - t, torch.cuda.max_memory_allocated() / 1024 ** 3
        except torch.cuda.OutOfMemoryError: torch.cuda.empty_cache(); time.sleep(30)
    raise SystemExit("no memory")


def whole(d, sp, body):
    a = compute_regularity_metrics(d, sp, lung_mask=np.ones(d.shape[1:], np.float32)); b = compute_regularity_metrics(d, sp, lung_mask=body.astype(np.float32))
    return dict(NDV_all_pct=a["NDV_pct"], min_detJ_all=a["min_detJ"], NDV_body_pct=b["NDV_pct"], min_detJ_body=b["min_detJ"])


for fold in ("A", "B", "C"):
    prior = _load_cbct_prior_readonly(CK[fold], torch.device("cuda")); assert prior.base_global_net is not None
    for sid, mod, kd in CV.pairs(TEST[fold]):
        tag = f"{fold}|ThoraxCBCT_{sid}_{mod[-2:]}"; data = None
        for sd in SEEDS:
            key = f"{tag}|s{sd}"
            if key in res: continue
            if data is None:
                f_v, m_v, sp, fa, ma, kf, km = CV.load(sid, mod, kd); body = extract_body_and_lung_masks(f_v, *normalize_ct(f_v))[0]; data = 1
            assert min(f_v.min(), m_v.min()) < -1150, "not the CBCT branch"
            (d, st), wall, vr = guard(TB.register_pair_bioslide, f_v, m_v, sp, fixed_mask=None, num_gaussians=640, steps=180, seed=sd, cbct_prior_net=prior, prior_polish=True)
            r = dict(runtime_s=float(st["runtime_s"]), wall_s=float(wall), peak_vram_GB=float(vr), **compute_tre_mm(kf, km, d, sp), **compute_regularity_metrics(d, sp, lung_mask=body), **whole(d, sp, body))
            res[key] = r; OUT.write_text(json.dumps(res, indent=1))
            say(key, f"TRE {r['TRE_mean_mm']:.4f} NDVbody {r['NDV_body_pct']:.5f} NDVall {r['NDV_all_pct']:.5f} rt {r['runtime_s']:.1f}s wall {wall:.1f}s {vr:.2f}G")
            del d; torch.cuda.empty_cache()
    del prior; torch.cuda.empty_cache()
say("NEWCFG_SEEDS_DONE", SEEDS)
