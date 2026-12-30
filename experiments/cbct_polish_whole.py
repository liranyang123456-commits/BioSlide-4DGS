"""E3 of protocol_extension_20261229.md. Usage: cbct_polish_whole.py A | BC   Output: results_official/cbct_polish_whole.json"""
import inspect, json, sys, time
from pathlib import Path
import numpy as np, torch
R = Path("/path/to/bioslide_workspace"); sys.path[:0] = [str(R / "src"), str(R / "tools_official")]
import train_bioslide as TB, cbct_cv_remote_lib as CV
from cbct_6pair_ablations_remote import _load_cbct_prior_readonly
from metrics_l2r import compute_regularity_metrics, compute_tre_mm
from train_bioslide import extract_body_and_lung_masks, normalize_ct
FOLDS = {"A": ["A"], "BC": ["B", "C"]}[sys.argv[1]]
TEST = {"A": range(0, 3), "B": range(3, 7), "C": range(7, 11)}; CK = {"A": R / "checkpoints", "B": R / "checkpoints_cv/B", "C": R / "checkpoints_cv/C"}
OUT = R / "results_official/cbct_polish_whole.json"; res = json.loads(OUT.read_text()) if OUT.exists() else {}
say = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
s = inspect.getsource(TB.register_pair_bioslide)
a = "_dmm = enforce_exact_1x_diffeomorphic_polish(_dmm, spacing_zyx, mask_np=body_f, min_det_target=0.14)"
if s.count(a) == 1: s = s.replace(a, "_dmm = enforce_exact_1x_diffeomorphic_polish(_dmm, spacing_zyx, mask_np=np.ones_like(body_f), min_det_target=0.14)")
assert "mask_np=np.ones_like(body_f)" in s
exec(compile(s, "polish_whole", "exec"), TB.__dict__)
for fold in FOLDS:
    prior = _load_cbct_prior_readonly(CK[fold], torch.device("cuda"))
    for sid, mod, kd in CV.pairs(TEST[fold]):
        tag = f"{fold}|ThoraxCBCT_{sid}_{mod[-2:]}"
        if tag in res: continue
        f_v, m_v, sp, _, _, kf, km = CV.load(sid, mod, kd); body = extract_body_and_lung_masks(f_v, *normalize_ct(f_v))[0]
        while torch.cuda.mem_get_info()[0] / 1024 ** 3 < 6.0: time.sleep(10)
        t = time.time(); d, _ = TB.register_pair_bioslide(f_v, m_v, sp, fixed_mask=None, num_gaussians=640, steps=180, seed=42, cbct_prior_net=prior, prior_polish=True)
        a_ = compute_regularity_metrics(d, sp, lung_mask=np.ones(d.shape[1:], np.float32)); b_ = compute_regularity_metrics(d, sp, lung_mask=body)
        r = dict(**compute_tre_mm(kf, km, d, sp), NDV_body_pct=b_["NDV_pct"], min_detJ_body=b_["min_detJ"], SDlogJ_body=b_["SDlogJ"], NDV_all_pct=a_["NDV_pct"], min_detJ_all=a_["min_detJ"], runtime_s=time.time() - t)
        res[tag] = r; OUT.write_text(json.dumps(res, indent=1)); say(tag, f"TRE {r['TRE_mean_mm']:.4f} NDVbody {r['NDV_body_pct']:.6f} NDVall {r['NDV_all_pct']:.6f} {r['runtime_s']:.0f}s")
        del d; torch.cuda.empty_cache()
    del prior
say("POLISH_WHOLE_DONE", FOLDS)
