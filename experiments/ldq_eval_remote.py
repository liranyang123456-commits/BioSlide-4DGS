"""Lung-DIR-QA: 30 inspiration/expiration CT pairs with vessel-bifurcation landmarks (Criscuolo et al. 2024). No method was tuned on them.

Input: results of ldq_prepare.py (same images and automatic lung masks for every method). Settings are those of LungCT and NLST.
Usage: ldq_eval_remote.py core|gate|ug     Output: results_official/ldq_<stage>.json and per-landmark errors in results_official/ldq_points/
"""
import json, sys, time, types
from pathlib import Path
import numpy as np, torch
from scipy.ndimage import distance_transform_edt as edt, map_coordinates
R = Path("/path/to/bioslide_workspace"); T_ = R / "tools_official"; sys.path[:0] = [str(R / "src"), str(T_)]
from metrics_l2r import compute_regularity_metrics  # noqa: E402
STAGE = sys.argv[1]; NAME = sys.argv[2] if len(sys.argv) > 2 else "ldq"      # dirlab: T00-T50 pairs of dirlab_prepare.py
D = R / {"ldq": "data/lung_dir_qa", "dirlab": "data/dirlab/pairs", "l250": "data/lung250m_val"}[NAME]; OUT = R / f"results_official/{NAME}_{STAGE}.json"; PT = R / f"results_official/{NAME}_points"; PT.mkdir(exist_ok=True)
res = json.loads(OUT.read_text()) if OUT.exists() else {}
say = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)


def guard(f, *a, need=5.5, **k):
    for _ in range(300):
        while torch.cuda.mem_get_info()[0] / 1024 ** 3 < need: time.sleep(10)
        try: return f(*a, **k)
        except torch.cuda.OutOfMemoryError: torch.cuda.empty_cache(); time.sleep(30)
    raise SystemExit("no memory")


def evaluate(c, name, d, rt):
    vr = torch.cuda.max_memory_allocated() / 1024 ** 3; s = c["sp"][:, None]
    p = np.stack([map_coordinates(d[k], c["lf"].T, order=1, mode="nearest") for k in range(3)])
    e = np.linalg.norm((c["lf"].T * s + p) - c["lm"].T * s, axis=0); np.save(PT / f"{c['tag']}_{name}.npy", e.astype(np.float32)); q = c["depth"]
    g = np.stack(np.meshgrid(*[np.arange(n) for n in d.shape[1:]], indexing="ij")).astype(np.float32) + d / s[..., None, None]
    bone = map_coordinates((c["m"] > 200).astype(np.float32), [g[k][c["shell"]] for k in range(3)], order=1, mode="constant") >= .5; fb = c["f"][c["shell"]] > 200
    r = dict(runtime_s=float(rt), peak_vram_GB=float(vr), TRE_mean_mm=float(e.mean()), TRE_median_mm=float(np.median(e)), TRE_p90_mm=float(np.percentile(e, 90)), n=int(len(e)),
             TRE_0_10_mm=float(e[q < 10].mean()) if (q < 10).any() else None, TRE_10_20_mm=float(e[(q >= 10) & (q < 20)].mean()) if ((q >= 10) & (q < 20)).any() else None, TRE_20_mm=float(e[q >= 20].mean()) if (q >= 20).any() else None,
             bone_dice=float(2 * (bone & fb).sum() / max(bone.sum() + fb.sum(), 1)), **compute_regularity_metrics(d, tuple(float(x) for x in c["sp"]), lung_mask=c["fm"]))
    res.setdefault(c["tag"], {})[name] = r; OUT.write_text(json.dumps(res, indent=1)); say(c["tag"], name, f"TRE {r['TRE_mean_mm']:.3f} med {r['TRE_median_mm']:.2f} near {r['TRE_0_10_mm']:.3f} bone {r['bone_dice']:.3f} NDV {r['NDV_pct']:.5f} minJ {r['min_detJ']:.3f} {rt:.0f}s {vr:.1f}G")
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()


def load(p):
    z = np.load(p); c = dict(tag=p.stem, f=z["f"].astype(np.float32), m=z["m"].astype(np.float32), fm=z["f_mask"].astype(np.float32), mm=z["m_mask"].astype(np.float32), lf=z["lf"].astype(np.float64), lm=z["lm"].astype(np.float64), sp=z["spacing"].astype(np.float64))
    i = edt(c["fm"] > .5, sampling=c["sp"]); o = edt(c["fm"] < .5, sampling=c["sp"]); c["depth"] = map_coordinates(i, c["lf"].T, order=1, mode="nearest"); c["shell"] = (o >= 5) & (o <= 25); return c


cases = sorted(D.glob("case*.npz")); say(len(cases), "cases"); sp3 = lambda c: tuple(float(x) for x in c["sp"])
if STAGE == "core":
    import nlst_val_eval_remote as NE, bioslide_lungct_lowvram as LV
    for p in cases:
        want = ["Identity", "convexAdam_raw", "convexAdam_mask", "GaussianDIR", "BioSlide"]
        if all(w in res.get(p.stem, {}) for w in want): continue
        c = load(p); sp = sp3(c); af = np.diag([sp[2], sp[1], sp[0], 1.0]); have = res.get(c["tag"], {}); LV.extract_unsupervised_lung_mask_ct = lambda v, _m=c["mm"]: _m.copy()
        if "Identity" not in have: evaluate(c, "Identity", np.zeros((3,) + c["f"].shape, np.float32), 0)
        if "convexAdam_raw" not in have: d, t, _ = guard(NE.run_convexadam, c["f"], c["m"], sp, af, af); evaluate(c, "convexAdam_raw", d, t)
        if "convexAdam_mask" not in have: d, t, _ = guard(NE.run_convexadam, c["f"], c["m"], sp, af, af, c["fm"], c["mm"], use_mask=True); evaluate(c, "convexAdam_mask", d, t)
        if "BioSlide" not in have: d, st = guard(LV.register_lungct_validated_lowvram, c["f"], c["m"], sp, c["fm"], seed=42); evaluate(c, "BioSlide", d, st["runtime_s"])
        if "GaussianDIR" not in have: d, t, _ = guard(NE.run_gdir, c["f"], c["m"], sp, c["fm"]); evaluate(c, "GaussianDIR", d, t)
elif STAGE == "gate":
    s = open(T_ / "bioslide_lungct_lowvram.py").read()
    for a, b in (("pleura_beta=(1.35 if use_sliding else 0.0)", "pleura_beta=0.0"), ("tau_pleura=(0.042 if use_sliding else 1e-4)", "tau_pleura=1e-4")): assert s.count(a) == 1, a; s = s.replace(a, b)
    G = types.ModuleType("nogate"); G.__file__ = str(T_ / "bioslide_lungct_lowvram.py"); exec(compile(s, "nogate", "exec"), G.__dict__)
    for p in cases:
        if "BioSlide_nogate" in res.get(p.stem, {}): continue
        c = load(p); G.extract_unsupervised_lung_mask_ct = lambda v, _m=c["mm"]: _m.copy(); d, st = guard(G.register_lungct_validated_lowvram, c["f"], c["m"], sp3(c), c["fm"], seed=42); evaluate(c, "BioSlide_nogate", d, st["runtime_s"])
else:
    import itk
    from unigradicon_eval_remote import _to_itk_mask, load_net, run_pair
    def img(v, sp): i = itk.image_from_array(v.astype(np.float32)); i.SetSpacing((sp[2], sp[1], sp[0])); return i
    for tag, mn, sim, io in (("uniGradICON_noIO", "uniGradICON", "lncc", None), ("multiGradICON_noIO", "multiGradICON", "lncc2", None), ("uniGradICON_IO50", "uniGradICON", "lncc", 50), ("multiGradICON_IO50", "multiGradICON", "lncc2", 50)):
        net = None
        for p in cases:
            if tag in res.get(p.stem, {}): continue
            c = load(p); sp = sp3(c); net = net or load_net(mn, sim); fi, mi = img(c["f"], sp), img(c["m"], sp); d, rt, vr = guard(run_pair, net, fi, mi, sp, io, _to_itk_mask(c["fm"], fi), _to_itk_mask(c["mm"], mi), need=6.0 if io else 3.5); evaluate(c, tag, d, rt)
        del net; torch.cuda.empty_cache()
say("LDQ_DONE", STAGE, len(cases))
