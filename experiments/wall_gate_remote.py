"""E1 of protocol_extension_20261229.md: chest-wall image term and the pleural gate.

Usage: wall_gate_remote.py dev      LungCT 0001-0003, gate on, w_wall in {0, 0.25, 0.5, 1.0}; writes the chosen weight
       wall_gate_remote.py ldq      Lung-DIR-QA 30 pairs, G1 (gate on + wall) and G0 (gate off + wall), chosen weight
Output: results_official/wall_gate_dev.json, results_official/wall_gate_ldq.json
"""
import json, sys, time, types
from pathlib import Path
import numpy as np, torch
from scipy.ndimage import distance_transform_edt as edt, map_coordinates

R = Path("/path/to/bioslide_workspace"); T_ = R / "tools_official"; sys.path[:0] = [str(R / "src"), str(T_)]
from metrics_l2r import compute_regularity_metrics, compute_tre_mm  # noqa: E402
import ldq_eval_remote_lib as Q  # noqa: E402

STAGE = sys.argv[1]
OUT = R / f"results_official/wall_gate_{STAGE}.json"; res = json.loads(OUT.read_text()) if OUT.exists() else {}
say = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)


def sub1(s, a, b):
    assert s.count(a) == 1, (a, s.count(a)); return s.replace(a, b)


def build(gate, w_wall):
    s = (T_ / "bioslide_lungct_lowvram.py").read_text().split('if __name__ == "__main__":')[0]
    if not gate:
        s = sub1(s, "pleura_beta=(1.35 if use_sliding else 0.0)", "pleura_beta=0.0")
        s = sub1(s, "tau_pleura=(0.042 if use_sliding else 1e-4)", "tau_pleura=1e-4")
    s = sub1(s, "    band_w = torch.exp(-((sdf_2 / 0.08) ** 2))\n",
             "    band_w = torch.exp(-((sdf_2 / 0.08) ** 2))\n"
             "    if W_WALL > 0:\n"
             "        from scipy.ndimage import distance_transform_edt as _edt\n"
             "        _o = _edt(f_m < 0.5, sampling=sp_l)\n"
             "        _wall = ((_o > 0) & (_o <= 25.0) & (f_v > -400.0)).astype(np.float32)\n"
             "        wall_2 = F.avg_pool3d(torch.from_numpy(_wall)[None, None].to(dev), 2, 2)\n"
             "        fr_2 = F.avg_pool3d(torch.from_numpy(normalize_ct(f_v)[0])[None, None].to(dev), 2, 2)\n"
             "        mr_2 = F.avg_pool3d(torch.from_numpy(normalize_ct(m_v)[0])[None, None].to(dev), 2, 2)\n"
             "        jmask_2 = (fl_2 + wall_2).clamp(max=1.0)\n"
             "        del _o, _wall\n"
             "    else:\n"
             "        jmask_2 = fl_2\n")
    s = sub1(s, "        l_sim = 0.55 * lncc_loss_3d(wv_2, fv_2, mask=fl_2, win_size=7) + 0.35 * ngf_loss_3d(wv_2, fv_2, mask=fl_2)\n",
             "        l_sim = 0.55 * lncc_loss_3d(wv_2, fv_2, mask=fl_2, win_size=7) + 0.35 * ngf_loss_3d(wv_2, fv_2, mask=fl_2)\n"
             "        if W_WALL > 0:\n"
             "            wr_2 = F.grid_sample(mr_2, grid_xyz, mode='bilinear', padding_mode='border', align_corners=True)\n"
             "            l_sim = l_sim + W_WALL * (0.55 * lncc_loss_3d(wr_2, fr_2, mask=wall_2, win_size=7) + 0.35 * ngf_loss_3d(wr_2, fr_2, mask=wall_2))\n")
    s = sub1(s, "grid_jacobian_and_diffusion_loss(d2_req, L_half, sp_2, mask_11zyx=fl_2, min_det=0.42)",
             "grid_jacobian_and_diffusion_loss(d2_req, L_half, sp_2, mask_11zyx=jmask_2, min_det=0.42)")
    M = types.ModuleType(f"wall_g{int(gate)}_{w_wall}"); M.__file__ = str(T_ / "bioslide_lungct_lowvram.py"); M.W_WALL = float(w_wall)
    exec(compile(s, M.__name__, "exec"), M.__dict__)
    return M


def guard(f, *a, need=6.0, **k):
    for _ in range(300):
        while torch.cuda.mem_get_info()[0] / 1024 ** 3 < need: time.sleep(10)
        try: return f(*a, **k)
        except torch.cuda.OutOfMemoryError: torch.cuda.empty_cache(); time.sleep(30)
    raise SystemExit("no memory")


def body_ndv(d, sp, f, fm):
    b = ((f > -400) | (fm > 0.5)).astype(np.float32); r = compute_regularity_metrics(d, sp, lung_mask=b)
    return dict(NDV_body_pct=r["NDV_pct"], min_detJ_body=r["min_detJ"])


def ctx(tag, f, m, fm, lf, lm, sp):
    c = dict(tag=tag, f=f, m=m, fm=fm, lf=np.asarray(lf, np.float64), lm=np.asarray(lm, np.float64), sp=np.asarray(sp, np.float64))
    i = edt(fm > .5, sampling=c["sp"]); o = edt(fm < .5, sampling=c["sp"])
    c["depth"] = map_coordinates(i, c["lf"].T, order=1, mode="nearest"); c["shell"] = (o >= 5) & (o <= 25); return c


def run(M, c, mm, name):
    M.extract_unsupervised_lung_mask_ct = lambda v, _m=mm: _m.copy()
    sp = tuple(float(x) for x in c["sp"]); t = time.time()
    d, _ = guard(M.register_lungct_validated_lowvram, c["f"], c["m"], sp, c["fm"], seed=42)
    r = {**Q.metrics(c, d), **body_ndv(d, sp, c["f"], c["fm"]), "runtime_s": time.time() - t}
    res.setdefault(c["tag"], {})[name] = r; OUT.write_text(json.dumps(res, indent=1))
    say(c["tag"], name, f"TRE {r['TRE_mean_mm']:.4f} near {r['TRE_0_10_mm']:.4f} bone {r['bone_dice']:.3f} NDV {r['NDV_pct']:.5f} NDVbody {r['NDV_body_pct']:.5f} {r['runtime_s']:.0f}s")
    del d; torch.cuda.empty_cache(); return r


if STAGE == "dev":
    import bioslide_automask_remote as BA
    from train_bioslide import extract_unsupervised_lung_mask_ct
    W = (0.0, 0.25, 0.5, 1.0)
    for i in (1, 2, 3):
        tag = f"LungCT_{i:04d}"
        if all(f"g1_w{w}" in res.get(tag, {}) for w in W): continue
        _, f_v, m_v, sp, f_m, _mm_ref, kf, km, lf, lm = BA.lungct(i)
        mm = extract_unsupervised_lung_mask_ct(m_v)      # automatic moving mask, as in the main LungCT run
        c = ctx(tag, f_v, m_v, f_m, lf, lm, sp)
        for w in W:
            if f"g1_w{w}" in res.get(tag, {}): continue
            run(build(True, w), c, mm, f"g1_w{w}")
    tags = [f"LungCT_{i:04d}" for i in (1, 2, 3)]
    mean = lambda k, w: float(np.mean([res[t][f"g1_w{w}"][k] for t in tags]))
    ref = mean("TRE_mean_mm", 0.0); ok = [w for w in W[1:] if mean("TRE_mean_mm", w) <= ref + 0.02]
    for w in W: say("DEV", w, "TRE", round(mean("TRE_mean_mm", w), 4), "bone", round(mean("bone_dice", w), 4), "NDVbody", round(max(res[t][f"g1_w{w}"]["NDV_body_pct"] for t in tags), 5))
    chosen = max(ok, key=lambda w: mean("bone_dice", w)) if ok else None
    res["_choice"] = dict(rule="max mean bone overlap among w with mean LungCT landmark TRE <= ref(w=0) + 0.02 mm", ref_TRE=ref, eligible=ok, chosen=chosen)
    OUT.write_text(json.dumps(res, indent=1)); say("CHOSEN", chosen, "WALL_DEV_DONE")

elif STAGE == "ldq":
    ch = json.loads((R / "results_official/wall_gate_dev.json").read_text())["_choice"]["chosen"]
    if ch is None: say("E1 stopped: no weight qualified on LungCT"); raise SystemExit(0)
    G1, G0 = build(True, ch), build(False, ch)
    for p in sorted((R / "data/lung_dir_qa").glob("case*.npz")):
        if all(n in res.get(p.stem, {}) for n in ("G1", "G0")): continue
        c = Q.load(p)
        for name, M in (("G1", G1), ("G0", G0)):
            if name not in res.get(c["tag"], {}): run(M, c, c["mm"], name)
    res["_weight"] = ch; OUT.write_text(json.dumps(res, indent=1)); say("WALL_LDQ_DONE", ch)
