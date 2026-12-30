"""Single-factor ablations for LungCT (n=3) and ThoraxCBCT (6 pairs), low-VRAM.

Each variant switches off ONE mechanism and leaves every other setting (Gaussian count,
kernel width, loss weights, learning rates, step counts, tether, seed) unchanged.
The solver sources are not edited: this script loads them, applies the text substitutions
listed in PATCH_* (each must match exactly once), and executes the patched copy in memory.

  gate_off     pleural gate in the kernel (beta=0) and shear release in the slip loss
  elastic_off  Neo-Hookean energy, both Jacobian barriers and the final correction
  res_off      Fourier residual network
  surface_off  (LungCT) lung-surface alignment terms
  mind_off     (CBCT) MIND data term during refinement
  prior_only   (CBCT) learned prior without any refinement
  no_prior     (CBCT) inverse-consistent MIND-SSC initialisation instead of the prior
"""
import inspect, json, os, re, sys, time, types
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ROOT = Path("/path/to/bioslide_workspace")
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tools_official"))
import train_bioslide as TB                                    # noqa: E402
import bioslide_4dgs as BG                                     # noqa: E402
import bioslide_4dct_5breaths_lowvram as LV4                   # noqa: E402
from metrics_l2r import (compute_dice, compute_regularity_metrics, compute_surface_distances_mm,  # noqa: E402
                         compute_tre_mm, extract_costophrenic_roi_mask)
from cbct_6pair_ablations_remote import _load_cbct_prior_readonly  # noqa: E402

OUT = ROOT / "results_official" / "clean_ablations.json"
MIN_FREE = float(os.environ.get("MIN_FREE_GB", "6.5"))
DEV = torch.device("cuda")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sub1(src, old, new, count=1):
    n = src.count(old)
    if n != count:
        raise RuntimeError(f"patch expected {count} match(es), found {n}: {old[:70]!r}")
    return src.replace(old, new)


# ---- memory-only changes ---------------------------------------------------
_orig_eval = BG.BioSlideGaussianField.evaluate_points


def _eval_ckpt(self, coords_zyx, phase=None, chunk_size=16384, query_sdf=None):
    """Same arithmetic, evaluated in 32k-point blocks with gradient checkpointing."""
    n, ck = coords_zyx.shape[0], 32768
    if n <= ck or coords_zyx.requires_grad:
        return _orig_eval(self, coords_zyx, phase=phase, chunk_size=chunk_size, query_sdf=query_sdf)
    outs = []
    for s in range(0, n, ck):
        c = coords_zyx[s:s + ck]; q = None if query_sdf is None else query_sdf[s:s + ck]
        fn = lambda c_, q_: _orig_eval(self, c_, phase=phase, chunk_size=ck, query_sdf=q_)
        outs.append(checkpoint(fn, c, q, use_reentrant=False) if torch.is_grad_enabled() else fn(c, q))
    return torch.cat(outs, 0)


BG.BioSlideGaussianField.evaluate_points = _eval_ckpt

# ---- CBCT branch -----------------------------------------------------------
TB.ABL = {}
TB._chunked = LV4._solve_discrete_chunked
ic = inspect.getsource(TB.coupled_multiscale_ic_init_aniso)
for a in ("fc, mc, wc", "mc, fc, wmc", "ff, mf_w, wf", "mf, ff_w, wmf"):
    ic = sub1(ic, f"_solve_discrete({a},", f"_chunked({a},")
ic, k = re.subn(r"(_chunked\([^\n]*?temp=0\.00\d+)\)", r"\1, mask_cost_by_valid=mask_cost_by_valid, cost_scale=cost_scale)", ic)
assert k == 4, k
exec(compile("import torch.nn.functional as F\n@torch.no_grad()\n" + ic, "ic_chunked", "exec"), TB.__dict__)

s = inspect.getsource(TB.register_pair_bioslide)
s = sub1(s, "w_mind_eff = 0.14", "w_mind_eff = 0.0 if ABL.get('mind_off') else 0.14")
s = sub1(s, "pleura_beta=(0.90 if use_sliding_decoupling else 0.0)", "pleura_beta=(0.0 if ABL.get('gate_off') else 0.90)")
s = sub1(s, "tau_pleura=(0.07 if use_sliding_decoupling else 1e-4)", "tau_pleura=(1e-4 if ABL.get('gate_off') else 0.07)")
s = sub1(s, '+ 0.012 * phys["loss_neohookean"]', '+ (0.0 if ABL.get("elastic_off") else 0.012) * phys["loss_neohookean"]')
s = sub1(s, '+ 0.65 * phys["loss_jacobian_barrier"]', '+ (0.0 if ABL.get("elastic_off") else 0.65) * phys["loss_jacobian_barrier"]')
s = sub1(s, "+ 1.50 * l_jb\n", "+ (0.0 if ABL.get('elastic_off') else 1.50) * l_jb\n")
s = sub1(s, "if use_neohookean:\n            disp_mm = enforce", "if use_neohookean and not ABL.get('elastic_off'):\n            disp_mm = enforce")
s = sub1(s, "            u_tgt_g = F.interpolate(u_tgt_2, size=(Zg, Yg, Xg)",
         "            if ABL.get('prior_only'):\n"
         "                _p = F.interpolate(u_tgt_2, size=(Z, Y, X), mode='trilinear', align_corners=True)[0].detach().cpu().numpy()\n"
         "                return (_p * L_half.cpu().numpy().reshape(3, 1, 1, 1)).astype(np.float32), {'runtime_s': float(time.time() - t0)}\n"
         "            u_tgt_g = F.interpolate(u_tgt_2, size=(Zg, Yg, Xg)")
exec(compile(s, "register_pair_patched", "exec"), TB.__dict__)

# ---- LungCT low-VRAM solver ------------------------------------------------
l = (ROOT / "tools_official" / "bioslide_lungct_lowvram.py").read_text()
l = l.split('if __name__ == "__main__":')[0]
l = sub1(l, "pleura_beta=(1.35 if use_sliding else 0.0)", "pleura_beta=(0.0 if ABL.get('gate_off') else 1.35)")
l = sub1(l, "tau_pleura=(0.042 if use_sliding else 1e-4)", "tau_pleura=(1e-4 if ABL.get('gate_off') else 0.042)")
l = sub1(l, '0.028 * phys["loss_neohookean"] + 1.05 * phys["loss_jacobian_barrier"]',
         '(0.0 if ABL.get("elastic_off") else 1.0) * (0.028 * phys["loss_neohookean"] + 1.05 * phys["loss_jacobian_barrier"])')
l = sub1(l, "2.35 * l_jb + ", "(0.0 if ABL.get('elastic_off') else 2.35) * l_jb + ")
l = sub1(l, "2.20 * l_jb1 + ", "(0.0 if ABL.get('elastic_off') else 2.20) * l_jb1 + ")
l = sub1(l, "if use_neohookean:\n        d_mm = enforce", "if use_neohookean and not ABL.get('elastic_off'):\n        d_mm = enforce")
l = sub1(l, "n_g_lung = 1280 if use_residual_inr else 256", "n_g_lung = 1280")
l = sub1(l, "init_sig_lung = 0.120 if use_residual_inr else 0.185", "init_sig_lung = 0.120")
l = sub1(l, "n_st2 = 35 if use_residual_inr else 0", "n_st2 = 35")
l = sub1(l, "        if use_sliding:\n            w_ml = ", "        if not ABL.get('surface_off'):\n            w_ml = ")
l = sub1(l, "        if use_sliding:\n            w_ml1 = ", "        if not ABL.get('surface_off'):\n            w_ml1 = ")
LCT = types.ModuleType("lungct_patched"); LCT.ABL = {}
exec(compile(l, "lungct_patched", "exec"), LCT.__dict__)


# ---- interface-slip metrics (label-free; computed from the field itself) ----
def slip_metrics(d_mm, sdf_n, nrm, sp, lung, n_max=60000, off_mm=5.0):
    """Median |tangential| and |normal| displacement jump across the pleural surface (+-5 mm along n),
    and mean |u| 5-15 mm inside vs outside the lung."""
    from scipy.ndimage import binary_erosion, distance_transform_edt, map_coordinates
    surf = np.argwhere(lung & ~binary_erosion(lung))
    rng = np.random.default_rng(0)
    if len(surf) > n_max:
        surf = surf[rng.choice(len(surf), n_max, replace=False)]
    dist_out = distance_transform_edt(~lung, sampling=sp); dist_in = distance_transform_edt(lung, sampling=sp)
    g = np.stack(np.gradient((dist_out - dist_in).astype(np.float32), *sp), 0)
    n = g[:, surf[:, 0], surf[:, 1], surf[:, 2]].T
    n = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-6)
    sp = np.asarray(sp, float)
    def samp(p):
        return np.stack([map_coordinates(d_mm[c], p.T, order=1, mode="nearest") for c in range(3)], 1)
    uo, ui = samp(surf + off_mm * n / sp), samp(surf - off_mm * n / sp)
    j = ui - uo; jn = (j * n).sum(1); jt = np.linalg.norm(j - jn[:, None] * n, axis=1)
    mag = np.linalg.norm(d_mm, axis=0)
    out_band, in_band = (dist_out > 5) & (dist_out <= 15), (dist_in > 5) & (dist_in <= 15)
    return {"slip_tan_median_mm": float(np.median(jt)), "slip_tan_p90_mm": float(np.percentile(jt, 90)),
            "slip_nrm_median_mm": float(np.median(np.abs(jn))),
            "disp_out5_15_mean_mm": float(mag[out_band].mean()), "disp_in5_15_mean_mm": float(mag[in_band].mean())}


def run_guarded(fn, tag):
    for att in range(60):
        while True:
            free = torch.cuda.mem_get_info()[0] / 1024 ** 3
            if free >= MIN_FREE:
                break
            log(f"wait {tag}: {free:.1f} GB free"); time.sleep(90)
        try:
            torch.cuda.reset_peak_memory_stats(); t0 = time.time(); d = fn()
            torch.cuda.synchronize()
            return d, time.time() - t0, torch.cuda.max_memory_allocated() / 1024 ** 3
        except torch.cuda.OutOfMemoryError as e:
            log(f"OOM {tag} attempt {att}: {str(e)[:110]}")
        torch.cuda.empty_cache(); time.sleep(90)
    raise SystemExit(f"gave up on {tag}")


def save(data):
    tmp = OUT.with_suffix(".tmp"); tmp.write_text(json.dumps(data, indent=2)); tmp.replace(OUT)


def main():
    data = json.loads(OUT.read_text()) if OUT.exists() else {"lungct": {}, "cbct": {}}
    parts = sys.argv[1:] or ["cbct", "lungct"]
    if "cbct" in parts:
        prior = _load_cbct_prior_readonly(ROOT / "checkpoints", DEV)
        tb = ROOT / "data/thoraxcbct/unpacked/ThoraxCBCT"
        logged = json.loads((ROOT / "results/part2_thoraxcbct_sota_and_ablations.json").read_text())["per_pair"]
        V = [("full", {}, {}), ("prior_only", {"prior_only": 1}, {}), ("no_prior", {}, {"cbct_prior_net": None}),
             ("gate_off", {"gate_off": 1}, {}), ("elastic_off", {"elastic_off": 1}, {}),
             ("res_off", {}, {"use_residual_inr": False}), ("mind_off", {"mind_off": 1}, {})]
        for sid in ("0000", "0001", "0002"):
            for fm in ("0001", "0002"):
                tag = f"ThoraxCBCT_{sid}_{fm[-2:]}"; kd = "keypoints01Tr" if fm == "0001" else "keypoints02Tr"
                f_v, sp, _ = TB.load_nifti_zyx(tb / "imagesTr" / f"ThoraxCBCT_{sid}_{fm}.nii.gz")
                m_v, _, _ = TB.load_nifti_zyx(tb / "imagesTr" / f"ThoraxCBCT_{sid}_0000.nii.gz")
                kf = np.loadtxt(str(tb / kd / f"ThoraxCBCT_{sid}_{fm}.csv"), delimiter=",")[:, ::-1].copy()
                km = np.loadtxt(str(tb / kd / f"ThoraxCBCT_{sid}_0000.csv"), delimiter=",")[:, ::-1].copy()
                fn, ff = TB.normalize_ct(f_v); body, lung = TB.extract_body_and_lung_masks(f_v, fn, ff)
                cur = data["cbct"].setdefault(tag, {})
                for name, abl, kw in V:
                    if name in cur:
                        continue
                    TB.ABL.clear(); TB.ABL.update(abl)
                    args = {"cbct_prior_net": prior, **kw}
                    d, rt, vr = run_guarded(lambda: TB.register_pair_bioslide(f_v, m_v, sp, fixed_mask=None, num_gaussians=640, steps=180, seed=42, **args)[0], f"{tag}/{name}")
                    r = {"runtime_s": rt, "peak_vram_GB": vr, **compute_tre_mm(kf, km, d, sp), **compute_regularity_metrics(d, sp, lung_mask=body),
                         **slip_metrics(d, None, None, sp, lung > 0.5)}
                    cur[name] = r; save(data)
                    ref = logged[tag]["BioSlide_4DGS_Full"]["TRE_mean_mm"] if name == "full" else logged[tag].get("BioSlide_4DGS_ZeroShot", {}).get("TRE_mean_mm") if name == "no_prior" else None
                    log(f"[DONE] {tag} {name}: TRE={r['TRE_mean_mm']:.3f}{'' if ref is None else f' (logged {ref:.3f})'} NDV={r['NDV_pct']:.4f} SDJ={r['SDlogJ']:.4f} minJ={r['min_detJ']:.3f} slipT={r['slip_tan_median_mm']:.2f} VRAM={vr:.1f} {rt:.0f}s")
                    del d; torch.cuda.empty_cache()
        del prior; torch.cuda.empty_cache()
    if "lungct" in parts:
        import nibabel as nib
        from scipy.ndimage import map_coordinates
        gt = ROOT / "repos/L2R_eval/ground-truth"; raw = ROOT / "data/lungct/train/training"
        logged = json.loads((ROOT / "results/part1_lungct_sota_and_ablations.json").read_text())["per_case"]
        V = [("gate_off", {"gate_off": 1}, {}), ("res_off", {}, {"use_residual_inr": False}),
             ("elastic_off", {"elastic_off": 1}, {}), ("surface_off", {"surface_off": 1}, {}), ("full", {}, {})]
        for c in (1, 2, 3):
            tag = f"LungCT_{c:04d}"
            f_v, sp, _ = TB.load_nifti_zyx(gt / "imagesTr" / f"{tag}_0000.nii.gz")
            m_v, _, _ = TB.load_nifti_zyx(gt / "imagesTr" / f"{tag}_0001.nii.gz")
            f_m = (TB.load_nifti_zyx(gt / "masksTr" / f"{tag}_0000.nii.gz")[0] > 0.5).astype(np.float32)
            mm = np.asarray(nib.load(str(raw / "lungMasks" / f"case_{c:03d}_insp.nii.gz")).get_fdata(), np.float32)[::-1, ::-1, :]
            mm = np.transpose((mm > 0.5).astype(np.float32), (2, 1, 0)).copy()
            P = {k: np.loadtxt(str(gt / f"{d_}Tr" / f"{tag}_{s_}.csv"), delimiter=",")[:, ::-1].copy()
                 for k, d_, s_ in (("lf", "landmarks", "0000"), ("lm", "landmarks", "0001"), ("kf", "keypoints", "0000"), ("km", "keypoints", "0001"))}
            Z, Y, X = f_v.shape; zz, yy, xx = np.meshgrid(np.arange(Z), np.arange(Y), np.arange(X), indexing="ij")
            vz = np.where(f_m > 0)[0]; roi = extract_costophrenic_roi_mask(f_m)
            cur = data["lungct"].setdefault(tag, {})
            for name, abl, kw in V:
                if name in cur:
                    continue
                LCT.ABL.clear(); LCT.ABL.update(abl)
                d, rt, vr = run_guarded(lambda: LCT.register_lungct_validated_lowvram(f_v, m_v, sp, f_m, seed=42, **kw)[0], f"{tag}/{name}")
                sc = np.stack([zz + d[0] / sp[0], yy + d[1] / sp[1], xx + d[2] / sp[2]], 0)
                wm = (map_coordinates(mm, sc, order=1, mode="constant", cval=0.0) >= 0.5).astype(np.float32)
                sl = slice(vz.min(), vz.max() + 1); rs = compute_surface_distances_mm(wm, f_m, sp, roi_mask=roi)
                r = {"runtime_s": rt, "peak_vram_GB": vr, "TRE_lm_mm": compute_tre_mm(P["lf"], P["lm"], d, sp)["TRE_mean_mm"],
                     "TRE_kp_mm": compute_tre_mm(P["kf"], P["km"], d, sp)["TRE_mean_mm"], "ValidZ_Dice": float(compute_dice(wm[sl], f_m[sl])),
                     "ROI_ASD_mm": float(rs["ASD_mm"]), **compute_regularity_metrics(d, sp, lung_mask=f_m), **slip_metrics(d, None, None, sp, f_m > 0.5)}
                cur[name] = r; save(data)
                ref = logged[tag]["BioSlide_4DGS_Full"]
                log(f"[DONE] {tag} {name}: LM={r['TRE_lm_mm']:.3f} KP={r['TRE_kp_mm']:.3f} (full {ref['TRE_lm_mm']:.3f}/{ref['TRE_kp_mm']:.3f}) Dice={r['ValidZ_Dice']:.4f} NDV={r['NDV_pct']:.4f} SDJ={r['SDlogJ']:.4f} minJ={r['min_detJ']:.3f} slipT={r['slip_tan_median_mm']:.2f} VRAM={vr:.1f} {rt:.0f}s")
                del d; torch.cuda.empty_cache()
    log("ALL_CLEAN_ABL_DONE")


if __name__ == "__main__":
    main()
