"""convexAdam with the masks that BioSlide-4DGS receives, LungCT (n=3), NLST-val (n=10), ThoraxCBCT (6 pairs) and 4D-CT (15 cycles).

  fixref_movauto : reference mask of the fixed image, automatic mask of the moving image (same input as BioSlide-4DGS)
  both_auto      : automatic masks of both images (ThoraxCBCT, 4D-CT: the automatic lung masks of our pipeline)
Configuration, code and metrics are those of the other convexAdam runs. Output: results_official/convexadam_automask.json
"""
import json, os, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import nibabel as nib, numpy as np, torch
R = Path("/path/to/bioslide_workspace"); sys.path[:0] = [str(R / "src"), str(R / "tools_official")]
import nlst_val_eval_remote as NE                     # noqa: E402
import bioslide_gtmask_remote as BG                   # noqa: E402
from train_bioslide import extract_unsupervised_lung_mask_ct as auto  # noqa: E402
OUT = R / "results_official" / "convexadam_automask.json"
NEED = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0


def guard(f, *a, **k):
    """Wait for free memory and retry, because the GPU is shared."""
    for _ in range(200):
        while torch.cuda.mem_get_info()[0] / 1024 ** 3 < NEED: time.sleep(5)
        try: return f(*a, **k)
        except torch.cuda.OutOfMemoryError: torch.cuda.empty_cache(); time.sleep(20)
    raise SystemExit("no memory")


res = json.loads(OUT.read_text()) if OUT.exists() else {}
for kind, i in [("lungct", i) for i in (1, 2, 3)] + [("nlst", i) for i in range(101, 111)]:
    tag = f"NLST_{i:04d}" if kind == "nlst" else f"LungCT_{i:04d}"
    if tag in res: continue
    if kind == "nlst": _, f_v, m_v, sp, fa, ma, f_m, mm, kf, km = NE.load_case(i); lf = None
    else: _, f_v, m_v, sp, f_m, mm, kf, km, lf, lm = BG.lungct(i); fa = ma = np.diag([sp[2], sp[1], sp[0], 1.0])
    with ThreadPoolExecutor(2) as ex: fA, mA = ex.map(lambda v: auto(v).astype(np.float32), (f_v, m_v))
    r = {}
    for nm, (a, b) in {"GT_check": (f_m, mm), "fixref_movauto": (f_m, mA), "both_auto": (fA, mA)}.items():
        d, dt, vr = guard(NE.run_convexadam, f_v, m_v, sp, fa, ma, a, b, use_mask=True); torch.cuda.empty_cache()
        r[nm] = NE.eval_case(f_m, mm, kf, km, sp, d, dt, vr)
        if lf is not None: r[nm]["TRE_lm_mm"] = NE.compute_tre_mm(lf, lm, d, sp)["TRE_mean_mm"]
    res[tag] = r; OUT.write_text(json.dumps(res, indent=1))
    NE.log(tag, {k: (round(v.get("TRE_lm_mm", -1), 3), round(v["TRE_kp_mm"], 3), round(v["NDV_pct"], 4), round(v["peak_vram_GB"], 1)) for k, v in r.items()})
NE.log("PAIRS_DONE")

from train_bioslide import extract_body_and_lung_masks, load_nifti_zyx, normalize_ct  # noqa: E402
TB = next(p for p in (R / "data").rglob("keypoints01Tr") if (p.parent / "imagesTr").exists()).parent
CB = dict(lambda_weight=0.75, grid_sp=6, disp_hw=4, selected_niter=40, selected_smooth=5)   # selected on training patients 0003-0005
for sid in ("0000", "0001", "0002"):
    for mod, kd in (("0001", "keypoints01Tr"), ("0002", "keypoints02Tr")):
        tag = f"ThoraxCBCT_{sid}_{mod[-2:]}"
        if tag in res: continue
        (f_v, sp, fa), (m_v, _, ma) = [load_nifti_zyx(TB / "imagesTr" / f"ThoraxCBCT_{sid}_{q}.nii.gz") for q in (mod, "0000")]
        kf, km = [np.loadtxt(str(TB / kd / f"ThoraxCBCT_{sid}_{q}.csv"), delimiter=",")[:, ::-1].copy() for q in (mod, "0000")]
        (bf, lf_), (bm, lm_) = [extract_body_and_lung_masks(v, *normalize_ct(v)) for v in (f_v, m_v)]
        old, NE.CA_CFG = NE.CA_CFG, CB; r = {}
        for nm, a_, b_ in (("FOV_check", bf, bm), ("both_auto", lf_, lm_)):
            d, dt, vr = guard(NE.run_convexadam, f_v, m_v, sp, fa, ma, a_, b_, use_mask=True); torch.cuda.empty_cache()
            r[nm] = {"runtime_s": dt, **NE.compute_tre_mm(kf, km, d, sp), **NE.compute_regularity_metrics(d, sp, lung_mask=bf)}
        NE.CA_CFG = old; res[tag] = r; OUT.write_text(json.dumps(res, indent=1)); NE.log(tag, {k: (round(v["TRE_mean_mm"], 3), round(v["NDV_pct"], 5)) for k, v in r.items()})
NE.log("CBCT_DONE")

src = open(R / "tools_official/convexadam_periodic_fit_remote.py").read().split("res = json.loads(OUT.read_text())")[0].replace("OUT = Path", "OUT_PF = Path")
exec(compile(src, "pf_shared", "exec"))               # load_ds2, lung_mask, evaluate, UNP, T, CFG


def pair4d(f_v, m_v, sp, a, b):
    """The masked branch of convexAdam accepts even sizes only; P113 has 99 slices, so its last slice is repeated and removed again."""
    Z = f_v.shape[0]
    if Z % 2: f_v, m_v, a, b = [np.concatenate([v, v[-1:]], 0) for v in (f_v, m_v, a, b)]
    with tempfile.TemporaryDirectory(prefix="ca4_") as td:
        for n, m in (("f", a), ("m", b)): nib.save(nib.Nifti1Image(np.transpose(m, (2, 1, 0)).astype(np.float32), np.eye(4)), f"{td}/{n}.nii.gz")
        d = convex_adam_pt(img_fixed=torch.from_numpy(np.transpose(f_v, (2, 1, 0)).copy()), img_moving=torch.from_numpy(np.transpose(m_v, (2, 1, 0)).copy()),
                           mind_r=1, mind_d=2, grid_sp_adam=2, ic=True, use_mask=True, path_fixed_mask=f"{td}/f.nii.gz", path_moving_mask=f"{td}/m.nii.gz", **CFG)
    return np.stack([d[..., 2].transpose(2, 1, 0) * sp[0], d[..., 1].transpose(2, 1, 0) * sp[1], d[..., 0].transpose(2, 1, 0) * sp[2]], 0).astype(np.float32)[:, :Z]


if SIX: OUT = R / "results_official/4dct_six_convexadam_lung.json"; res = json.loads(OUT.read_text()) if OUT.exists() else {}
with ThreadPoolExecutor(5) as pool:
    for pid in os.environ.get("PIDS", "P112,P107,P113").split(","):
        for b in [int(x) for x in os.environ.get("BREATHS", "1,2,3,4,5").split(",")]:
            key = f"{pid}_MP{b}"
            if key in res: continue
            loaded = list(pool.map(load_ds2, [UNP / pid / f"MP{b}_ph{p}_masked.mha" for p in range(T)]))
            vols, sp = [v for v, _ in loaded], loaded[0][1]; masks = list(pool.map(lung_mask, vols))
            d = np.stack([np.zeros((3,) + vols[0].shape, np.float32)] + [guard(pair4d, vols[0], vols[t], sp, masks[0], masks[t]) for t in range(1, T)]); torch.cuda.empty_cache()
            CUR["key"] = key
            res[key] = {"both_auto": evaluate(d, masks, sp, pool)}; OUT.write_text(json.dumps(res, indent=1)); log(key, res[key])
log("CA_AUTOMASK_DONE")
