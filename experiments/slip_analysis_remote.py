"""Is the displacement jump across the lung surface physiological? CPU analysis of the fields saved by slip_fields_remote.py (LungCT).

1. Jump between points 5 mm inside and 5 mm outside the lung surface, split into tangential and normal parts, for the costal, diaphragmatic
   and mediastinal surface. Sliding along the chest wall means a tangential jump with a small normal jump on the costal surface.
2. Alignment of the chest wall, which no term of the objective uses: overlap of bone (> 200 HU) 3-40 mm outside the costal surface and mean
   absolute intensity difference 5-15 mm outside it, for the original images warped with each field.
"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_erosion, binary_fill_holes, distance_transform_edt, label, map_coordinates
sys.path.insert(0, "/path/to/bioslide_workspace/src")
ROOT = Path("/path/to/bioslide_workspace"); gt = ROOT / "repos/L2R_eval/ground-truth"; FD = ROOT / "outputs" / "slip_fields"; OUT = ROOT / "results_official" / "slip_analysis.json"
REG = ("costal", "diaphragm", "mediastinal")


def load(p):
    import nibabel as nib
    from train_bioslide import load_nifti_zyx
    return load_nifti_zyx(p), "".join(nib.aff2axcodes(nib.load(str(p)).affine))


def case(c):
    tag = f"LungCT_{c:04d}"
    (f, sp, _), ax = load(gt / "imagesTr" / f"{tag}_0000.nii.gz"); (m, _, _), _ = load(gt / "imagesTr" / f"{tag}_0001.nii.gz")
    lung = load(gt / "masksTr" / f"{tag}_0000.nii.gz")[0][0] > 0.5; sp = np.asarray(sp, float)
    assert ax == "RAS"; caudal = -1                                # array order is (z, y, x) with z towards the head
    full_shape = np.array(lung.shape); w0 = np.argwhere(lung); mar = np.ceil(45 / sp).astype(int)
    lo, hi = np.maximum(w0.min(0) - mar, 0), np.minimum(w0.max(0) + mar + 1, full_shape); cr = tuple(slice(a, b) for a, b in zip(lo, hi))
    f, lung = f[cr], lung[cr]
    pad = f <= -1023; l, n = label(pad); big = np.isin(l, 1 + np.where(np.bincount(l.ravel())[1:] > 20000)[0]) if n else pad
    valid = ~big; dv = distance_transform_edt(valid, sampling=sp); empty = np.array([big[z].mean() > .95 for z in range(len(f))])   # field of view
    body = np.zeros_like(lung)
    for z in np.where(~empty)[0]:
        l, n = label(f[z] > -400)
        if n: body[z] = binary_fill_holes(l == 1 + np.argmax(np.bincount(l.ravel())[1:]))
    body |= lung
    do = distance_transform_edt(~lung, sampling=sp); di = distance_transform_edt(lung, sampling=sp)
    g = np.stack(np.gradient((do - di).astype(np.float32), *sp), 0)
    surf = np.argwhere(lung & ~binary_erosion(lung)); surf = surf[(dv[tuple(surf.T)] > 8) & (surf > 0).all(1) & (surf < np.array(lung.shape) - 1).all(1)]   # not where the scan range cuts the lung
    n = g[:, surf[:, 0], surf[:, 1], surf[:, 2]].T; n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-6
    samp = lambda v, p, cval=0.0: map_coordinates(v.astype(np.float32), p.T, order=1, mode="constant", cval=cval)
    out = np.zeros(len(surf), bool); lungagain = np.zeros(len(surf), bool)
    for r in range(6, 100, 3):                                     # does the outward ray leave the body within 100 mm without meeting lung?
        p = surf + r * n / sp; lungagain |= (samp(lung, p) > .5) & ~out; out |= (samp(body, p, 0.0) < .5) & ~lungagain
    lab = np.full(len(surf), 2); lab[(np.abs(n[:, 0]) < .6) & out] = 0; lab[n[:, 0] * caudal > .7] = 1
    from scipy.spatial import cKDTree
    T = cKDTree(surf * sp); nb = T.query(surf * sp, k=60)[1]; cnt = np.stack([(lab[nb] == q).mean(1) for q in range(3)], 1); lab = cnt.argmax(1)   # local majority
    vol = np.full(lung.shape, -1, np.int8); vol[tuple(surf.T)] = lab; sm = distance_transform_edt(vol < 0, sampling=sp, return_distances=False, return_indices=True); near = vol[sm[0], sm[1], sm[2]]
    band = (do > 5) & (do <= 15) & body & valid; bw = (do > 3) & (do <= 40) & body & valid & (near == 0); bf = f > 200
    zz, yy, xx = np.meshgrid(*(np.arange(s) for s in lung.shape), indexing="ij"); res = {}
    F = {"before": np.zeros((3,) + lung.shape, np.float32)}
    for name in ("full", "gate_off", "surface_off"):
        if (FD / f"{tag}_{name}.npz").exists(): F[name] = np.load(FD / f"{tag}_{name}.npz")["d"][(slice(None),) + cr].astype(np.float32)
    ok = np.ones_like(lung)                                        # voxels whose source lies inside the moving image for every field
    W = {}
    for name, d in F.items():
        sc = np.stack([zz + lo[0] + d[0] / sp[0], yy + lo[1] + d[1] / sp[1], xx + lo[2] + d[2] / sp[2]], 0)
        for i in range(3): ok &= (sc[i] >= 0) & (sc[i] <= full_shape[i] - 1)
        W[name] = map_coordinates(m.astype(np.float32), sc, order=1, mode="nearest"); ok &= W[name] > -1015
    cl = lambda v: np.clip(v, -200, 300)
    for name, d in F.items():
        ds = lambda p: np.stack([samp(d[i], p) for i in range(3)], 1)
        j = ds(surf + 5 * n / sp) - ds(surf - 5 * n / sp); jn = (j * n).sum(1); jt = np.linalg.norm(j - jn[:, None] * n, axis=1); mag = np.linalg.norm(d, axis=0); r = {}
        for q, R in enumerate(REG):
            s = lab == q; b = near == q
            r[R] = dict(tan=float(np.median(jt[s])), nrm=float(np.median(np.abs(jn[s]))), nrm_signed=float(np.median(jn[s])), u_out=float(mag[band & b].mean()), u_in=float(mag[(di > 5) & (di <= 15) & lung & b].mean()))
        w = W[name]; M = bw & ok; x, y = (w > 200) & M, bf & M
        r["bone_dice"] = float(2 * (x & y).sum() / max(1, x.sum() + y.sum())); r["wall_mae"] = float(np.abs(cl(w) - cl(f))[band & ok & (near == 0)].mean()); res[name] = r
    res["_info"] = dict(axcodes=ax, caudal=caudal, fractions={R: float((lab == q).mean()) for q, R in enumerate(REG)}, n=len(surf), bone_vox=int((bf & bw & ok).sum()), hu=[float(f.min()), float(f.max())], empty=int(empty.sum()))
    if len(sys.argv) > 1:
        np.savez_compressed(f"/tmp/slipview_{c}.npz", f=np.clip(f, -1000, 500).astype(np.int16)[:, lung.shape[1] // 2], near=np.where(do <= 15, near, -1)[:, lung.shape[1] // 2], lung=lung[:, lung.shape[1] // 2])
    return tag, res


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex: R = dict(ex.map(case, (1, 2, 3)))
    OUT.write_text(json.dumps(R, indent=1))
    for t, r in R.items():
        print(t, r["_info"])
        for k, v in r.items():
            if k != "_info": print(f"  {k:12s} bone {v['bone_dice']:.3f} wallMAE {v['wall_mae']:.1f} | " + " | ".join(f"{R_[:5]} tan {v[R_]['tan']:.2f} nrm {v[R_]['nrm']:.2f} ({v[R_]['nrm_signed']:+.2f}) out {v[R_]['u_out']:.1f} in {v[R_]['u_in']:.1f}" for R_ in REG))
    print("SLIP_ANALYSIS_DONE")
