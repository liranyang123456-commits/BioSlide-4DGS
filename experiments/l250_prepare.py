"""Convert public Lung250M-4B validation pairs (Falta et al., NeurIPS 2023, CC BY) to the npz format of ldq_prepare.py.

Both images of a pair share one grid in Lung250M-4B (1 mm). Steps: reorientation to the convention of ldq_prepare.py
(array (z, y, x); z to superior, y to posterior, x to the patient's left), resampling to 1.5 mm with the same filter,
automatic lung masks with lung_mask_ct(hole_limit=0.03, in_body=True) as on Lung-DIR-QA, and ONE crop of
224 x 192 x 224 (larger if needed) shared by both images and centred on the union of the two lung boxes.
The image with the smaller lung volume is the fixed image, as in LungCT, NLST and Lung-DIR-QA; landmark columns
are swapped with it. Landmarks: lms_validation.pth, [N, 6] voxel indices (x, y, z) of image _1 then image _2.
The index convention is checked against vessel brightness (offset grid search, reported, not applied unless needed).
Usage: l250_prepare.py <folder with case_XXX_{1,2}.nii.gz and lms_validation.pth> <out> [case ...]
"""
import json, os, sys, time
_H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [p for p in ("/path/to/bioslide_workspace/src", "/path/to/bioslide_workspace/tools_official", os.environ.get("BIOSLIDE_TOOLS", ""), os.environ.get("BIOSLIDE_SRC", "")) if p]
import numpy as np, nibabel as nib, torch
from scipy.ndimage import gaussian_filter1d, map_coordinates
from lung_mask_truncation import lung_mask_ct
SP, BASE, MARGIN = 1.5, np.array([224, 192, 224]), 6


def resample_canon(img):
    """-> volume (z, y, x) in HU at 1.5 mm, and a function mapping original voxel indices (i, j, k) to its indices."""
    A = img.affine; a = np.asarray(img.dataobj, np.float32)
    ornt = nib.orientations.io_orientation(A); can = nib.orientations.apply_orientation(a, ornt)      # RAS: i->R, j->A, k->S
    Ac = img.as_reoriented(ornt).affine; zc = np.sqrt((Ac[:3, :3] ** 2).sum(0))
    v = can.astype(np.float32)
    for ax in range(3):
        n = int(np.floor((v.shape[ax] - 1) * zc[ax] / SP)) + 1; v = gaussian_filter1d(v, 0.42 * SP / zc[ax], axis=ax, mode="nearest", truncate=3)
        x = np.arange(n) * SP / zc[ax]; i = np.minimum(np.floor(x).astype(int), v.shape[ax] - 2); w = (x - i).astype(np.float32).reshape([-1 if k == ax else 1 for k in range(3)])
        v = np.take(v, i, ax) * (1 - w) + np.take(v, i + 1, ax) * w
    shp = v.shape; out = v[::-1, ::-1].transpose(2, 1, 0).copy()      # R->L, A->P, then (z, y, x)

    def idx(p_ijk):
        w = (A @ np.c_[p_ijk, np.ones(len(p_ijk))].T)[:3]; c = (np.linalg.inv(Ac) @ np.r_[w, np.ones((1, w.shape[1]))])[:3].T   # canonical voxel
        c = c * zc / SP; c[:, 0] = shp[0] - 1 - c[:, 0]; c[:, 1] = shp[1] - 1 - c[:, 1]
        return c[:, ::-1]                                                    # (z, y, x)
    return out, idx, zc


def crop(v, start, shape, fill):
    out = np.full(shape, fill, np.float32); s = [max(q, 0) for q in start]; e = [min(q + n, m) for q, n, m in zip(start, shape, v.shape)]
    out[tuple(slice(a - q, b - q) for a, b, q in zip(s, e, start))] = v[tuple(slice(a, b) for a, b in zip(s, e))]
    return out


def brightness(v, L, mask):
    """mean HU at the landmarks for index offsets -1..1 (step 0.5) along each axis, inside the lung."""
    best = {}
    for ax in range(3):
        r = []
        for o in (-1.0, -0.5, 0.0, 0.5, 1.0):
            q = L.copy(); q[:, ax] += o; r.append(float(map_coordinates(v, q.T, order=1, mode="nearest").mean()))
        best["zyx"[ax]] = dict(zip(("-1", "-0.5", "0", "+0.5", "+1"), [round(x, 1) for x in r]))
    return best


def case(c, src, dst, LMS):
    t = time.time(); im = []
    lm = LMS[str(c)].numpy().astype(np.float64)
    for k in (1, 2):
        img = nib.load(f"{src}/case_{c:03d}_{k}.nii.gz"); v, idx, zc = resample_canon(img)
        if v.min() >= 0 and np.percentile(v, 5) > 500: v = v - 1024.0           # unsigned storage -> HU (checked, reported)
        m, info = lung_mask_ct(v, True, hole_limit=0.03, in_body=True)
        L = idx(lm[:, 0:3] if k == 1 else lm[:, 3:6])
        b = np.array([(q.min(), q.max()) for q in np.where(m > .5)])
        im.append(dict(v=v, m=m, L=L, b=b, vol=float(m.sum() * SP ** 3 / 1e6), zc=zc.round(3).tolist(), info=info))
    assert im[0]["v"].shape == im[1]["v"].shape, "pair images are not on one grid"
    f, g = (0, 1) if im[0]["vol"] <= im[1]["vol"] else (1, 0)
    lo = np.minimum(im[0]["b"][:, 0], im[1]["b"][:, 0]); hi = np.maximum(im[0]["b"][:, 1], im[1]["b"][:, 1])
    shape = np.maximum(BASE, (np.ceil((hi - lo + 1 + 2 * MARGIN) / 16) * 16).astype(int)); st = np.round((lo + hi) / 2 - (shape - 1) / 2).astype(int); out = {}
    for nm, i in (("f", im[f]), ("m", im[g])):
        out[nm] = np.clip(np.round(crop(i["v"], st, shape, -1000.0)), -1024, 3071).astype(np.int16); out[nm + "_mask"] = crop(i["m"], st, shape, 0).astype(np.uint8); out["l" + nm] = (i["L"] - st).astype(np.float32)
    inside = [float(np.mean(map_coordinates(out[q + "_mask"].astype(np.float32), out["l" + q].T, order=0, mode="constant"))) for q in "fm"]
    d = np.linalg.norm((out["lf"] - out["lm"]) * SP, axis=1)
    rec = dict(case=c, fixed_image=f + 1, shape=[int(q) for q in shape], n_landmarks=int(len(lm)), volume_fixed_L=im[f]["vol"], volume_moving_L=im[g]["vol"],
               landmarks_in_mask_fixed=inside[0], landmarks_in_mask_moving=inside[1], initial_error_mm=float(d.mean()), voxel_mm=im[f]["zc"],
               hu_range=[float(out["f"].min()), float(out["f"].max())], brightness_fixed=brightness(out["f"].astype(np.float32), out["lf"].astype(np.float64), out["f_mask"]),
               truncated_slices=[im[f]["info"].get("slices_with_truncated_lung"), im[g]["info"].get("slices_with_truncated_lung")], seconds=round(time.time() - t))
    np.savez_compressed(f"{dst}/case{c:03d}.npz", spacing=np.array([SP] * 3, np.float32), **out); json.dump(rec, open(f"{dst}/case{c:03d}.json", "w")); print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    src, dst = sys.argv[1:3]; os.makedirs(dst, exist_ok=True)
    LMS = torch.load(f"{src}/lms_validation.pth", weights_only=True)
    for c in ([int(q) for q in sys.argv[3:]] or [94, 97] + list(range(114, 124))):
        if not os.path.exists(f"{dst}/case{c:03d}.json"): case(c, src, dst, LMS)
