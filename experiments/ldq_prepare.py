"""Convert the Lung-DIR-QA pairs (Criscuolo et al., Med Phys 2024, Zenodo 8200423, CC BY 4.0) to the grid of the other CT data.

For each pair: HU = value - 1000, resampling to 1.5 mm, automatic lung masks, and a crop of 224 x 192 x 224 voxels (larger only if the
lungs do not fit) centred on the lung bounding box of each image, because the files carry no common coordinate system. The scan with
the smaller lung volume is the fixed image, as in LungCT and NLST. Every method receives the same images and masks.
Usage: ldq_prepare.py <folder with the .nii/.txt files> <output folder> [case ...]
"""
import json, os, site, struct, sys, time
sys.path.append(site.getusersitepackages()); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates
from lung_mask_truncation import lung_mask_ct
SP, BASE, MARGIN = 1.5, np.array([224, 192, 224]), 6
OFFSET = np.array([0.0, 0.0, -1.0])       # index convention of the landmark files, from the brightness of the vessels (all cases agree)


def read(p):
    h = open(p, "rb").read(352); dim = struct.unpack("<8h", h[40:56]); pd = struct.unpack("<8f", h[76:108]); dt = {4: "<i2", 16: "<f4", 512: "<u2", 64: "<f8", 8: "<i4"}[struct.unpack("<h", h[70:72])[0]]
    return np.memmap(p, dt, "r", int(struct.unpack("<f", h[108:112])[0]), tuple(dim[1:4]), order="F"), np.array(pd[1:4], float)


def resample(a, z):
    v = np.asarray(a, np.float32) - 1000.0
    for ax in range(3):
        n = int(np.floor((v.shape[ax] - 1) * z[ax] / SP)) + 1; v = gaussian_filter1d(v, 0.42 * SP / z[ax], axis=ax, mode="nearest", truncate=3)
        x = np.arange(n) * SP / z[ax]; i = np.minimum(np.floor(x).astype(int), v.shape[ax] - 2); w = (x - i).astype(np.float32).reshape([-1 if k == ax else 1 for k in range(3)])
        v = np.take(v, i, ax) * (1 - w) + np.take(v, i + 1, ax) * w
    return v[::-1, ::-1].transpose(2, 1, 0)   # z to superior, y to posterior, x to the patient's left; the files run to anterior and to the right


def crop(v, start, shape, fill):
    out = np.full(shape, fill, np.float32); s = [max(q, 0) for q in start]; e = [min(q + n, m) for q, n, m in zip(start, shape, v.shape)]
    out[tuple(slice(a - q, b - q) for a, b, q in zip(s, e, start))] = v[tuple(slice(a, b) for a, b in zip(s, e))]
    return out


def case(c, src, dst):
    t = time.time(); im = []
    for k in (1, 2):
        a, z = read(f"{src}/case{c}_image{k}.nii"); v = resample(a, z); m, info = lung_mask_ct(v, True, hole_limit=0.03, in_body=True); L = np.loadtxt(f"{src}/case{c}_landmarks{k}.txt", delimiter=",")
        b = np.array([(q.min(), q.max()) for q in np.where(m > .5)]); im.append(dict(v=v, m=m, L=np.abs(np.array([v.shape[2] - 1, v.shape[1] - 1, 0]) - (L + OFFSET) * z / SP)[:, ::-1], b=b, vol=float(m.sum() * SP ** 3 / 1e6), z=z, info=info))
    n = min(len(im[0]["L"]), len(im[1]["L"])); same = len(im[0]["L"]) == len(im[1]["L"])
    f, g = (0, 1) if im[0]["vol"] <= im[1]["vol"] else (1, 0); need = np.max([i["b"][:, 1] - i["b"][:, 0] + 1 for i in im], 0) + 2 * MARGIN; shape = np.maximum(BASE, (np.ceil(need / 16) * 16).astype(int)); out = {}
    for nm, i in (("f", im[f]), ("m", im[g])):
        st = np.round(i["b"].mean(1) - (shape - 1) / 2).astype(int); out[nm] = np.clip(np.round(crop(i["v"], st, shape, -1000.0)), -1024, 3071).astype(np.int16); out[nm + "_mask"] = crop(i["m"], st, shape, 0).astype(np.uint8); out["l" + nm] = (i["L"] - st).astype(np.float32)
    inside = [float(np.mean(map_coordinates(out[q + "_mask"].astype(np.float32), out["l" + q].T, order=0, mode="constant"))) for q in "fm"]
    d = np.linalg.norm((out["lf"] - out["lm"]) * SP, axis=1) if same else np.array([np.nan])
    rec = dict(case=c, fixed_image=f + 1, shape=[int(q) for q in shape], n_landmarks=n, counts_agree=same, volume_fixed_L=im[f]["vol"], volume_moving_L=im[g]["vol"], landmarks_in_mask_fixed=inside[0], landmarks_in_mask_moving=inside[1], initial_error_mm=float(d.mean()), truncated_slices=[im[f]["info"]["slices_with_truncated_lung"], im[g]["info"]["slices_with_truncated_lung"]], voxel_mm=[im[f]["z"].round(3).tolist(), im[g]["z"].round(3).tolist()], seconds=round(time.time() - t))
    np.savez_compressed(f"{dst}/case{c:02d}.npz", spacing=np.array([SP] * 3, np.float32), **out); json.dump(rec, open(f"{dst}/case{c:02d}.json", "w")); print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    src, dst = sys.argv[1:3]; os.makedirs(dst, exist_ok=True)
    for c in ([int(q) for q in sys.argv[3:]] or range(1, 31)):
        if not os.path.exists(f"{dst}/case{c:02d}.json") and all(os.path.exists(f"{src}/case{c}_image{k}.nii") for k in (1, 2)): case(c, src, dst)
