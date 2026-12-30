"""Automatic lung mask that also handles lungs cut by the anterior/posterior image border.

`extract_unsupervised_lung_mask_ct` removes, slice by slice, every air component that touches the first or
last image row. A lung cut by that border is removed with the outside air. Here a component that touches the
border only through the first/last row (never the side columns next to the corners, as outside air does) is
kept when it overlaps the lung already accepted in the neighbouring slice.

Without `hole_limit` all other steps are unchanged, so the result is identical whenever no lung touches the border. This is
the setting for LungCT and NLST. Where two lungs touch in front of and behind the heart they form a ring, and hole filling
adds the whole mediastinum. With `hole_limit`, holes larger than this share of the lung area of the slice stay open. The value
0.03 gave the highest mean Dice on the 60 LungCT volumes (0.971 without limit, 0.974 with it) and is used for Lung-DIR-QA.
With `in_body=True` (Lung-DIR-QA, whose images show the couch) an air region of a slice also has to lie with at least 80 % of its
area in the convex hull of the body, the largest soft-tissue object after an opening. This removes couch foam and air beside the body.
"""
import sys
import numpy as np
from scipy.ndimage import binary_closing, binary_fill_holes, binary_opening, label
from scipy.spatial import ConvexHull

sys.path.insert(0, "/path/to/bioslide_workspace/src")
from train_bioslide import extract_body_and_lung_masks, normalize_ct  # noqa: E402

OVERLAP = 0.5  # share of the smaller region that has to coincide in the neighbouring slice


def fill_holes(m, limit):
    f = binary_fill_holes(m)
    if limit is None:
        return f
    l, n = label(f & ~m)
    if n:
        big = np.bincount(l.ravel()) > limit * np.count_nonzero(m)
        big[0] = False
        f &= ~big[l]
    return f


def body_hulls(hu, valid):
    """Half-planes of the convex hull of the body in every slice."""
    t = np.stack([binary_opening(q, iterations=3) for q in (hu > -340.0) & valid[:, None, None]])
    l, n = label(t)
    if not n:
        return [None] * len(hu)
    c = np.bincount(l.ravel())
    c[0] = 0
    out = []
    for q in l == c.argmax():
        y, x = np.where(q)
        ok = len(y) > 50 and np.ptp(y) > 3 and np.ptp(x) > 3
        out.append(ConvexHull(np.stack([y, x], 1).astype(float)).equations if ok else None)
    return out


def outside(l, n, eq, share=0.8):
    """Labels of the regions of a slice that lie with less than `share` of their area in the hull."""
    y, x = np.where(l)
    k = l[y, x]
    a = np.bincount(k, minlength=n + 1).astype(float)
    if eq is None:
        return np.where(a > 0)[0]
    i = np.ones(len(y), bool)
    for ay, ax, b in eq:
        i &= ay * y + ax * x + b <= 1.0
    r = np.bincount(k, weights=i, minlength=n + 1) / np.maximum(a, 1)
    return np.where((a > 0) & (r < share))[0]


def lung_mask_ct(vol_raw, return_info=False, hole_limit=None, in_body=False):
    v = vol_raw.astype(np.float32, copy=False)
    valid = (v.max(axis=(1, 2)) - v.min(axis=(1, 2))) > 1e-3
    if not valid.any():
        return np.zeros_like(v)
    p95, p05 = np.percentile(v[valid], 95.0), np.percentile(v[valid], 5.0)
    hu = (v - 1024.0) if (p95 > 500.0 and p05 >= -50.0) else v
    Z = hu.shape[0]
    air = (hu <= -340.0) & valid[:, None, None]
    keep = np.zeros_like(air)
    cand = [None] * Z
    hull = body_hulls(hu, valid) if in_body else None
    for z in np.where(valid)[0]:
        l, n = label(air[z])
        if n == 0:
            continue
        side = np.unique(l[[0, 1, 2, -3, -2, -1]][:, [0, -1]])
        if in_body:
            side = np.union1d(side, outside(l, n, hull[z]))
        row = np.setdiff1d(np.unique(l[[0, -1]]), side)
        k = np.ones(n + 1, bool)
        k[0] = False
        k[side] = False
        k[row] = False
        keep[z] = k[l]
        cand[z] = [l == c for c in row if c > 0]
    n_added = 0
    changed = True
    while changed:
        changed = False
        for order, step in ((range(1, Z), -1), (range(Z - 2, -1, -1), 1)):
            for z in order:
                for c in list(cand[z] or ()):
                    ref = keep[z + step]
                    a = int(np.count_nonzero(c & ref))
                    if a and a >= OVERLAP * min(np.count_nonzero(c), np.count_nonzero(ref)):
                        keep[z] |= c
                        cand[z] = [q for q in cand[z] if q is not c]
                        n_added += 1
                        changed = True
    lung = np.zeros_like(air)
    for z in range(Z):
        if keep[z].any():
            lung[z] = fill_holes(binary_closing(keep[z], iterations=3), hole_limit)
    l3, n3 = label(lung)
    if n3:
        cnt = np.bincount(l3.ravel())
        cnt[0] = 0
        top = np.argsort(cnt)[::-1][:2]
        k3 = np.zeros(n3 + 1, bool)
        for t in top:
            if cnt[t] > 0.05 * cnt[top[0]]:
                k3[t] = True
        lung = binary_fill_holes(binary_closing(k3[l3], iterations=2))
    if np.count_nonzero(lung) < 1000:
        fn, ff = normalize_ct(v, extrapolate_fov=False)
        lung = extract_body_and_lung_masks(v, fn, ff)[1] > 0.5
    lung = lung.astype(np.float32)
    return (lung, {"slices_with_truncated_lung": n_added}) if return_info else lung
