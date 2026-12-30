"""load() and the metrics of evaluate() in ldq_eval_remote.py, importable without running the experiment."""
import numpy as np
from scipy.ndimage import distance_transform_edt as edt, map_coordinates
from metrics_l2r import compute_regularity_metrics


def load(p):
    z = np.load(p); c = dict(tag=p.stem, f=z["f"].astype(np.float32), m=z["m"].astype(np.float32), fm=z["f_mask"].astype(np.float32), mm=z["m_mask"].astype(np.float32), lf=z["lf"].astype(np.float64), lm=z["lm"].astype(np.float64), sp=z["spacing"].astype(np.float64))
    i = edt(c["fm"] > .5, sampling=c["sp"]); o = edt(c["fm"] < .5, sampling=c["sp"]); c["depth"] = map_coordinates(i, c["lf"].T, order=1, mode="nearest"); c["shell"] = (o >= 5) & (o <= 25); return c


def errors(c, d):
    s = c["sp"][:, None]; p = np.stack([map_coordinates(d[k], c["lf"].T, order=1, mode="nearest") for k in range(3)])
    return np.linalg.norm((c["lf"].T * s + p) - c["lm"].T * s, axis=0)


def metrics(c, d):
    s = c["sp"][:, None]; e = errors(c, d); q = c["depth"]
    g = np.stack(np.meshgrid(*[np.arange(n) for n in d.shape[1:]], indexing="ij")).astype(np.float32) + d / s[..., None, None]
    bone = map_coordinates((c["m"] > 200).astype(np.float32), [g[k][c["shell"]] for k in range(3)], order=1, mode="constant") >= .5; fb = c["f"][c["shell"]] > 200
    band = lambda a, b: float(e[(q >= a) & (q < b)].mean()) if ((q >= a) & (q < b)).any() else None
    return dict(TRE_mean_mm=float(e.mean()), TRE_median_mm=float(np.median(e)), TRE_p90_mm=float(np.percentile(e, 90)), n=int(len(e)),
                TRE_0_10_mm=band(0, 10), TRE_10_20_mm=band(10, 20), TRE_20_mm=band(20, 1e9),
                bone_dice=float(2 * (bone & fb).sum() / max(bone.sum() + fb.sum(), 1)), **compute_regularity_metrics(d, tuple(float(x) for x in c["sp"]), lung_mask=c["fm"]))
