"""GaussianDIR (unmodified official worker) as nine independent registrations per 4D-CT cycle, first cycle of each patient.

Same volumes, automatic lung masks and metric functions as the other 4D-CT experiments; the fixed-image mask is the
automatic lung mask of phase 0. Output: results_official/4dct_gaussiandir.json
"""
import json, os, subprocess, sys, tempfile, time
from pathlib import Path
T_ = "/path/to/bioslide_workspace/tools_official"
src = open(f"{T_}/convexadam_periodic_fit_remote.py").read().split("res = json.loads(OUT.read_text())")[0]
exec(compile(src, "pf_shared", "exec"))          # load_ds2, lung_mask, evaluate, T, UNP, log
OUT = Path("/path/to/bioslide_workspace/results_official/" + ("4dct_six_gaussiandir.json" if SIX else "4dct_gaussiandir.json"))
CACHE = Path("/path/to/bioslide_workspace/results_official/tmp_gdir4d"); CACHE.mkdir(exist_ok=True)


def pair(fn, mn, mask, sp):
    while torch.cuda.mem_get_info()[0] / 1024 ** 3 < 3.0:
        time.sleep(15)
    with tempfile.TemporaryDirectory(prefix="gdir4d_") as td:
        np.save(f"{td}/f.npy", fn); np.save(f"{td}/m.npy", mn); np.save(f"{td}/mask.npy", mask); np.save(f"{td}/spacing_zyx.npy", np.asarray(sp, np.float64))
        r = subprocess.run([sys.executable, f"{T_}/gaussiandir_official_worker.py", td], cwd="/path/to/bioslide_workspace/repos/GaussianDIR", capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stdout[-800:] + r.stderr[-1500:])
        return (np.load(f"{td}/u_vox_zyx.npy") * np.asarray(sp, np.float32).reshape(3, 1, 1, 1)).astype(np.float32), float(open(f"{td}/time.txt").read().split()[0])


res = json.loads(OUT.read_text()) if OUT.exists() else {}
with ThreadPoolExecutor(5) as pool:
    for pid in os.environ.get("PIDS", "P112,P107,P113").split(","):
        if pid in res:
            continue
        loaded = list(pool.map(load_ds2, [UNP / pid / f"MP1_ph{p}_masked.mha" for p in range(T)]))
        vols, sp = [v for v, _ in loaded], loaded[0][1]
        masks = list(pool.map(lung_mask, vols)); nv = [x.astype(np.float32) for x, _ in pool.map(lambda v: normalize_ct(v, extrapolate_fov=True), vols)]
        d, rt = [np.zeros((3,) + vols[0].shape, np.float32)], []
        for t in range(1, T):
            c = CACHE / f"{pid}_{t}.npy"
            if c.exists():
                d.append(np.load(c)); continue
            u, s = pair(nv[0], nv[t], masks[0], sp); np.save(c, u); d.append(u); rt.append(s); log(pid, "phase", t, f"{s:.0f}s")
        CUR["key"] = f"{pid}_MP1"
        res[pid] = {**evaluate(np.stack(d), masks, sp, pool), "runtime_s": float(np.sum(rt))}
        OUT.write_text(json.dumps(res, indent=1)); log("[DONE]", pid, res[pid])
log("GDIR4D_DONE")
