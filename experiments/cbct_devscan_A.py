"""Plan A: refine-stage config scan on ThoraxCBCT fold-A tuning patients (0000-0002, 6 pairs) ONLY.

All candidates keep the trained prior and the end diffeomorphic polish. We vary only the
refinement coupling: MIND data-term weight and the tethering-to-prior strength. A candidate that
returns the prior displacement followed by the existing polish is also scored.

Pre-registered selection rule (written here BEFORE B/C are ever touched):
  among candidates with body-region NDV == 0 on all 6 dev pairs, pick the one with the lowest
  mean per-pair TRE. The winning config name is written to cbct_devscan_A.json["winner"]. B/C are
  then run unchanged with that single config. No per-patient or per-fold tuning on B/C.

Writes ONLY /path/to/bioslide_workspace/results_official/cbct_devscan_A.json
"""
import inspect, json, sys, time
from pathlib import Path
import numpy as np, torch

R = Path("/path/to/bioslide_workspace"); sys.path[:0] = [str(R / "src"), str(R / "tools_official")]
import train_bioslide as TB
from metrics_l2r import compute_regularity_metrics, compute_tre_mm
from train_bioslide import extract_body_and_lung_masks, load_nifti_zyx, normalize_ct
from cbct_6pair_ablations_remote import _load_cbct_prior_readonly

TBp = R / "data/thoraxcbct/unpacked/ThoraxCBCT"
OUT = R / "results_official" / "cbct_devscan_A.json"
say = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)


def sub1(s, a, b):
    assert s.count(a) == 1, (a, s.count(a)); return s.replace(a, b)


# Patch register_pair_bioslide with refinement knobs read from TB.CFG at call time.
TB.CFG = {}
s = inspect.getsource(TB.register_pair_bioslide)
s = sub1(s, "w_mind_eff = 0.14", "w_mind_eff = CFG.get('w_mind_eff', 0.14)")
s = sub1(s, "teth_w = 420.0", "teth_w = CFG.get('teth_w', 420.0)")
# prior_polish: after u_tgt_2 is formed, optionally return prior field passed through the end polish.
s = sub1(
    s,
    "            u_tgt_g = F.interpolate(u_tgt_2, size=(Zg, Yg, Xg)",
    "            if CFG.get('prior_polish'):\n"
    "                _p = F.interpolate(u_tgt_2, size=(Z, Y, X), mode='trilinear', align_corners=True)[0].detach().cpu().numpy()\n"
    "                _dmm = (_p * L_half.cpu().numpy().reshape(3, 1, 1, 1)).astype(np.float32)\n"
    "                _dmm = enforce_exact_1x_diffeomorphic_polish(_dmm, spacing_zyx, mask_np=body_f, min_det_target=0.14)\n"
    "                return _dmm, {'runtime_s': float(time.time() - t0)}\n"
    "            u_tgt_g = F.interpolate(u_tgt_2, size=(Zg, Yg, Xg)",
)
exec(compile(s, "register_pair_patched", "exec"), TB.__dict__)

CANDS = {
    "A0_full": {},
    "A1_mind0": {"w_mind_eff": 0.0},
    "A2_tether2x": {"teth_w": 840.0},
    "A3_mind0_tether2x": {"w_mind_eff": 0.0, "teth_w": 840.0},
    "A4_prior_polish": {"prior_polish": 1},
}
PAIRS = [(f"{s:04d}", m, k) for s in range(3) for m, k in (("0001", "keypoints01Tr"), ("0002", "keypoints02Tr"))]


def load(sid, mod, kd):
    f_v, sp, _ = load_nifti_zyx(TBp / "imagesTr" / f"ThoraxCBCT_{sid}_{mod}.nii.gz")
    m_v, _, _ = load_nifti_zyx(TBp / "imagesTr" / f"ThoraxCBCT_{sid}_0000.nii.gz")
    kf = np.loadtxt(str(TBp / kd / f"ThoraxCBCT_{sid}_{mod}.csv"), delimiter=",")[:, ::-1].copy()
    km = np.loadtxt(str(TBp / kd / f"ThoraxCBCT_{sid}_0000.csv"), delimiter=",")[:, ::-1].copy()
    return f_v, m_v, sp, kf, km


def main():
    dev = torch.device("cuda")
    prior = _load_cbct_prior_readonly(R / "checkpoints", dev)  # fold-A prior (paper's 0003-0010 training)
    assert prior.base_global_net is not None
    data = json.loads(OUT.read_text()) if OUT.exists() else {"per_pair": {}}
    for sid, mod, kd in PAIRS:
        tag = f"ThoraxCBCT_{sid}_{mod[-2:]}"
        f_v, m_v, sp, kf, km = load(sid, mod, kd)
        fn, ff = normalize_ct(f_v); body, _ = extract_body_and_lung_masks(f_v, fn, ff)
        cur = data["per_pair"].setdefault(tag, {})
        for name, cfg in CANDS.items():
            if name in cur:
                say("skip", tag, name, f"{cur[name]['TRE_mean_mm']:.3f}"); continue
            TB.CFG.clear(); TB.CFG.update(cfg); t = time.time()
            d, _ = TB.register_pair_bioslide(f_v, m_v, sp, fixed_mask=None, num_gaussians=640, steps=180, seed=42, cbct_prior_net=prior)
            TB.CFG.clear()
            r = {**compute_tre_mm(kf, km, d, sp), **compute_regularity_metrics(d, sp, lung_mask=body), "runtime_s": time.time() - t}
            cur[name] = r; OUT.write_text(json.dumps(data, indent=1))
            say(tag, name, f"TRE {r['TRE_mean_mm']:.3f} med {r['TRE_median_mm']:.2f} p90 {r['TRE_p90_mm']:.2f} NDV {r['NDV_pct']:.5f} minJ {r['min_detJ']:.3f} {r['runtime_s']:.0f}s")
            del d; torch.cuda.empty_cache()

    # Pre-registered selection on the 6 dev pairs
    rank = {}
    for name in CANDS:
        rs = [data["per_pair"][f"ThoraxCBCT_{s:04d}_{m[-2:]}"][name] for s, m, _ in [(int(p[0]), p[1], p[2]) for p in PAIRS]]
        max_ndv = max(x["NDV_pct"] for x in rs); mean_tre = float(np.mean([x["TRE_mean_mm"] for x in rs]))
        rank[name] = {"mean_tre": mean_tre, "max_ndv": max_ndv}
        say("RANK", name, f"mean_tre {mean_tre:.3f} max_ndv {max_ndv:.5f}")
    eligible = {n: v["mean_tre"] for n, v in rank.items() if v["max_ndv"] == 0.0}
    winner = min(eligible, key=eligible.get) if eligible else min(rank, key=lambda n: rank[n]["mean_tre"])
    data["rank"] = rank; data["winner"] = winner
    data["winner_cfg"] = CANDS[winner]; data["rule"] = "min mean dev TRE among body-NDV==0 configs"
    OUT.write_text(json.dumps(data, indent=1))
    say("WINNER", winner, CANDS[winner], "DEVSCAN_DONE")


if __name__ == "__main__":
    main()
