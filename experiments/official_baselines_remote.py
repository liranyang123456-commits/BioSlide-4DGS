"""Official-protocol baseline re-runs for the BioSlide-4DGS CMPB revision (2026-12-21).

Writes ONLY new files (never overwrites the original results):
    /path/to/bioslide_workspace/results_official/{lungct,cbct,4dct}_official_baselines.json
    /path/to/bioslide_workspace/checkpoints_official/*.pt
    /path/to/bioslide_workspace/logs/official_*.log

Protocol (taken from the authors' public training scripts in /path/to/bioslide_workspace/repos):
  * VoxelMorph  (train.py / config.py): Adam lr 4e-4, NCC(9^3) + alpha * grad-l2, alpha = 1.0 ("recommend 1.0 for ncc")
  * TransMorph  (train_TransMorph.py): Adam(amsgrad) lr 1e-4 with poly decay; we use the NCC variant
                (NCC_vxm + 1.0 * Grad3d-l2), the configuration the authors use for inter-patient NCC training
  * CorrMLP     (train.py): Adam lr 1e-4, NCC(9^3) + 1.0 * Grad-l2
  * LapIRN      (Train_LapIRN_diff.py, diffeomorphic variant used in the paper): progressive lvl1 -> lvl2 -> lvl3,
                Adam lr 1e-4, NCC(win 3) / multi-res NCC(5,2) / multi-res NCC(7,3), smooth = 3.5, freeze_step 2000
  * IDIR        (models.py + run.py DIRLab example): SIREN [3,256,256,256,3], omega 32, lr 1e-5, batch 10000,
                2500 epochs, global NCC, bending regularisation alpha 10, coordinates sampled inside fixed mask
  * convexAdam  LungCT: the authors' own Learn2Reg-2021 lung configuration (l2r_2021_convexAdam_task2_docker.py:
                grid_sp 4, disp_hw 6, lambda 0.65, 50 Adam iterations, 3x3 smoothing);
                ThoraxCBCT: self-configuring search (convex_adam_MIND.py) over lambda {0.75,1.25}, grid_sp {4,6},
                disp_hw {4,6}, niter {40,80}, smooth {0,3,5}, selected by keypoint TRE on TRAINING subjects 0003..0005
  * ThoraxCBCT deep nets: the official NCC objectives are mono-modal, so the cross-modal objective of the original
                run is kept (keypoint smooth-L1 + 0.35 MIND-SSD + diffusion, same supervision as BioSlide's prior),
                with each network's official learning rate and the enlarged iteration budget.

Numerical safeguards (added after a first run diverged): see STAB below.
Iteration budgets: the official schedules (15k-120k iterations on brain MRI) are reduced to a fixed per-method
budget that fits in the shared GPU; the budget is logged in the JSON so the manuscript can report it exactly.
Training data: LungCT = 17 labelled training pairs case_004..020 + 10 unlabelled test-set pairs case_021..030
(unsupervised losses need no labels); ThoraxCBCT = 16 pairs from subjects 0003..0010.
Evaluation code (metrics, masks, splits) is identical to the original run_m2_full_experiments.py.
"""
import json
import os
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import map_coordinates

sys.path.insert(0, "/path/to/bioslide_workspace/src")
from baselines_m2 import (  # noqa: E402
    REPOS_ROOT,
    train_deep_baseline_disjoint,
    _ensure_repo_paths,
    _load_module_from_file,
    build_official_deep_registrator,
    forward_deep_flow_zyx_vox,
    infer_deep_baseline_pair,
    register_pair_convex_adam,
    warp_with_voxel_flow,
    DEEP_WORK_SHAPES,
)
from metrics_l2r import (  # noqa: E402
    compute_dice,
    compute_regularity_metrics,
    compute_surface_distances_mm,
    compute_tre_mm,
    extract_costophrenic_roi_mask,
)
from train_bioslide import extract_body_and_lung_masks, load_nifti_zyx, normalize_ct  # noqa: E402

STAGE = os.environ.get("OFF_STAGE", "all")
SMOKE = os.environ.get("OFF_SMOKE", "0") == "1"
ITERS = int(os.environ.get("OFF_ITERS", "6000"))           # per deep network (LapIRN: split 1:1:2 over levels)
IDIR_EPOCHS = int(os.environ.get("OFF_IDIR_EPOCHS", "2500"))
RES_DIR = Path("/path/to/bioslide_workspace/results_official")
CKPT_DIR = Path("/path/to/bioslide_workspace/checkpoints_official")
RES_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)
DEV = torch.device("cuda")
if SMOKE:
    ITERS, IDIR_EPOCHS = 30, 30

_ensure_repo_paths()
try:
    from models.TransMorph import CONFIGS as _TM_CONFIGS  # same module object used by build_official_deep_registrator
    _TM_CONFIGS["TransMorph"].use_checkpoint = True     # memory only; numerically identical forward/backward
except Exception as _e:  # pragma: no cover
    print("TransMorph checkpointing not enabled:", _e, flush=True)


STAB = "NCC local-variance clamp>=0 and cc<=1, grad-norm clip 2.0, skip non-finite steps (LungCT nets); CBCT nets use the original pipeline (clip 2.0)"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------- official losses
def ncc_local(I, J, win=9, eps=1e-5):
    """VoxelMorph / CorrMLP / TransMorph(NCC_vxm) local squared NCC, returns -mean(cc)."""
    filt = torch.ones((1, 1, win, win, win), device=I.device)
    pad = win // 2
    I2, J2, IJ = I * I, J * J, I * J
    I_sum, J_sum = F.conv3d(I, filt, padding=pad), F.conv3d(J, filt, padding=pad)
    I2_sum, J2_sum, IJ_sum = F.conv3d(I2, filt, padding=pad), F.conv3d(J2, filt, padding=pad), F.conv3d(IJ, filt, padding=pad)
    ws = float(win ** 3)
    u_I, u_J = I_sum / ws, J_sum / ws
    cross = IJ_sum - u_J * I_sum - u_I * J_sum + u_I * u_J * ws
    # Numerical guard (2026-12-21): in float32 the local variances of near-constant regions can round to small
    # negative values, so I_var*J_var+eps can approach 0 and cc explodes (observed: VoxelMorph -> NaN, CorrMLP
    # oscillating).  Clamping variances at 0 and cc at 1 leaves the objective unchanged wherever it is well defined.
    I_var = (I2_sum - 2 * u_I * I_sum + u_I * u_I * ws).clamp(min=0.0)
    J_var = (J2_sum - 2 * u_J * J_sum + u_J * u_J * ws).clamp(min=0.0)
    cc = (cross * cross / (I_var * J_var + eps)).clamp(max=1.0)
    return -torch.mean(cc)


class StepGuard:
    """Skip non-finite steps, clip gradients (same max-norm 2.0 as the original baseline pipeline), log running mean."""

    def __init__(self, tag, name, total, max_bad=50, hist=None):
        self.tag, self.name, self.total, self.max_bad = tag, name, total, max_bad
        self.bad, self.hist, self.t0 = 0, list(hist or []), time.time()

    def step(self, it, loss, params, opt):
        if not torch.isfinite(loss):
            self.bad += 1
            opt.zero_grad(set_to_none=True)
            if self.bad > self.max_bad:
                raise RuntimeError(f"[{self.tag}] {self.name}: >{self.max_bad} consecutive non-finite losses")
            return
        self.bad = 0
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 2.0)
        opt.step()
        self.hist.append(float(loss.item()))
        if it % 250 == 0 or it == self.total - 1:
            m = float(np.mean(self.hist[-250:]))
            flag = "  DIVERGENCE_WARNING" if m > 1.0 else ""
            log(f"[{self.tag}] {self.name} it {it}/{self.total} loss {loss.item():.4f} mean250 {m:.4f} "
                f"({time.time()-self.t0:.0f}s){flag}")


RESUME_EVERY = 500  # iterations between resumable snapshots (shared GPU: jobs may be OOM-killed by other users)


def save_resume(path, **state):
    tmp = Path(str(path) + ".tmp")
    torch.save(state, str(tmp))
    os.replace(str(tmp), str(path))


def grad_l2(flow):
    dz = (flow[:, :, 1:] - flow[:, :, :-1]) ** 2
    dy = (flow[:, :, :, 1:] - flow[:, :, :, :-1]) ** 2
    dx = (flow[:, :, :, :, 1:] - flow[:, :, :, :, :-1]) ** 2
    return (dz.mean() + dy.mean() + dx.mean()) / 3.0


def multires_ncc(I, J, win, scale):
    tot = 0.0
    for i in range(scale):
        tot = tot + ncc_local(I, J, win=win - 2 * i) / (2 ** i)
        if i < scale - 1:
            I = F.avg_pool3d(I, 3, 2, 1, count_include_pad=False)
            J = F.avg_pool3d(J, 3, 2, 1, count_include_pad=False)
    return tot


# ----------------------------------------------------------------------------- data
def lungct_train_pairs():
    """17 labelled (case_004..020) + 10 unlabelled (case_021..030) exp<-insp pairs, HU-consistent with L2R_eval."""
    pairs = []
    for root, ids in [(Path("/path/to/bioslide_workspace/data/lungct/train/training/scans"), range(4, 21)),
                      (Path("/path/to/bioslide_workspace/data/lungct/test/scans"), range(21, 31))]:
        for idx in ids:
            fx, mv = root / f"case_{idx:03d}_exp.nii.gz", root / f"case_{idx:03d}_insp.nii.gz"
            if fx.exists() and mv.exists():
                f_arr = np.transpose(np.asarray(nib.load(str(fx)).get_fdata(), np.float32)[::-1, ::-1, :] - 1024.0, (2, 1, 0)).copy()
                m_arr = np.transpose(np.asarray(nib.load(str(mv)).get_fdata(), np.float32)[::-1, ::-1, :] - 1024.0, (2, 1, 0)).copy()
                pairs.append((f_arr, m_arr))
    return pairs


def cbct_train_pairs():
    tb = Path("/path/to/bioslide_workspace/data/thoraxcbct/unpacked/ThoraxCBCT")
    pairs = []
    for sidx in range(3, 11):
        sid = f"{sidx:04d}"
        m_arr, _, _ = load_nifti_zyx(tb / "imagesTr" / f"ThoraxCBCT_{sid}_0000.nii.gz")
        for mod in ("0001", "0002"):
            fp = tb / "imagesTr" / f"ThoraxCBCT_{sid}_{mod}.nii.gz"
            if fp.exists():
                f_arr, _, _ = load_nifti_zyx(fp)
                pairs.append((f_arr, m_arr))
    return pairs


def normalize_pairs(pairs):
    """normalize_ct once per scan (EDT extrapolation is the slow part), reused for every architecture."""
    out = []
    for f_raw, m_raw in pairs:
        out.append((normalize_ct(f_raw, extrapolate_fov=True)[0], normalize_ct(m_raw, extrapolate_fov=True)[0]))
    return out


def cache_pairs(norm_pairs, ws):
    out = []
    with torch.no_grad():
        for fn, mn in norm_pairs:
            ft = F.interpolate(torch.from_numpy(fn)[None, None].to(DEV), size=ws, mode="trilinear", align_corners=True)
            mt = F.interpolate(torch.from_numpy(mn)[None, None].to(DEV), size=ws, mode="trilinear", align_corners=True)
            out.append((ft.half().cpu(), mt.half().cpu()))
    return out


# ----------------------------------------------------------------------------- deep nets (VXM / TransMorph / CorrMLP)
OFFICIAL_CFG = {
    "VoxelMorph": dict(lr=4e-4, alpha=1.0, win=9, amsgrad=False, poly=False),
    "TransMorph": dict(lr=1e-4, alpha=1.0, win=9, amsgrad=True, poly=True),
    "CorrMLP": dict(lr=1e-4, alpha=1.0, win=9, amsgrad=False, poly=False),
}


def train_simple_official(arch, cached, tag):
    ckpt = CKPT_DIR / f"{tag}_{arch}.pt"
    torch.manual_seed(42)
    np.random.seed(42)
    net = build_official_deep_registrator(arch, DEV)
    if ckpt.exists() and not SMOKE:
        net.load_state_dict(torch.load(str(ckpt), map_location=DEV))
        net.eval()
        log(f"[{tag}] loaded {ckpt.name}")
        return net, {"iterations": ITERS, "cached": True}
    cfg = OFFICIAL_CFG[arch]
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"], amsgrad=cfg["amsgrad"])
    rng = np.random.default_rng(42)
    net.train()
    t0 = time.time()
    resume_p = CKPT_DIR / f"{tag}_{arch}.resume.pt"
    it0, hist, t_prev = 0, [], 0.0
    if resume_p.exists() and not SMOKE:
        st = torch.load(str(resume_p), map_location=DEV, weights_only=False)
        net.load_state_dict(st["net"])
        opt.load_state_dict(st["opt"])
        rng.bit_generator.state = st["rng"]
        it0, hist, t_prev = st["it"] + 1, st["hist"], st.get("elapsed", 0.0)
        log(f"[{tag}] {arch}: resumed from iteration {it0} ({resume_p.name})")
    guard = StepGuard(tag, arch, ITERS, hist=hist)
    for it in range(it0, ITERS):
        if cfg["poly"]:
            for g in opt.param_groups:
                g["lr"] = cfg["lr"] * (1 - it / ITERS) ** 0.9
        ft, mt = cached[int(rng.integers(len(cached)))]
        ft, mt = ft.to(DEV).float(), mt.to(DEV).float()
        if rng.random() < 0.5:  # official repos train on both directions / random pairs; we use both directions
            ft, mt = mt, ft
        flow = forward_deep_flow_zyx_vox(arch, net, ft, mt)
        warped = warp_with_voxel_flow(mt, flow)
        loss = ncc_local(ft, warped, win=cfg["win"]) + cfg["alpha"] * grad_l2(flow)
        guard.step(it, loss, net.parameters(), opt)
        if not SMOKE and (it + 1) % RESUME_EVERY == 0 and it + 1 < ITERS:
            save_resume(resume_p, net=net.state_dict(), opt=opt.state_dict(), rng=rng.bit_generator.state, it=it,
                        hist=guard.hist[-250:], elapsed=t_prev + time.time() - t0)
    net.eval()
    if not SMOKE:
        torch.save(net.state_dict(), str(ckpt))
        if resume_p.exists():
            resume_p.unlink()
    return net, {"iterations": ITERS, "lr": cfg["lr"], "loss": f"NCC({cfg['win']}^3) + {cfg['alpha']}*grad_l2",
                 "train_time_s": t_prev + time.time() - t0, "resumed_from_it": it0}


# ----------------------------------------------------------------------------- LapIRN (official progressive)
def train_lapirn_official(cached, tag):
    _ensure_repo_paths()
    from miccai2020_model_stage import (
        Miccai2020_LDR_laplacian_unit_add_lvl1,
        Miccai2020_LDR_laplacian_unit_add_lvl2,
        Miccai2020_LDR_laplacian_unit_add_lvl3,
    )
    ws = DEEP_WORK_SHAPES["LapIRN"]
    s4 = tuple(w // 4 for w in ws)
    s2 = tuple(w // 2 for w in ws)
    ckpt = CKPT_DIR / f"{tag}_LapIRN.pt"
    torch.manual_seed(42)
    lvl1 = Miccai2020_LDR_laplacian_unit_add_lvl1(2, 3, 7, is_train=True, imgshape=s4, range_flow=0.4).to(DEV)
    lvl2 = Miccai2020_LDR_laplacian_unit_add_lvl2(2, 3, 7, is_train=True, imgshape=s2, range_flow=0.4, model_lvl1=lvl1).to(DEV)
    lvl3 = Miccai2020_LDR_laplacian_unit_add_lvl3(2, 3, 7, is_train=True, imgshape=ws, range_flow=0.4, model_lvl2=lvl2).to(DEV)
    budget = {1: ITERS // 4, 2: ITERS // 4, 3: ITERS // 2}
    info = {"iterations": budget, "protocol": "official diffeomorphic progressive lvl1->lvl2->lvl3, smooth=3.5, lr=1e-4, freeze_step=2000 (scaled)"}
    if ckpt.exists() and not SMOKE:
        lvl3.load_state_dict(torch.load(str(ckpt), map_location=DEV))
        lvl3.is_train = False
        lvl3.eval()
        log(f"[{tag}] loaded {ckpt.name}")
        return lvl3, info
    rng = np.random.default_rng(42)
    t0 = time.time()
    specs = [(1, lvl1, None, (3, 1)), (2, lvl2, lvl1, (5, 2)), (3, lvl3, lvl2, (7, 3))]
    official_iters = {1: 30000, 2: 30000, 3: 60000}
    resume_p = CKPT_DIR / f"{tag}_LapIRN.resume.pt"
    rs, t_prev = None, 0.0
    if resume_p.exists() and not SMOKE:
        rs = torch.load(str(resume_p), map_location=DEV, weights_only=False)
        lvl3.load_state_dict(rs["lvl3"])          # lvl3 holds lvl2 (and lvl1) as sub-modules
        rng.bit_generator.state = rs["rng"]
        t_prev = rs.get("elapsed", 0.0)
        log(f"[{tag}] LapIRN: resumed at level {rs['level']} iteration {rs['it'] + 1} ({resume_p.name})")
    info["resumed"] = None if rs is None else {"level": rs["level"], "it": rs["it"] + 1}
    for level, model, prev, (win, sc) in specs:
        if rs is not None and level < rs["level"]:
            continue
        if prev is not None:
            for p in prev.parameters():
                p.requires_grad = False
        opt = torch.optim.Adam(model.parameters(), lr=1e-4)  # as official: frozen params get no grad until unfreeze
        freeze_step = max(1, int(round(2000 * budget[level] / official_iters[level])))
        it0, hist = 0, []
        if rs is not None and level == rs["level"]:
            it0, hist = rs["it"] + 1, rs["hist"]
            if prev is not None and it0 > freeze_step:
                (model.unfreeze_modellvl1 if level == 2 else model.unfreeze_modellvl2)()
            if rs["it"] >= 0:  # within-level snapshot (a level-boundary snapshot has it = -1: fresh optimiser)
                opt.load_state_dict(rs["opt"])
            rs = None
        guard = StepGuard(tag, f"LapIRN lvl{level}", budget[level], hist=hist)
        for it in range(it0, budget[level]):
            if prev is not None and it == freeze_step:
                (model.unfreeze_modellvl1 if level == 2 else model.unfreeze_modellvl2)()
            ft, mt = cached[int(rng.integers(len(cached)))]
            X, Y = mt.to(DEV).float(), ft.to(DEV).float()  # LapIRN warps X (moving) to Y (fixed)
            if rng.random() < 0.5:
                X, Y = Y, X
            out = model(X, Y)
            X_Y, Y_t, F_xy = out[1], out[2], out[3]
            l_sim = ncc_local(Y_t, X_Y, win=3) if sc == 1 else multires_ncc(Y_t, X_Y, win, sc)
            Fm = F_xy.clone()
            _, _, a, b, c = Fm.shape
            Fm = torch.stack([Fm[:, 0] * (c - 1), Fm[:, 1] * (b - 1), Fm[:, 2] * (a - 1)], dim=1)
            loss = l_sim + 3.5 * grad_l2(Fm)
            guard.step(it, loss, model.parameters(), opt)
            if not SMOKE and (it + 1) % RESUME_EVERY == 0 and it + 1 < budget[level]:
                save_resume(resume_p, lvl3=lvl3.state_dict(), opt=opt.state_dict(), rng=rng.bit_generator.state,
                            level=level, it=it, hist=guard.hist[-250:], elapsed=t_prev + time.time() - t0)
        if not SMOKE and level < 3:  # level boundary: next run starts the next level from scratch
            save_resume(resume_p, lvl3=lvl3.state_dict(), opt=opt.state_dict(), rng=rng.bit_generator.state,
                        level=level + 1, it=-1, hist=[], elapsed=t_prev + time.time() - t0)
    lvl3.is_train = False
    lvl3.eval()
    if not SMOKE:
        torch.save(lvl3.state_dict(), str(ckpt))
        if resume_p.exists():
            resume_p.unlink()
    info["train_time_s"] = t_prev + time.time() - t0
    return lvl3, info


# ----------------------------------------------------------------------------- IDIR (official ImplicitRegistrator)
def register_idir_official(f_v, m_v, sp, roi_mask):
    """Run the authors' ImplicitRegistrator in a clean subprocess (avoids module-name clashes with other repos)."""
    import subprocess
    import tempfile
    fn, _ = normalize_ct(f_v, extrapolate_fov=True)
    mn, _ = normalize_ct(m_v, extrapolate_fov=True)
    with tempfile.TemporaryDirectory(prefix="idir_off_") as td:
        np.save(f"{td}/f.npy", fn.astype(np.float32))
        np.save(f"{td}/m.npy", mn.astype(np.float32))
        np.save(f"{td}/mask.npy", (roi_mask > 0.5).astype(np.float32))
        cmd = [sys.executable, "/path/to/bioslide_workspace/tools_official/idir_official_worker.py", td, str(IDIR_EPOCHS)]
        torch.cuda.empty_cache()  # the worker is a separate process: give it this process's cached blocks
        for attempt in range(1, 31):
            r = subprocess.run(cmd, cwd=str(REPOS_ROOT / "IDIR"), capture_output=True, text=True)
            if r.returncode == 0:
                break
            if "OutOfMemoryError" not in r.stderr or attempt == 30:
                raise RuntimeError("IDIR worker failed:\n" + r.stdout[-2000:] + r.stderr[-4000:])
            log(f"IDIR worker OOM on the shared GPU (attempt {attempt}); retrying in 120 s")
            time.sleep(120)
        u = np.load(f"{td}/u.npy")
        dt = float(open(f"{td}/time.txt").read())
    Z, Y, X = fn.shape
    L = np.array([0.5 * (Z - 1) * sp[0], 0.5 * (Y - 1) * sp[1], 0.5 * (X - 1) * sp[2]], np.float32).reshape(3, 1, 1, 1)
    return (u * L).astype(np.float32), {"runtime_s": dt, "epochs": IDIR_EPOCHS}


# ----------------------------------------------------------------------------- convexAdam self-configuring
def convexadam_grid():
    for lam in (0.75, 1.25):
        for gsp in (4, 6):
            for dhw in (4, 6):
                for nit in (40, 80):
                    for sm in (0, 3, 5):
                        yield dict(lambda_weight=lam, grid_sp=gsp, disp_hw=dhw, selected_niter=nit, selected_smooth=sm)


def run_convexadam(f_v, m_v, sp, f_af, m_af, cfg, fmask=None, mmask=None, use_mask=False):
    _ensure_repo_paths()
    from convexAdam.convex_adam_MIND import convex_adam_pt
    import tempfile
    f_xyz = np.transpose(f_v, (2, 1, 0)).astype(np.float32)
    m_xyz = np.transpose(m_v, (2, 1, 0)).astype(np.float32)
    with tempfile.TemporaryDirectory(prefix="caoff_") as td:
        pf = pm = None
        if use_mask:
            pf, pm = os.path.join(td, "f.nii.gz"), os.path.join(td, "m.nii.gz")
            nib.save(nib.Nifti1Image(np.transpose((fmask > 0.5).astype(np.float32), (2, 1, 0)), f_af), pf)
            nib.save(nib.Nifti1Image(np.transpose((mmask > 0.5).astype(np.float32), (2, 1, 0)), m_af), pm)
        torch.cuda.synchronize()
        t0 = time.time()
        d = convex_adam_pt(img_fixed=torch.from_numpy(f_xyz), img_moving=torch.from_numpy(m_xyz), mind_r=1, mind_d=2,
                           grid_sp_adam=2, ic=True, use_mask=use_mask, path_fixed_mask=pf, path_moving_mask=pm, **cfg)
        torch.cuda.synchronize()
        dt = time.time() - t0
    disp = np.stack([d[..., 2].transpose(2, 1, 0) * sp[0], d[..., 1].transpose(2, 1, 0) * sp[1],
                     d[..., 0].transpose(2, 1, 0) * sp[2]], 0).astype(np.float32)
    return disp, {"runtime_s": dt}


def select_convexadam_cfg(train_cases, tag):
    """Self-configuring search on TRAINING pairs only, scored by training-keypoint TRE (+ folding penalty).
    The search result is cached in RES_DIR so that a re-run after a crash reuses exactly the same selection."""
    cache_p = RES_DIR / f"{tag}_convexadam_search.json"
    if cache_p.exists() and not SMOKE:
        c = json.loads(cache_p.read_text())
        log(f"[{tag}] convexAdam search loaded from {cache_p.name}: {c['selected']}")
        return c["selected"], c["search"]
    cfgs = list(convexadam_grid())
    if SMOKE:
        cfgs = cfgs[:2]
    scores = []
    for cfg in cfgs:
        s = []
        for f_v, m_v, sp, f_af, m_af, msk, kpf, kpm in train_cases:
            d, _ = run_convexadam(f_v, m_v, sp, f_af, m_af, cfg)
            rg = compute_regularity_metrics(d, sp, lung_mask=msk)
            s.append(compute_tre_mm(kpf, kpm, d, sp)["TRE_mean_mm"] + 10.0 * rg["NDV_pct"])
        scores.append(float(np.mean(s)))
        log(f"[{tag}] convexAdam cfg {cfg} score {scores[-1]:.4f}")
    best = cfgs[int(np.argmin(scores))]
    log(f"[{tag}] convexAdam selected {best}")
    search = [dict(cfg=c, score=s) for c, s in zip(cfgs, scores)]
    if not SMOKE:
        cache_p.write_text(json.dumps({"selected": best, "search": search}, indent=2))
    return best, search


# ============================================================================= PART 1: LungCT
def summarize(per_case):
    methods = list(next(iter(per_case.values())).keys())
    out = {}
    for m in methods:
        keys = [k for k, v in next(iter(per_case.values()))[m].items() if isinstance(v, (int, float))]
        out[m] = {}
        for k in keys:
            vals = [float(per_case[c][m][k]) for c in per_case]
            out[m][k + "_mean"] = float(np.mean(vals))
            out[m][k + "_std"] = float(np.std(vals))
    return out


if STAGE in ("all", "lungct"):
    log("=== PART 1 LungCT (official-protocol baselines)")
    raw_train = Path("/path/to/bioslide_workspace/data/lungct/train/training")
    gt_root = Path("/path/to/bioslide_workspace/repos/L2R_eval/ground-truth")
    tr_pairs = lungct_train_pairs()
    log(f"LungCT training pairs (labelled 17 + unlabelled test 10): {len(tr_pairs)}")
    tr_norm = normalize_pairs(tr_pairs)
    log("normalized training pairs")
    nets, net_info = {}, {}
    for arch in ["VoxelMorph", "TransMorph", "CorrMLP"]:
        nets[arch], net_info[arch] = train_simple_official(arch, cache_pairs(tr_norm, DEEP_WORK_SHAPES[arch]), "lungct")
        torch.cuda.empty_cache()
    nets["LapIRN"], net_info["LapIRN"] = train_lapirn_official(cache_pairs(tr_norm, DEEP_WORK_SHAPES["LapIRN"]), "lungct")
    torch.cuda.empty_cache()

    # convexAdam: the authors' Learn2Reg-2021 lung configuration (no tuning on evaluation cases)
    ca_cfg = dict(lambda_weight=0.65, grid_sp=4, disp_hw=6, selected_niter=50, selected_smooth=3)
    ca_search = "official L2R2021 task-2 (lung CT) configuration"

    lung_cases = {}
    for idx in [1, 2, 3] if not SMOKE else [1]:
        cid = f"000{idx}"
        f_v, sp_l, f_af = load_nifti_zyx(gt_root / "imagesTr" / f"LungCT_{cid}_0000.nii.gz")
        m_v, _, m_af = load_nifti_zyx(gt_root / "imagesTr" / f"LungCT_{cid}_0001.nii.gz")
        f_m, _, _ = load_nifti_zyx(gt_root / "masksTr" / f"LungCT_{cid}_0000.nii.gz")
        f_m = (f_m > 0.5).astype(np.float32)
        mm_raw = np.asarray(nib.load(str(raw_train / "lungMasks" / f"case_00{idx}_insp.nii.gz")).get_fdata(), np.float32)[::-1, ::-1, :]
        mm_zyx = np.transpose((mm_raw > 0.5).astype(np.float32), (2, 1, 0)).copy()
        lm_f = np.loadtxt(str(gt_root / "landmarksTr" / f"LungCT_{cid}_0000.csv"), delimiter=",")[:, ::-1].copy()
        lm_m = np.loadtxt(str(gt_root / "landmarksTr" / f"LungCT_{cid}_0001.csv"), delimiter=",")[:, ::-1].copy()
        kp_f = np.loadtxt(str(gt_root / "keypointsTr" / f"LungCT_{cid}_0000.csv"), delimiter=",")[:, ::-1].copy()
        kp_m = np.loadtxt(str(gt_root / "keypointsTr" / f"LungCT_{cid}_0001.csv"), delimiter=",")[:, ::-1].copy()
        Zl, Yl, Xl = f_v.shape
        zz, yy, xx = np.meshgrid(np.arange(Zl), np.arange(Yl), np.arange(Xl), indexing="ij")
        vz = np.where(f_m > 0)[0]
        z0, z1 = int(vz.min()), int(vz.max())
        roi_c = extract_costophrenic_roi_mask(f_m)

        def ev(name, d, rt):
            t_lm = compute_tre_mm(lm_f, lm_m, d, sp_l)
            t_kp = compute_tre_mm(kp_f, kp_m, d, sp_l)
            sc = np.stack([zz + d[0] / sp_l[0], yy + d[1] / sp_l[1], xx + d[2] / sp_l[2]], 0)
            wm = (map_coordinates(mm_zyx, sc, order=1, mode="constant", cval=0.0) >= 0.5).astype(np.float32)
            vd = compute_dice(wm[z0:z1 + 1], f_m[z0:z1 + 1])
            rs = compute_surface_distances_mm(wm, f_m, sp_l, roi_mask=roi_c)
            rg = compute_regularity_metrics(d, sp_l, lung_mask=f_m)
            r = {"runtime_s": float(rt), "TRE_lm_mm": t_lm["TRE_mean_mm"], "TRE_lm_median_mm": t_lm["TRE_median_mm"],
                 "TRE_kp_mm": t_kp["TRE_mean_mm"], "ValidZ_Dice": vd, "ROI_ASD_mm": rs["ASD_mm"], "ROI_HD95_mm": rs["HD95_mm"], **rg}
            log(f"LungCT_{cid} [{name:22s}] lm {r['TRE_lm_mm']:.2f} kp {r['TRE_kp_mm']:.2f} Dice {vd:.4f} NDV {rg['NDV_pct']:.4f} SDlogJ {rg['SDlogJ']:.4f} ({rt:.1f}s)")
            return r

        cres = {}
        for arch in ["VoxelMorph", "LapIRN", "TransMorph", "CorrMLP"]:
            d, st = infer_deep_baseline_pair(arch, nets[arch], f_v, m_v, sp_l)
            cres[arch] = ev(arch, d, st["runtime_s"])
        d, st = register_idir_official(f_v, m_v, sp_l, f_m)
        cres["IDIR"] = ev("IDIR", d, st["runtime_s"])
        d, st = run_convexadam(f_v, m_v, sp_l, f_af, m_af, ca_cfg)
        cres["convexAdam_raw"] = ev("convexAdam_raw", d, st["runtime_s"])
        d, st = run_convexadam(f_v, m_v, sp_l, f_af, m_af, ca_cfg, f_m, mm_zyx, use_mask=True)
        cres["convexAdam_mask"] = ev("convexAdam_mask", d, st["runtime_s"])
        lung_cases[f"LungCT_{cid}"] = cres
        torch.cuda.empty_cache()

    out = {"protocol": {"deep_nets": net_info, "idir_epochs": IDIR_EPOCHS, "stabilization": STAB, "convexAdam_selected": ca_cfg,
                        "convexAdam_search": ca_search, "train_pairs": len(tr_pairs), "smoke": SMOKE},
           "per_case": lung_cases, "summary": summarize(lung_cases)}
    (RES_DIR / ("lungct_official_baselines" + ("_smoke" if SMOKE else "") + ".json")).write_text(json.dumps(out, indent=2))
    log("[SAVED] lungct_official_baselines")
    del nets
    torch.cuda.empty_cache()


# ============================================================================= PART 2: ThoraxCBCT
if STAGE in ("all", "cbct"):
    log("=== PART 2 ThoraxCBCT (official-protocol baselines)")
    tb = Path("/path/to/bioslide_workspace/data/thoraxcbct/unpacked/ThoraxCBCT")
    tr_pairs = cbct_train_pairs()
    log(f"ThoraxCBCT training pairs: {len(tr_pairs)}")
    tr_kps = []
    for sidx in range(3, 11):
        sid = f"{sidx:04d}"
        for mod, kd in (("0001", "keypoints01Tr"), ("0002", "keypoints02Tr")):
            if (tb / "imagesTr" / f"ThoraxCBCT_{sid}_{mod}.nii.gz").exists():
                kf = np.loadtxt(str(tb / kd / f"ThoraxCBCT_{sid}_{mod}.csv"), delimiter=",")[:, ::-1].copy().astype(np.float32)
                km = np.loadtxt(str(tb / kd / f"ThoraxCBCT_{sid}_0000.csv"), delimiter=",")[:, ::-1].copy().astype(np.float32)
                tr_kps.append((kf, km))
    official_lr = {"VoxelMorph": 4e-4, "LapIRN": 1e-4, "TransMorph": 1e-4, "CorrMLP": 1e-4}
    n_ep = max(1, ITERS // max(len(tr_pairs), 1))
    nets, net_info = {}, {}
    for arch in ["VoxelMorph", "LapIRN", "TransMorph", "CorrMLP"]:
        t0 = time.time()
        nets[arch] = train_deep_baseline_disjoint(
            arch, [(f, m, None) for f, m in tr_pairs], is_cross_modal=True, epochs=n_ep, lr=official_lr[arch],
            reg_weight=0.8, ckpt_path=(None if SMOKE else CKPT_DIR / f"cbct_{arch}.pt"), seed=42, train_keypoints=tr_kps)
        net_info[arch] = {"iterations": n_ep * len(tr_pairs), "lr": official_lr[arch],
                          "loss": "keypoint smooth-L1 + 0.35 MIND-SSD + 0.8 diffusion (cross-modal adaptation)",
                          "train_time_s": time.time() - t0}
        log(f"[cbct] trained {arch}: {net_info[arch]}")
        torch.cuda.empty_cache()

    # convexAdam self-configuration on 3 TRAINING pairs (subjects 0003..0005, _01)
    sel = []
    for sid in ("0003", "0004", "0005"):
        f_v, sp_c, f_af = load_nifti_zyx(tb / "imagesTr" / f"ThoraxCBCT_{sid}_0001.nii.gz")
        m_v, _, m_af = load_nifti_zyx(tb / "imagesTr" / f"ThoraxCBCT_{sid}_0000.nii.gz")
        fn, ff = normalize_ct(f_v, extrapolate_fov=True)
        body, _ = extract_body_and_lung_masks(f_v, fn, ff)
        kpf = np.loadtxt(str(tb / "keypoints01Tr" / f"ThoraxCBCT_{sid}_0001.csv"), delimiter=",")[:, ::-1].copy()
        kpm = np.loadtxt(str(tb / "keypoints01Tr" / f"ThoraxCBCT_{sid}_0000.csv"), delimiter=",")[:, ::-1].copy()
        sel.append((f_v, m_v, sp_c, f_af, m_af, body, kpf, kpm))
    ca_cfg, ca_search = select_convexadam_cfg(sel, "cbct")
    del sel

    cbct_cases = {}
    eval_pairs = [(s, m) for s in ("0000", "0001", "0002") for m in ("0001", "0002")]
    if SMOKE:
        eval_pairs = eval_pairs[:1]
    for sid, fmod in eval_pairs:
        tag = f"ThoraxCBCT_{sid}_{fmod[-2:]}"
        kp_dir = "keypoints01Tr" if fmod == "0001" else "keypoints02Tr"
        f_v, sp_c, f_af = load_nifti_zyx(tb / "imagesTr" / f"ThoraxCBCT_{sid}_{fmod}.nii.gz")
        m_v, _, m_af = load_nifti_zyx(tb / "imagesTr" / f"ThoraxCBCT_{sid}_0000.nii.gz")
        kp_f = np.loadtxt(str(tb / kp_dir / f"ThoraxCBCT_{sid}_{fmod}.csv"), delimiter=",")[:, ::-1].copy()
        kp_m = np.loadtxt(str(tb / kp_dir / f"ThoraxCBCT_{sid}_0000.csv"), delimiter=",")[:, ::-1].copy()
        fn_c, ff_c = normalize_ct(f_v)
        body_c, _ = extract_body_and_lung_masks(f_v, fn_c, ff_c)

        def evc(name, d, rt):
            tre = compute_tre_mm(kp_f, kp_m, d, sp_c)
            rg = compute_regularity_metrics(d, sp_c, lung_mask=body_c)
            log(f"{tag} [{name:22s}] TRE {tre['TRE_mean_mm']:.3f} NDV {rg['NDV_pct']:.4f} SDlogJ {rg['SDlogJ']:.4f} ({rt:.1f}s)")
            return {"runtime_s": float(rt), **tre, **rg}

        cres = {}
        for arch in ["VoxelMorph", "LapIRN", "TransMorph", "CorrMLP"]:
            d, st = infer_deep_baseline_pair(arch, nets[arch], f_v, m_v, sp_c)
            cres[arch] = evc(arch, d, st["runtime_s"])
        d, st = register_idir_official(f_v, m_v, sp_c, body_c)
        cres["IDIR"] = evc("IDIR", d, st["runtime_s"])
        d, st = run_convexadam(f_v, m_v, sp_c, f_af, m_af, ca_cfg)
        cres["convexAdam_raw"] = evc("convexAdam_raw", d, st["runtime_s"])
        mn_c, mf_c = normalize_ct(m_v)
        body_m, _ = extract_body_and_lung_masks(m_v, mn_c, mf_c)
        d, st = run_convexadam(f_v, m_v, sp_c, f_af, m_af, ca_cfg, body_c, body_m, use_mask=True)
        cres["convexAdam_bodyFOV"] = evc("convexAdam_bodyFOV", d, st["runtime_s"])
        cbct_cases[tag] = cres
        torch.cuda.empty_cache()

    out = {"protocol": {"deep_nets": net_info, "idir_epochs": IDIR_EPOCHS, "stabilization": STAB, "convexAdam_selected": ca_cfg,
                        "convexAdam_search": ca_search, "train_pairs": len(tr_pairs), "smoke": SMOKE},
           "per_pair": cbct_cases, "summary_6pairs": summarize(cbct_cases)}
    (RES_DIR / ("cbct_official_baselines" + ("_smoke" if SMOKE else "") + ".json")).write_text(json.dumps(out, indent=2))
    log("[SAVED] cbct_official_baselines")



# ============================================================================= PART 3: 4D-CT convexAdam (official lung cfg)
if STAGE in ("all", "4dct"):
    import SimpleITK as sitk
    from losses_physics import compute_mindssc_3d
    log("=== PART 3 4D-CT convexAdam 9x pairwise with the official lung configuration")
    unp_root = Path("/path/to/bioslide_workspace/data/multibreath_4dct/unpacked")
    ca_cfg = dict(lambda_weight=0.65, grid_sp=4, disp_hw=6, selected_niter=50, selected_smooth=3)

    def load_ds2(pth):
        im = sitk.ReadImage(str(pth))
        arr = sitk.GetArrayFromImage(im).astype(np.float32)
        sx, sy, sz = im.GetSpacing()
        a = 0.25 * (arr[:, 0::2, 0::2] + arr[:, 1::2, 0::2] + arr[:, 0::2, 1::2] + arr[:, 1::2, 1::2])
        return a.astype(np.float32), (float(sz), float(sy) * 2.0, float(sx) * 2.0)

    def lung_mask_4d(v):
        fn, ff = normalize_ct(v, extrapolate_fov=False)
        _, lm = extract_body_and_lung_masks(v, fn, ff)
        return (lm > 0.5).astype(np.float32)

    res4 = {}
    pids = ["P112", "P107", "P113"] if not SMOKE else ["P112"]
    for pid in pids:
        pdir = unp_root / pid
        files = [pdir / f"MP1_ph{ph}_masked.mha" for ph in range(10)]
        if not all(f.exists() for f in files):
            cands = sorted(pdir.rglob("MP1_ph*_masked.mha"))
            files = sorted(cands, key=lambda q: int(q.name.split("ph")[1].split("_")[0]))[:10]
        vols, masks = [], []
        for f in files:
            v, sp4 = load_ds2(f)
            vols.append(v)
            masks.append(lung_mask_4d(v))
        Z4, Y4, X4 = vols[0].shape
        zz, yy, xx = np.meshgrid(np.arange(Z4), np.arange(Y4), np.arange(X4), indexing="ij")
        ref_m = masks[0]
        roi4 = extract_costophrenic_roi_mask(ref_m)
        ref_mind = compute_mindssc_3d(torch.from_numpy(normalize_ct(vols[0])[0])[None, None].to(DEV), radius=1, dilation=2)
        disps, rt = [np.zeros((3, Z4, Y4, X4), np.float32)], 0.0
        for t_ in range(1, 10):
            d, st = run_convexadam(vols[0], vols[t_], sp4, np.eye(4), np.eye(4), ca_cfg)
            disps.append(d)
            rt += st["runtime_s"]
        dices, asds, merr, ndvs, sdl, mins = [], [], [], [], [], []
        for t_ in range(1, 10):
            d = disps[t_]
            sc = np.stack([zz + d[0] / sp4[0], yy + d[1] / sp4[1], xx + d[2] / sp4[2]], 0)
            wm = (map_coordinates(masks[t_], sc, order=1, mode="constant", cval=0.0) >= 0.5).astype(np.float32)
            dices.append(compute_dice(wm, ref_m))
            asds.append(compute_surface_distances_mm(wm, ref_m, sp4, roi_mask=roi4)["ASD_mm"])
            wv = map_coordinates(normalize_ct(vols[t_])[0], sc, order=1, mode="nearest").astype(np.float32)
            wmind = compute_mindssc_3d(torch.from_numpy(wv)[None, None].to(DEV), radius=1, dilation=2)
            merr.append(float((((wmind - ref_mind) ** 2).sum(dim=1)[0].cpu().numpy()[ref_m > 0.5]).mean()))
            rg = compute_regularity_metrics(d, sp4, lung_mask=ref_m)
            ndvs.append(rg["NDV_pct"]); sdl.append(rg["SDlogJ"]); mins.append(rg["min_detJ"])
        li = ref_m > 0.5
        acc = [float(np.mean(np.linalg.norm(disps[(k + 1) % 10][:, li] - 2.0 * disps[k][:, li] + disps[(k - 1) % 10][:, li], axis=0)))
               for k in range(10)]
        res4[pid] = {"convexAdam_9xPairwise_official": {
            "cycle_runtime_s": rt, "MultiPhase_Dice": float(np.mean(dices)), "PeakInsp_ph5_Dice": float(dices[4]),
            "ROI_ASD_mm": float(np.nanmean(asds)), "MIND_SSD_Lung": float(np.mean(merr)),
            "Temporal_Accel_mm_ph2": float(np.mean(acc)), "NDV_pct": float(np.mean(ndvs)), "SDlogJ": float(np.mean(sdl)),
            "min_detJ": float(np.min(mins))}}
        log(f"4DCT {pid} convexAdam_official Dice {np.mean(dices):.4f} TempAcc {np.mean(acc):.3f} NDV {np.mean(ndvs):.4f} ({rt:.1f}s)")
    out = {"protocol": {"convexAdam_cfg": ca_cfg}, "per_patient": res4, "summary": summarize(res4)}
    (RES_DIR / ("4dct_official_convexadam" + ("_smoke" if SMOKE else "") + ".json")).write_text(json.dumps(out, indent=2))
    log("[SAVED] 4dct_official_convexadam")

log("DONE")
