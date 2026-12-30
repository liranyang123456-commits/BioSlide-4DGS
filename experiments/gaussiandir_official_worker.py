"""Run the official GaussianDIR registrator (Li et al., Phys. Imaging Radiat. Oncol. 35:100821, 2025;
https://github.com/MedAPT-group/GaussianDIR, branch master) with its published default configuration
(configs/gaussian.yaml + network/gaussian.yaml + loss/ncc.yaml + regulizer/tv.yaml + optimizer/adam.yaml +
dataset/two_ends.yaml): 2000 steps, Adam with per-parameter learning rates, cosine schedule with 50 warm-up steps,
global NCC + 8.0 * TV (3 neighbours), K = 20 nearest Gaussians, sparsification 8, densify & prune enabled,
coordinates sampled inside the fixed-image mask (DIR-Lab: fixed lung mask).

The official code is used unmodified. Only the following environment adaptations are made:
  * pytorch3d.ops.knn_points -> exact brute-force torch implementation (gdir_shim/pytorch3d/ops.py),
  * wandb -> no-op module (use_wandb is false in the official config),
  * the data loader is a small in-memory function (images, fixed mask, spacing) registered into `loaders`,
  * the in-training validation hook is disabled (log_freq > max_steps) because our cases have no DIR-Lab
    landmark files; it only logs and does not influence the optimisation.
The dense displacement is obtained by querying the trained Gaussian field at every voxel centre (the official
inference masks it to zero outside the fixed mask; we query it everywhere so that keypoints outside the mask and
the Jacobian statistics are well defined).

Usage: python gaussiandir_official_worker.py <tmpdir with f.npy m.npy mask.npy spacing_zyx.npy>
cwd must be the GaussianDIR repository; writes <tmpdir>/u_vox_zyx.npy (3,Z,Y,X voxel units) and time.txt.
"""
import os
import sys
import time

import numpy as np
import torch

SHIM = os.environ.get("GDIR_SHIM", "/path/to/bioslide_workspace/tools_official/gdir_shim")
DEPS = os.environ.get("GDIR_DEPS", "/path/to/bioslide_workspace/gdir_deps")
sys.path.insert(0, os.getcwd())
sys.path.insert(0, DEPS)
sys.path.insert(0, SHIM)

from omegaconf import OmegaConf  # noqa: E402

import loaders  # noqa: E402  (official GaussianDIR modules)
import registrators  # noqa: E402
import utils as gutils  # noqa: E402

td = sys.argv[1]
fixed = torch.from_numpy(np.load(f"{td}/f.npy")).float()
moving = torch.from_numpy(np.load(f"{td}/m.npy")).float()
mask = torch.from_numpy(np.load(f"{td}/mask.npy") > 0.5)
sp_zyx = np.load(f"{td}/spacing_zyx.npy").astype(float)
Z, Y, X = fixed.shape


def load_inmemory(case_idx=0):
    return dict(fix_arr=fixed, mov_arrs=[moving], fix_mask=mask, mov_mask=mask,
                params=dict(direction=[1, 0, 0, 0, 1, 0, 0, 0, 1], origin=[0, 0, 0],
                            size=(X, Y, Z), spacing=(sp_zyx[2], sp_zyx[1], sp_zyx[0])))


loaders.load_inmemory = load_inmemory

cdir = os.path.join(os.getcwd(), "configs")
root = OmegaConf.load(os.path.join(cdir, "gaussian.yaml"))
root.pop("defaults", None)
root.pop("hydra", None)
cfg = OmegaConf.merge(root, {
    "dataset": OmegaConf.load(os.path.join(cdir, "dataset", "two_ends.yaml")),
    "network": OmegaConf.load(os.path.join(cdir, "network", "gaussian.yaml")),
    "optimizer": OmegaConf.load(os.path.join(cdir, "optimizer", "adam.yaml")),
    "loss": OmegaConf.load(os.path.join(cdir, "loss", "ncc.yaml")),
    "regulizer": OmegaConf.load(os.path.join(cdir, "regulizer", "tv.yaml")),
    "registrator": OmegaConf.load(os.path.join(cdir, "registrator", "gaussian.yaml")),
})
cfg.dataset.pop("defaults", None)
cfg.dataset.loader = {"type": "load_inmemory", "offset": -0.5}
cfg.dataset.case_idx = 0
cfg.save_dir = td
cfg.training = True
cfg.log_freq = 10 ** 9
if os.environ.get("GDIR_STEPS"):
    cfg.max_steps = int(os.environ["GDIR_STEPS"])
open(f"{td}/config_used.yaml", "w").write(OmegaConf.to_yaml(cfg))

if torch.cuda.is_available():
    torch.cuda.synchronize()
t0 = time.time()
reg = registrators.__dict__[cfg.registrator.type](cfg)
reg.train()
reg.network.eval()
coords = gutils.make_coords((Z, Y, X)).to(reg.device)  # xyz-ordered normalised voxel centres, zyx raster order
half = reg.dataset.image_size.to(reg.device) / 2       # (X, Y, Z) / 2
outs = []
with torch.no_grad():
    for s in range(0, coords.shape[0], reg.chunk_size):
        outs.append((reg.network(coords[s:s + reg.chunk_size]) * half).float())
flow_xyz = torch.cat(outs, 0).reshape(Z, Y, X, 3)
u_vox_zyx = flow_xyz.flip(-1).permute(3, 0, 1, 2).contiguous()
if torch.cuda.is_available():
    torch.cuda.synchronize()
dt = time.time() - t0
np.save(f"{td}/u_vox_zyx.npy", u_vox_zyx.cpu().numpy().astype(np.float32))
open(f"{td}/time.txt", "w").write(f"{dt}\n{reg.network.node_position.shape[0]}\n{(torch.cuda.max_memory_allocated() / 2**30) if torch.cuda.is_available() else 0.0:.3f}")
