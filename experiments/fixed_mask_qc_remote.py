"""CPU-only: volume ratio of the two automatic lung masks (moving / fixed), LungCT and NLST. No registration."""
import sys, json
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, '/path/to/bioslide_workspace/src')
import torch; torch.set_num_threads(2)
from train_bioslide import extract_unsupervised_lung_mask_ct, load_nifti_zyx
R = Path('/path/to/bioslide_workspace')
def one(c):
    r = next(p for p in (R/'data/nlst').rglob('masksTr')).parent if c.startswith('NLST') else R/'repos/L2R_eval/ground-truth'
    fx = load_nifti_zyx(r/'imagesTr'/f'{c}_0000.nii.gz'); gm = load_nifti_zyx(r/'masksTr'/f'{c}_0000.nii.gz')[0] > .5
    a = extract_unsupervised_lung_mask_ct(fx[0]) > .5; vox = float(np.prod(fx[1])) / 1e6
    return c, dict(auto_fix_L=float(a.sum()*vox), ref_fix_L=float(gm.sum()*vox), dice_fix=float(2*(a & gm).sum()/(a.sum()+gm.sum())))
if __name__ == '__main__':
    C = [f'NLST_{i:04d}' for i in range(101, 111)] + [f'LungCT_000{i}' for i in (1, 2, 3)]
    Q = json.loads((R/'results_official/moving_mask_qc.json').read_text())
    with Pool(4) as p: D = dict(p.map(one, C, chunksize=1))
    for c in C:
        D[c]['auto_mov_L'] = Q[c]['auto_L']; D[c]['ratio_auto_auto'] = Q[c]['auto_L'] / D[c]['auto_fix_L']; D[c]['ratio_auto_ref'] = Q[c]['ratio_auto_fix']
        print(c, {k: round(v, 3) for k, v in D[c].items()})
    (R/'results_official/fixed_mask_qc.json').write_text(json.dumps(D, indent=1))
