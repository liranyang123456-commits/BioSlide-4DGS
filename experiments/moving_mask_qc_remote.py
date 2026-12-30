"""CPU-only QC of the automatic moving-image lung mask (no registration)."""
import sys, json
from multiprocessing import Pool
from pathlib import Path
import numpy as np, nibabel as nib
sys.path.insert(0,'/path/to/bioslide_workspace/src')
import torch; torch.set_num_threads(2)
from train_bioslide import extract_unsupervised_lung_mask_ct, load_nifti_zyx
R=Path('/path/to/bioslide_workspace')
def border(a): return max(a[0].mean(),a[-1].mean(),a[:,0].mean(),a[:,-1].mean(),a[:,:,0].mean(),a[:,:,-1].mean())
def one(c):
    if c.startswith('NLST'):
        r=next(p for p in (R/'data/nlst').rglob('masksTr')).parent
        mv=load_nifti_zyx(r/'imagesTr'/f'{c}_0001.nii.gz'); gm=load_nifti_zyx(r/'masksTr'/f'{c}_0001.nii.gz')[0]>.5; fm=load_nifti_zyx(r/'masksTr'/f'{c}_0000.nii.gz')[0]>.5
    else:
        g=R/'repos/L2R_eval/ground-truth'; k=int(c[-1]); mv=load_nifti_zyx(g/'imagesTr'/f'{c}_0001.nii.gz'); fm=load_nifti_zyx(g/'masksTr'/f'{c}_0000.nii.gz')[0]>.5
        gm=np.asarray(nib.load(str(R/f'data/lungct/train/training/lungMasks/case_{k:03d}_insp.nii.gz')).get_fdata())[::-1,::-1,:]>.5; gm=gm.transpose(2,1,0)
    a=extract_unsupervised_lung_mask_ct(mv[0])>.5; vox=float(np.prod(mv[1]))/1e6
    return c,dict(dice_vs_gt=float(2*(a&gm).sum()/(a.sum()+gm.sum())),auto_L=a.sum()*vox,gt_mov_L=gm.sum()*vox,fix_L=fm.sum()*vox,ratio_auto_fix=float(a.sum()/fm.sum()),border=float(border(a)))
if __name__=='__main__':
    C=[f'NLST_{i:04d}' for i in range(101,111)]+[f'LungCT_000{i}' for i in(1,2,3)]
    with Pool(8) as p: D=dict(p.map(one,C,chunksize=1))
    for c in C: print(c,{k:round(v,3) for k,v in D[c].items()})
    (R/'results_official/moving_mask_qc.json').write_text(json.dumps(D,indent=1))
