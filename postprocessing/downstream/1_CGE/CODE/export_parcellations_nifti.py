"""Write every parcellation used in the CGE analysis as NIfTI, for viewing.

The analysis keeps parcellations as arrays (.npy for anat_*, torch .pt for the others) on the
cropped left-hemisphere grid (128, 225, 230) = segmentation[:128, 93:318, :]. This script puts each one back on
the full grid of the resliced STPT atlas (256, 356, 230; 0.1 mm), with the atlas's affine, so it overlays on
the atlas and the gene volumes in ITK-SNAP / FSLeyes / MATLAB.

Only the parcels that were analysed are kept (labels = cache/<atlas>.npz -> labels); everything else is 0.
So the two subsets of anat_stpt300 (anat_stpt300_cortex / _subcortex) show only their own parcels, and
anatsep290 shows 290 parcels (its label-0 parcel is part of the background).

Run:   cd 1_CGE/CODE && ~/.venvs/shimogori-cge/bin/python export_parcellations_nifti.py
Reads (RESDIR = the results folder of make_figures.py, OUTPUTS/onestack unless CGE_RESDIR is set):
       RESDIR/summary/T0_all_parcellations.csv ('saved at' = source file),
       RESDIR/cache/<atlas>.npz, DATA/resliced_2024/STPT_..._resliced2024.nii.gz
Writes: RESDIR/parcellations/nifti/<atlas>.nii.gz (int16) + index.csv
"""
import os
import numpy as np
import pandas as pd
import nibabel as nib
from make_figures import ROOT1, RESDIR, SEGDIR, SEGFILE, load_parcellation

OUT = RESDIR + '/parcellations/nifti/'
Y0, Y1 = 93, 318                                   # y crop used throughout the analysis (limit_ant, limit_post)


def main():
    """Write one NIfTI per row of T0_all_parcellations.csv and the table index.csv (parcels, label range and source
    file of each parcellation) into OUT."""
    os.makedirs(OUT, exist_ok=True)
    ref = nib.load(SEGDIR + SEGFILE['stpt'])
    for k in SEGFILE:                              # all four resliced atlases share the grid, so one reference serves all
        assert nib.load(SEGDIR + SEGFILE[k]).shape == ref.shape, k
    nx = ref.shape[0] // 2
    T = pd.read_csv(RESDIR + '/summary/T0_all_parcellations.csv')
    rows = []
    for _, r in T.iterrows():
        name = r['parcellation']; src = 'OUTPUTS/' + r['saved at'].split('OUTPUTS/', 1)[1]
        parc = load_parcellation(ROOT1 + src)
        assert parc.shape == (nx, Y1 - Y0, ref.shape[2]), (name, parc.shape)
        used = np.load(f'{RESDIR}/cache/{name}.npz', allow_pickle=True)['labels']
        parc = np.where(np.isin(parc, used), parc, 0)
        full = np.zeros(ref.shape, np.int16)
        full[:nx, Y0:Y1, :] = parc                 # left hemisphere back in place; right hemisphere and crop = 0
        hdr = ref.header.copy(); hdr.set_data_dtype(np.int16); hdr['scl_slope'] = 1; hdr['scl_inter'] = 0
        hdr['descrip'] = f'CGE {name}'[:79].encode()
        nib.save(nib.Nifti1Image(full, ref.affine, hdr), OUT + name + '.nii.gz')
        n = len(np.unique(full)) - 1
        assert n == len(used), (name, n, len(used))
        rows.append(dict(parcellation=name, group=r['group'], coverage=r['coverage'], parcels=n,
                         label_min=int(used.min()), label_max=int(used.max()), source=src,
                         region_of_each_label=(src.rsplit('/', 1)[0] + '/parcel_regions.csv') if src.endswith('.npy') else ''))
        print(f'{name:24s} {n:4d} parcels  <- {src}')
    pd.DataFrame(rows).to_csv(OUT + 'index.csv', index=False)
    print('written to', OUT)


if __name__ == '__main__':
    main()
