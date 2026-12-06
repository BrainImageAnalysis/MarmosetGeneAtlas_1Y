"""Turn the in-plane (2D) affine of a coplanar landmark registration into a well-posed, invertible 3D ITK transform.

usage: python 12_wellposed_affine_transform.py [--patch 3922_724_AuA1] [--dir tobmcr_2026_affine]
       visium_aua1_pipeline.ipynb runs it (Step 2) for both patches.

Inputs (registration folder MMTD-01/spatial_only/<patch>/<dir>/): Transform.h5, bmcr_backlit_ref_STD-landmarks.mrk.json
and move-landmarks.mrk.json; the Visium spot positions and scale factors of the patch (for the residual in um).

Why: 3D Slicer's Landmark Registration fits a 3D affine. When all moving landmarks lie in the flat Visium image
(z = 0) and the fixed landmarks lie in one BMCR coronal plane, the third dimension is undetermined: the saved matrix
is rank 2 (not invertible) and its out-of-plane coefficients fit landmark noise.
What: refit the affine in 2D from the same landmark pairs, with the fixed landmarks expressed in their own plane
(basis e1, e2 from an SVD; normal n). This is the same in-plane mapping as Slicer's affine restricted to that plane.
Then complete it to 3D: distance from the plane (along n) maps to Visium z with the mean in-plane scale, as a
similarity would. The resulting 3x3 matrix is invertible.
ITK convention: maps FIXED (BMCR, LPS mm) -> MOVING (move.nii.gz LPS), centre 0.
Outputs (next to the original, which is not modified): Transform_affine2d_wellposed.h5 and .txt
"""
import argparse, json, shutil
import numpy as np, h5py
import vq_bmcr as vb

ap = argparse.ArgumentParser(); ap.add_argument('--patch', default='3922_724_AuA1'); ap.add_argument('--dir', default='tobmcr_2026_affine')
args = ap.parse_args()
PT = vb.Patch(args.patch); D = f'{PT.dir}/{args.dir}/'
# landmark pairs by label: F fixed (BMCR, LPS mm, 3D), M moving (Visium image, first two coordinates)
L = lambda fn: {q['label']: np.array(q['position']) for q in json.load(open(D + fn))['markups'][0]['controlPoints']}
F = L('bmcr_backlit_ref_STD-landmarks.mrk.json'); M = L('move-landmarks.mrk.json'); k = sorted(set(F) & set(M))
F = np.array([F[i] for i in k]); M = np.array([M[i] for i in k])[:, :2]

# 2D affine fitted in the plane of the fixed landmarks (centroid p0, in-plane axes e1, e2, normal n), completed to 3D
p0 = F.mean(0); e1, e2, n = np.linalg.svd(F - p0)[2]
ab = np.c_[(F - p0) @ e1, (F - p0) @ e2]
C, *_ = np.linalg.lstsq(np.c_[ab, np.ones(len(ab))], M, rcond=None)          # m = a*C[0] + b*C[1] + C[2]
L2 = np.c_[C[0], C[1]]                                                          # 2x2, move units per mm in-plane
kz = np.sqrt(abs(np.linalg.det(L2)))                                            # out-of-plane scale (move units / mm)
A = np.zeros((3, 3)); A[:2] = np.outer(C[0], e1) + np.outer(C[1], e2); A[2] = kz * n
if np.linalg.det(A) < 0:                                                        # avoid a reflection in z
    A[2] = -A[2]
t = np.r_[C[2] - A[:2] @ p0, -(A[2] @ p0)]

# checks
f2m = lambda X: X @ A.T + t
um = PT.um_per_fullres() / PT.scalefactors()['tissue_lowres_scalef'] / PT.move_spacing   # Visium um per move unit (from the 100 um spot pitch)
res = np.linalg.norm(f2m(F)[:, :2] - M, axis=1) * um
Fp = F - np.outer((F - p0) @ n, n)
print(f'det {np.linalg.det(A):.1f} (invertible), condition number {np.linalg.cond(A):.2f}')
print(f'landmark residual (Visium um): median {np.median(res):.0f}, RMS {np.sqrt((res ** 2).mean()):.0f}, max {res.max():.0f}')
print(f'landmarks after inverse round trip, max error {np.abs(np.linalg.solve(A, (f2m(Fp) - t).T).T - Fp).max():.2e} mm')
g = h5py.File(D + 'Transform.h5')['TransformGroup']['0']; p = g['TransformParameters'][()]; c = g['TransformFixedParameters'][()]
As, ts = p[:9].reshape(3, 3), p[9:]
dif = np.abs(((Fp - c) @ As.T + c + ts)[:, :2] - f2m(Fp)[:, :2]).max() * um
print(f'in-plane agreement with the original Slicer affine at the landmarks: max difference {dif:.2f} um')

# write .h5 (copy of the Slicer file, parameters replaced) and ITK .txt
out = D + 'Transform_affine2d_wellposed.h5'
shutil.copy(D + 'Transform.h5', out)
with h5py.File(out, 'r+') as h:
    gg = h['TransformGroup']['0']
    gg['TransformParameters'][...] = np.r_[A.ravel(), t]
    gg['TransformFixedParameters'][...] = np.zeros(3)
with open(D + 'Transform_affine2d_wellposed.txt', 'w') as fh:
    fh.write('#Insight Transform File V1.0\n#Transform 0\nTransform: AffineTransform_double_3_3\n')
    fh.write('Parameters: ' + ' '.join(f'{x:.17g}' for x in np.r_[A.ravel(), t]) + '\n')
    fh.write('FixedParameters: 0 0 0\n')
print('wrote', out, 'and .txt')
