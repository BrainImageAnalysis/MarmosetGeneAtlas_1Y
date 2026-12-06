"""Lau et al. 2021 / DevelopingMouse CGE pipeline applied to 1000 random voxels x 50 subsamples.
usage: ~/.venvs/shimogori-cge/bin/python lau_replication_voxels.py <cache.npz>   (first run reads the voxels from the 6.3 GB array, ~2.5 min)
Run from this folder (CODE): cge_core.py and ../OUTPUTS/zold/REVISION2026/cache/anatsep290.npz are read relative to it.

Same pipeline as lau_replication_voxels.ipynb. This script uses all gene stacks of the cache (no gene exclusions) and
does not save the results.
Reads:  WHOLEBRAIN_reparcellated.pt (anatsep290 parcellation; its voxels with a label > 0 are the brain mask),
        0stpt_w_added_kmeans_regionbyregion_1_WHOLEBRAIN.npy (voxel array, one volume per gene),
        the STPT segmentation (affine only) and the keep_genes mask of the cached anatsep290 dataset.
Writes: <cache.npz> on the first run (X = voxel values (50, 1000, genes kept), I = voxel indices (50, 1000, 3));
        an existing cache is read instead.
Prints: for each pipeline, the median lambda (mm) and its 2.5-97.5% range over the 50 subsamples.
"""
import numpy as np, sys, time, os, torch, nibabel as nib; sys.path.insert(0,'.'); import cge_core as cg
from scipy.optimize import curve_fit
np.seterr(all='ignore')
WB='/home/username/projects_mnt/shimogori_adult/postprocessing/downstream/1_CGE/OUTPUTS/FOR_REVISIONS/rosa_revision_20250408/WHOLEBRAIN/'
SEG='/home/username/projects_mnt/shimogori_adult/postprocessing/downstream/DATA/resliced_2024/STPT_population_average-atlas_segmentation_resliced2024.nii.gz'
OUTF=sys.argv[1]
t=time.time()
rp=torch.load(WB+'WHOLEBRAIN_reparcellated.pt',weights_only=False).numpy().squeeze()
aff=nib.load(SEG).affine.T[:3,:3]
kg=np.load('../OUTPUTS/zold/REVISION2026/cache/anatsep290.npz')['keep_genes']
coords=np.argwhere(rp>0)
rng=np.random.default_rng(20261113)
if os.path.exists(OUTF):
    z=np.load(OUTF); Xs,Is=z['X'],z['I']
    # the cache has one column per KEPT gene (kg.sum() = 234 of 237)
    assert Xs.shape==(50,1000,int(kg.sum())), f'cache {OUTF} has shape {Xs.shape}, expected (50, 1000, {int(kg.sum())})'
else:
    vox=np.load(WB+'0stpt_w_added_kmeans_regionbyregion_1_WHOLEBRAIN.npy',mmap_mode='r')
    Is=np.stack([coords[rng.choice(len(coords),1000,replace=False)] for _ in range(50)])
    allI=Is.reshape(-1,3); order=np.lexsort((allI[:,2],allI[:,1],allI[:,0]))
    # one column per kept gene; NaN marks a value that was not read (checked below)
    Xall=np.full((len(allI),int(kg.sum())),np.nan,np.float32)
    for gi,g in enumerate(np.where(kg)[0]):
        Xall[order,gi]=vox[g,0][allI[order,0],allI[order,1],allI[order,2]]
    assert np.isfinite(Xall).all(), 'some voxel values were not read'
    Xs=Xall.reshape(50,1000,-1); np.savez(OUTF,X=Xs,I=Is); print('read voxels', round(time.time()-t),'s')
def srs(X):
    """scaled robust sigmoid of every gene (column) across the voxels (rows), rescaled to [0, 1]; genes with IQR = 0
    are dropped. Returns the normalised matrix and the mask of the genes kept."""
    med=np.median(X,0); q1,q3=np.percentile(X,[25,75],0); iqr=q3-q1; ok=iqr>0
    Y=1/(1+np.exp(-(X[:,ok]-med[ok])/(iqr[ok]/1.35))); return (Y-Y.min(0))/(Y.max(0)-Y.min(0)), ok
def corr_rows(Y):
    """Pearson correlation between the rows of Y (voxels) across its columns (genes)"""
    Z=(Y-Y.mean(1,keepdims=True))/Y.std(1,keepdims=True); return Z@Z.T/Y.shape[1]
def bins(dist,c,nt=21):
    """nt - 1 equal-count distance bins: x = midpoint of the two bin edges, y = mean of c in [edge_i, edge_i+1)"""
    th=np.quantile(dist,np.linspace(0,1,nt)); th[-1]+=1e-12
    return (th[:-1]+th[1:])/2, np.array([c[(dist>=th[i])&(dist<th[i+1])].mean() for i in range(nt-1)])
def fit(x,y):
    """lambda = 1 / n of A*exp(-n*x) + B fitted to (x, y) with scipy curve_fit"""
    p,_=curve_fit(lambda x,A,n,B:A*np.exp(-n*x)+B,x,y,p0=[0.5,1/np.mean(x),0],maxfev=20000); return 1/p[1]
res={k:[] for k in ['Lau exact (SRS, 20 bins)','Lau, fit to all pairs','genes z-scored, 20 bins','parcel_z + PCA 95%, 20 bins','parcel_z only, 20 bins']}
ngood,ndrop,fz=[],[],[]
for rep in range(50):
    X=Xs[rep].astype(float); idx=Is[rep]
    fz.append((X==0).mean())
    Y,ok=srs(X); good=Y.std(1)>0; ngood.append(ok.sum()); ndrop.append((~good).sum())
    X,Y,idx=X[good],Y[good],idx[good]
    # distance between the voxels in mm (voxel indices x the 3x3 part of the affine); every pair once
    D=cg.centroid_distances((aff@idx.T).T); il=np.tril_indices(len(D),-1); dist=D[il]
    # bfit: lambda from a correlation matrix C: its pairs in 20 distance bins, exponential fitted to the bin means
    def bfit(C): xb,yb=bins(dist,C[il]); return fit(xb,yb)
    C=corr_rows(Y); res['Lau exact (SRS, 20 bins)'].append(bfit(C)); res['Lau, fit to all pairs'].append(cg.fit_exp3(dist,C[il])[1])
    sd=X.std(0); Xg=(X[:,sd>0]-X[:,sd>0].mean(0))/sd[sd>0]; res['genes z-scored, 20 bins'].append(bfit(corr_rows(Xg)))
    res['parcel_z + PCA 95%, 20 bins'].append(bfit(cg.cge_matrix(X[:,sd>0].T,np.ones(len(X)),norm='parcel_z',pca_var=0.95,feature='recon')[0]))
    res['parcel_z only, 20 bins'].append(bfit(cg.cge_matrix(X[:,sd>0].T,np.ones(len(X)),norm='parcel_z',pca_var=None)[0]))
print(f'voxel size 0.1 mm, {len(coords)} brain voxels; fraction of zero values {np.mean(fz):.1%}')
print(f'genes kept by SRS (IQR>0 across 1000 voxels): median {int(np.median(ngood))} of {kg.sum()} (range {min(ngood)}-{max(ngood)}); voxels dropped (constant row): median {int(np.median(ndrop))}')
for k,v in res.items():
    v=np.array(v); print(f'{k:42s} lambda median {np.median(v):.3f}  (2.5-97.5% over 50 subsamples {np.percentile(v,2.5):.3f}-{np.percentile(v,97.5):.3f})')
print('total', round(time.time()-t),'s')
