# 2026-11-13: Lau et al. 2021 / DevelopingMouse CGE pipeline replicated on 1000 random voxels x 50 subsamples.
# usage: ~/.venvs/shimogori-cge/bin/python lau_replication_voxels.py <cache.npz>   (first run reads the voxels from the 6.3 GB array, ~2.5 min)
import numpy as np, sys, time, os, torch, nibabel as nib; sys.path.insert(0,'.'); import cge_core as cg
from scipy.optimize import curve_fit
np.seterr(all='ignore')
WB='/home/username/projects_mnt/shimogori_adult/postprocessing/downstream/1_CGE/OUTPUTS/FOR_REVISIONS/rosa_revision_20250408/WHOLEBRAIN/'
SEG='/home/username/projects_mnt/shimogori_adult/postprocessing/downstream/DATA/resliced_2024/STPT_population_average-atlas_segmentation_resliced2024.nii.gz'
OUTF=sys.argv[1]
t=time.time()
rp=torch.load(WB+'WHOLEBRAIN_reparcellated.pt',weights_only=False).numpy().squeeze()
aff=nib.load(SEG).affine.T[:3,:3]
kg=np.load('../../OUTPUTS/zold/REVISION2026/cache/anatsep290.npz')['keep_genes']
coords=np.argwhere(rp>0)
rng=np.random.default_rng(20261113)
if os.path.exists(OUTF):
    z=np.load(OUTF); Xs,Is=z['X'],z['I']
    # one column per KEPT gene (kg.sum() = 234 of 237); the cache made on 2026-11-13 had 237 columns, the last 3 never
    # written (see 2026-11-17 note below); it was cut to its 234 written columns on 2026-11-17
    assert Xs.shape==(50,1000,int(kg.sum())), f'cache {OUTF} has shape {Xs.shape}, expected (50, 1000, {int(kg.sum())})'
else:
    vox=np.load(WB+'0stpt_w_added_kmeans_regionbyregion_1_WHOLEBRAIN.npy',mmap_mode='r')
    Is=np.stack([coords[rng.choice(len(coords),1000,replace=False)] for _ in range(50)])
    allI=Is.reshape(-1,3); order=np.lexsort((allI[:,2],allI[:,1],allI[:,0]))
    # (2026-11-17 fix) one column per kept gene. Before: np.empty((..., len(kg))) = 237 columns although only the
    # kg.sum() = 234 kept genes are written, so the last 3 columns held whatever was in memory (zeros on 2026-11-13)
    Xall=np.full((len(allI),int(kg.sum())),np.nan,np.float32)
    for gi,g in enumerate(np.where(kg)[0]):
        Xall[order,gi]=vox[g,0][allI[order,0],allI[order,1],allI[order,2]]
    assert np.isfinite(Xall).all(), 'some voxel values were not read'
    Xs=Xall.reshape(50,1000,-1); np.savez(OUTF,X=Xs,I=Is); print('read voxels', round(time.time()-t),'s')
def srs(X):
    med=np.median(X,0); q1,q3=np.percentile(X,[25,75],0); iqr=q3-q1; ok=iqr>0
    Y=1/(1+np.exp(-(X[:,ok]-med[ok])/(iqr[ok]/1.35))); return (Y-Y.min(0))/(Y.max(0)-Y.min(0)), ok
def corr_rows(Y):
    Z=(Y-Y.mean(1,keepdims=True))/Y.std(1,keepdims=True); return Z@Z.T/Y.shape[1]
def bins(dist,c,nt=21):
    th=np.quantile(dist,np.linspace(0,1,nt)); th[-1]+=1e-12
    return (th[:-1]+th[1:])/2, np.array([c[(dist>=th[i])&(dist<th[i+1])].mean() for i in range(nt-1)])
def fit(x,y):
    p,_=curve_fit(lambda x,A,n,B:A*np.exp(-n*x)+B,x,y,p0=[0.5,1/np.mean(x),0],maxfev=20000); return 1/p[1]
res={k:[] for k in ['Lau exact (SRS, 20 bins)','Lau, fit to all pairs','genes z-scored, 20 bins','our primary (parcel_z+PCA95), 20 bins','parcel_z only, 20 bins']}
ngood,ndrop,fz=[],[],[]
for rep in range(50):
    X=Xs[rep].astype(float); idx=Is[rep]
    fz.append((X==0).mean())
    Y,ok=srs(X); good=Y.std(1)>0; ngood.append(ok.sum()); ndrop.append((~good).sum())
    X,Y,idx=X[good],Y[good],idx[good]
    D=cg.centroid_distances((aff@idx.T).T); il=np.tril_indices(len(D),-1); dist=D[il]
    def bfit(C): xb,yb=bins(dist,C[il]); return fit(xb,yb)
    C=corr_rows(Y); res['Lau exact (SRS, 20 bins)'].append(bfit(C)); res['Lau, fit to all pairs'].append(cg.fit_exp3(dist,C[il])[1])
    sd=X.std(0); Xg=(X[:,sd>0]-X[:,sd>0].mean(0))/sd[sd>0]; res['genes z-scored, 20 bins'].append(bfit(corr_rows(Xg)))
    res['our primary (parcel_z+PCA95), 20 bins'].append(bfit(cg.cge_matrix(X[:,sd>0].T,np.ones(len(X)),norm='parcel_z',pca_var=0.95,feature='recon')[0]))
    res['parcel_z only, 20 bins'].append(bfit(cg.cge_matrix(X[:,sd>0].T,np.ones(len(X)),norm='parcel_z',pca_var=None)[0]))
print(f'voxel size 0.1 mm, {len(coords)} brain voxels; fraction of zero values {np.mean(fz):.1%}')
print(f'genes kept by SRS (IQR>0 across 1000 voxels): median {int(np.median(ngood))} of {kg.sum()} (range {min(ngood)}-{max(ngood)}); voxels dropped (constant row): median {int(np.median(ndrop))}')
for k,v in res.items():
    v=np.array(v); print(f'{k:42s} lambda median {np.median(v):.3f}  (2.5-97.5% over 50 subsamples {np.percentile(v,2.5):.3f}-{np.percentile(v,97.5):.3f})')
print('total', round(time.time()-t),'s')
