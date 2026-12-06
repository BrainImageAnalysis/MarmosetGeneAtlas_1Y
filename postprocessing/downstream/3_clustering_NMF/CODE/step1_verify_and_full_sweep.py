"""Step 1: build the all-voxel NMF input, check it against the saved matrix, fit the
reference k=8 model (all voxels, sklearn default settings), and sweep the rank
k = 2..16 at full resolution with the same settings.

Writes OUTPUTS/rank_selection/full_sweep/ : sweep.csv, verify.txt,
nmf_k8_full.npz (W, H of the reference k=8 model). Never overwrites.
"""
import os, sys, time, json
import numpy as np
from sklearn.decomposition import NMF
import sklearn
sys.path.insert(0, os.path.dirname(__file__))
from nmf_common import build_X, SAVED_X, OUT

cache = sys.argv[1]                        # local .npy cache of X
odir = OUT + '/full_sweep'
os.makedirs(odir, exist_ok=True)
log = open(odir + '/verify.txt', 'a')
def p(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n'); log.flush()

p('sklearn', sklearn.__version__, time.ctime())
X = build_X(cache)
p('X', X.shape, X.dtype, float(X.min()), float(X.max()), 'mean', float(X.mean()))

# compare with the saved matrix (OUT_4_koike/all_genes_norm_4nmf2.pt)
if not os.path.exists(odir + '/.saved_checked'):
    import torch
    S = torch.load(SAVED_X, map_location='cpu', mmap=True)
    rows = [0, 4, 100, 236]
    d = max(float(np.abs(S[r].numpy() - X[r]).max()) for r in rows)
    p('max |X - saved| over genes', rows, '=', d, 'saved shape', tuple(S.shape))
    del S
    open(odir + '/.saved_checked', 'w').write(str(d))

ks = list(range(2, 17))
csv = odir + '/sweep.csv'
done = set()
if os.path.exists(csv):
    done = {int(l.split(',')[0]) for l in open(csv).read().split('\n')[1:] if l}
else:
    open(csv, 'w').write('k,recon_err,rel_err,n_iter,seconds\n')
normX = float(np.linalg.norm(X.astype(np.float64)))
p('||X||_F', normX)
for k in [8] + [k for k in ks if k != 8]:
    if k in done:
        continue
    t = time.time()
    m = NMF(n_components=k)                 # all other arguments at their defaults
    W = m.fit_transform(X)
    H = m.components_
    dt = time.time() - t
    p(f'k={k} recon_err={m.reconstruction_err_:.4f} rel={m.reconstruction_err_/normX:.5f} '
      f'n_iter={m.n_iter_} ({dt:.0f}s)')
    open(csv, 'a').write(f'{k},{m.reconstruction_err_},{m.reconstruction_err_/normX},{m.n_iter_},{dt}\n')
    if k == 8 and not os.path.exists(odir + '/nmf_k8_full.npz'):
        np.savez(odir + '/nmf_k8_full.npz', W=W, H=H.astype(np.float32),
                 recon_err=m.reconstruction_err_, n_iter=m.n_iter_)
        # same model run to convergence, to show the 200-iteration cap does not matter
        m2 = NMF(n_components=8, max_iter=2000)
        W2 = m2.fit_transform(X)
        from nmf_common import corr_rows, match
        mc, _ = match(corr_rows(H, m2.components_))
        p(f'k=8 max_iter=2000: recon_err={m2.reconstruction_err_:.4f} n_iter={m2.n_iter_}; '
          f'matched corr of H with the 200-iter fit: {np.round(mc,4).tolist()}')
        np.save(odir + '/nmf_k8_full_converged_H.npy', m2.components_.astype(np.float32))
p('done', time.ctime())
