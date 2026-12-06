"""Recalculate the primary CGE fit from the staged parcel labels and bilateral intensity sums.
usage: python check_primary_fit.py [folder with the staged inputs; default: primary_inputs next to this script]

Uses numpy and scipy only; cge_core.py is not imported.
Reads from the folder:
    parcellation.npy                   parcel labels (0 = background), 0.1 mm voxels
    genemat1.npy, genemat2.npy         summed ISH signal per parcel for the two hemispheres (genes x parcels)
    202402_done_genes.txt              the gene stack of each row of the two matrices
    cge_gene_exclusions_onestack.txt   stacks that are left out (one stack per gene)
    boot_primary_twoway.npy            saved two-way bootstrap replicates (column 1 = lambda)
Prints the numbers of genes, parcels and pairs, the fitted A, lambda (mm) and offset, and the 2.5 and 97.5 percentiles
of the saved bootstrap lambda. The last line stops with an AssertionError unless there are 44551 pairs and 225 genes
and lambda is within 0.0001 of 3.07028 mm."""
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.distance import pdist
from scipy.optimize import curve_fit
from scipy.ndimage import center_of_mass

root = Path(__file__).resolve().parent
files = Path(sys.argv[1]) if len(sys.argv) > 1 else root / 'primary_inputs'
# parcel labels, voxel count and centre of mass (in voxel indices) of every parcel
atlas = np.load(files/'parcellation.npy')
labels, counts = np.unique(atlas[atlas > 0],return_counts=True)
centres = np.array(center_of_mass(np.ones(atlas.shape,dtype=np.uint8), atlas,labels))
def read_half(name):
    """gene x parcel matrix of one hemisphere as float, shape (genes, parcels)"""
    data = np.load(files / name)
    return data.reshape(len(data),-1).astype(float)
# mean of the two hemispheres; the rows of the excluded stacks are removed (237 stacks -> 228)
both = (read_half('genemat1.npy') + read_half('genemat2.npy'))/2
order = (files/'202402_done_genes.txt').read_text().splitlines()
excluded = {s.split('#')[0].strip().rstrip('/') for s in (files/'cge_gene_exclusions_onestack.txt').read_text().splitlines()}
select = np.array([s.strip().rstrip('/') not in excluded for s in order if s.strip()])
assert len(select) == 237 and select.sum() == 228
both = both[select]
# parcels and genes whose maximum is <= 10 are dropped; summed signal / voxel count = mean signal per voxel.
# Genes that are constant across parcels are dropped, then each gene is z-scored across parcels.
keep = both.max(axis=0)>10
values = both[both.max(axis=1)>10][:,keep]/counts[keep]
values = values[values.std(axis=1)>0]
norm = (values-values.mean(axis=1,keepdims=True))/values.std(axis=1,keepdims=True)
# distance between parcel centres in mm (0.1 mm voxels); CGE = Pearson correlation between parcels across genes.
# Both are condensed vectors with one value per parcel pair.
dist = pdist(centres[keep]*0.1)
cge = 1-pdist(norm.T,metric='correlation')
def model(d,a,length,offset):
    """a * exp(-d / length) + offset"""
    return a*np.exp(-d/length)+offset
pars,_ = curve_fit(model,dist,cge,p0=(1,3,-0.1))
draws = np.load(files/'boot_primary_twoway.npy')
print('genes, parcels, pairs',len(norm),sum(keep),len(cge))
print('A, lambda (mm), offset',pars)
print('bootstrap percentiles of saved two-way draws',np.percentile(draws[:,1],[2.5,97.5]))
assert len(cge)==44551 and len(norm)==225 and abs(pars[1]-3.07028)<0.0001
