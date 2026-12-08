"""Combined supplementary figure of the two STPT300 parcellations (fig:cge_parcellation), A4-sized.

One figure with the content of supp_parcellation_anat_stpt300.png and supp_parcellation_stpt300.png:
  a = anat_stpt300 (299 parcels, region boundaries respected; primary)
  b = stpt300      (300 parcels, k-means on the whole mask; comparison)
Rows: sagittal, coronal, horizontal; the same four slice positions in a and b (evenly spaced between the
10th and 90th percentile of the anat_stpt300 parcels along each axis). Anterior is on the left in sagittal views.
Parcels are coloured by greedy graph colouring of their 3D adjacency, so touching parcels never share a colour;
white lines mark STPT atlas region boundaries.
Width 180 mm; Arial-compatible (Arimo/Liberation Sans) text at 6–8 pt, kept as editable SVG text.
Inputs are read only (anat_stpt300: OUTPUTS/fullvox_ninit5/parcellations; the caches and NIfTI copies of the run:
OUTPUTS/onestack, made by run_all.sh).
The stpt300 parcellation is read from OUTPUTS/OUTPUTS_2024-2/stpt_300/, the region boundaries from the STPT
segmentation in downstream/DATA/resliced_2024/.
Run: cd 1_CGE/CODE && python make_supp_parcellation_combined.py   (no arguments; the script
stops if the svg already exists)
Output: VIS/onestack/parcellation_checks/supp_parcellation_combined.{svg,pdf,png}
and a copy of each in VIS/FOR_MANUSCRIPT (an existing file is not overwritten).
"""
import os
import shutil
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import nibabel as nib
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..'))
RESDIR = os.environ.get('CGE_RESDIR', f'{ROOT}/OUTPUTS/onestack')                    # results of run_all.sh: cache/ and parcellations/nifti/
PARCDIR = os.environ.get('CGE_PARCDIR', f'{ROOT}/OUTPUTS/fullvox_ninit5/parcellations')   # written by make_anat_parcellations.py
SEG = os.path.normpath(f'{ROOT}/../DATA/resliced_2024/STPT_population_average-atlas_segmentation_resliced2024.nii.gz')
SRC = {'anat_stpt300': f'{PARCDIR}/anat_stpt300/parcellation.npy',
       'stpt300': f'{ROOT}/OUTPUTS/OUTPUTS_2024-2/stpt_300/0stpt_w_added_kmeans_regions_300.pt'}
OUTDIR = f'{ROOT}/VIS/onestack/parcellation_checks'
MSDIR = f'{ROOT}/VIS/FOR_MANUSCRIPT'
STEM = 'supp_parcellation_combined'
MM = 1 / 25.4  # inches per mm
VOX = 0.1  # mm
PALETTE = ['#4E79A7', '#F28E2B', '#59A14F', '#B07AA1', '#E15759', '#76B7B2', '#EDC948', '#9C755F', '#FF9DA7', '#8CD17D', '#A0CBE8', '#D4A6C8']
BG = '#EDEDED'
STYLE = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Arimo', 'Liberation Sans'], 'font.size': 7,
         'svg.fonttype': 'none', 'pdf.fonttype': 42, 'axes.linewidth': .5}


def load(name):
    """One parcellation of SRC -> (label array (128, 225, 230) holding only the analysed parcels, number of analysed
    parcels). The analysed voxels must equal those of the NIfTI copy."""
    p = SRC[name]
    if p.endswith('.npy'):
        a = np.load(p)
    else:
        a = torch.load(p, weights_only=False)
        a = a.numpy() if hasattr(a, 'numpy') else np.asarray(a)
    a = np.squeeze(a).astype(np.int64)                     # left hemisphere, AP cropped 93:318 -> (128, 225, 230)
    used = np.load(f'{RESDIR}/cache/{name}.npz', allow_pickle=True)['labels']   # parcels actually analysed
    a = np.where(np.isin(a, used), a, 0)
    # cross-check against the NIfTI copy of the same parcellation (export_parcellations_nifti.py)
    nii = np.asarray(nib.load(f'{RESDIR}/parcellations/nifti/{name}.nii.gz').dataobj)[:128, 93:318, :].astype(np.int64)
    assert a.shape == (128, 225, 230) and np.array_equal(a > 0, np.isin(nii, used)), name
    return a, len(used)


def greedy_colours(parc):
    """Colour index per label such that face-adjacent parcels differ (largest-degree first)."""
    n = parc.max() + 1
    adj = [set() for _ in range(n)]
    for ax in range(3):
        a = np.moveaxis(parc, ax, 0)
        x, y = a[:-1].ravel(), a[1:].ravel()
        m = (x != y) & (x > 0) & (y > 0)
        for i, j in set(zip(x[m].tolist(), y[m].tolist())):
            adj[i].add(j); adj[j].add(i)
    labels = [l for l in np.unique(parc) if l > 0]
    col = np.zeros(n, int)
    for l in sorted(labels, key=lambda l: -len(adj[l])):
        taken = {col[k] for k in adj[l] if col[k] > 0}
        col[l] = next(c for c in range(1, len(PALETTE) + 1) if c not in taken)
    assert all(col[i] != col[j] for i in labels for j in adj[i]), 'adjacent parcels share a colour'
    return col


def outline(seg2d):
    """True where an atlas-region boundary runs (in-plane neighbours with a different label)"""
    e = np.zeros(seg2d.shape, bool)
    e[:-1, :] |= seg2d[:-1, :] != seg2d[1:, :]
    e[:, :-1] |= seg2d[:, :-1] != seg2d[:, 1:]
    return e & ((seg2d > 0) | np.roll(seg2d > 0, 1, 0) | np.roll(seg2d > 0, 1, 1))


def main():
    """Draw the figure, check that every text is 6–8 pt and inside the page, save it as svg, pdf and png (400 dpi) and
    copy each file to VIS/FOR_MANUSCRIPT unless it exists there."""
    out_svg = f'{OUTDIR}/{STEM}.svg'
    if os.path.exists(out_svg):
        sys.exit(f'{out_svg} exists; refusing to overwrite.')
    seg = np.asarray(nib.load(SEG).dataobj)[:128, 93:318, :].astype(np.int64)
    data = {n: load(n) for n in SRC}
    occ = np.argwhere(data['anat_stpt300'][0] > 0)
    pos = [np.linspace(np.percentile(occ[:, k], 10), np.percentile(occ[:, k], 90), 4).astype(int) for k in range(3)]
    # (name, axis, function that takes the 2D slice drawn with origin='lower'). Sagittal flipped so anterior is on the left.
    views = [('Sagittal', 0, lambda a, i: a[i, ::-1, :].T),
             ('Coronal', 1, lambda a, i: a[:, i, :].T),
             ('Horizontal', 2, lambda a, i: a[:, :, i].T)]
    shapes = {0: (230, 225), 1: (230, 128), 2: (225, 128)}       # (rows, cols) of each view
    cmap = ListedColormap([BG] + PALETTE)
    panels = [('a', 'anat_stpt300', 'Region boundaries respected'), ('b', 'stpt300', 'Region boundaries ignored')]
    colours = {n: greedy_colours(data[n][0]) for n in SRC}

    with plt.rc_context(STYLE):
        W = 180 * MM
        fig = plt.figure()
        # two blocks (a | b), each 4 columns; row heights follow the views' aspect ratios
        col_w = (180 - 2 * 8 - 6) / 8                           # mm per panel column (margins 8 mm, gap 6 mm)
        heights = [col_w * shapes[k][0] / shapes[k][1] for k in range(3)]
        top, gap_r = 11, 5                                      # mm
        H = top + sum(heights) + 2 * gap_r + 9
        fig.set_size_inches(W, H * MM)
        y = H - top
        axes_rows = []
        for r, (vname, axn, take) in enumerate(views):
            y -= heights[r]
            row = []
            for b, (letter, name, title) in enumerate(panels):
                for c, i in enumerate(pos[axn]):
                    x0 = 8 + b * (4 * col_w + 6) + c * col_w
                    ax = fig.add_axes([x0 / 180, y / H, (col_w - .8) / 180, heights[r] / H])
                    parc, _ = data[name]
                    im = colours[name][take(parc, i)]
                    ax.imshow(im, cmap=cmap, vmin=-.5, vmax=len(PALETTE) + .5, origin='lower', interpolation='nearest')
                    ov = np.zeros(im.shape + (4,)); ov[outline(take(seg, i))] = [1, 1, 1, 1]
                    ax.imshow(ov, origin='lower', interpolation='nearest')
                    ax.set_xticks([]); ax.set_yticks([])
                    for s in ax.spines.values():
                        s.set_visible(False)
                    ax.set_title(f'{["x", "y", "z"][axn]} = {i if axn != 1 else i + 93}', fontsize=6, pad=1.5)
                    if c == 0:
                        ax.text(-.06, .5, vname, transform=ax.transAxes, rotation=90, ha='right', va='center', fontsize=7)
                    row.append(ax)
            axes_rows.append(row)
            y -= gap_r
        # block headers
        for b, (letter, name, title) in enumerate(panels):
            x0 = (8 + b * (4 * col_w + 6)) / 180
            fig.text(x0 - 6 / 180, 1 - 2.5 / H, letter, fontsize=8, fontweight='bold', va='top')
            fig.text(x0, 1 - 2.5 / H, f'{title} ({data[name][1]} parcels)', fontsize=7, va='top')
        # orientation labels and 5 mm scale bar in the first panel of each row (panel a)
        for r, (vname, axn, take) in enumerate(views):
            ax = axes_rows[r][0]
            if axn == 0:
                ax.text(.03, .97, 'A ← → P', transform=ax.transAxes, fontsize=6, va='top')
            elif axn == 1:
                ax.text(.03, .97, 'L ← → M', transform=ax.transAxes, fontsize=6, va='top')
            else:
                ax.text(.03, .97, 'L ← → M\nA ↑', transform=ax.transAxes, fontsize=6, va='top', linespacing=1.1)
        ax = axes_rows[1][0]
        ax.plot([5, 5 + 5 / VOX], [8, 8], c='k', lw=1, solid_capstyle='butt')
        ax.text(5 + 2.5 / VOX, 12, '5 mm', ha='center', va='bottom', fontsize=6)
        fig.text(.5, 2.5 / H, 'Slice positions are BMCR voxel indices (0.1 mm). Colours distinguish neighbouring parcels; '
                 'white lines, STPT atlas region boundaries.', ha='center', fontsize=6)
        fig.canvas.draw()
        texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()]
        assert all(6 <= t.get_fontsize() <= 8 for t in texts), [(t.get_text(), t.get_fontsize()) for t in texts if not 6 <= t.get_fontsize() <= 8]
        r_ = fig.canvas.get_renderer()
        bad = [t.get_text() for t in texts if (lambda bb: bb.x0 < 0 or bb.y0 < 0 or bb.x1 > fig.bbox.width or bb.y1 > fig.bbox.height)(t.get_window_extent(r_))]
        assert not bad, bad
        os.makedirs(OUTDIR, exist_ok=True)
        for ext, kw in [('svg', {}), ('pdf', {}), ('png', {'dpi': 400})]:
            fig.savefig(f'{OUTDIR}/{STEM}.{ext}', **kw)
        print(f'figure size {W / MM:.0f} x {H:.0f} mm; slices x={pos[0].tolist()} y={(pos[1] + 93).tolist()} z={pos[2].tolist()}')
    for ext in ('png', 'pdf', 'svg'):
        dst = f'{MSDIR}/{STEM}.{ext}'
        if not os.path.exists(dst):
            shutil.copy2(f'{OUTDIR}/{STEM}.{ext}', dst)


if __name__ == '__main__':
    main()
