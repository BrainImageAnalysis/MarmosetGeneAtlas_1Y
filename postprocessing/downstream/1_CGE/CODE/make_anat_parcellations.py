#!/usr/bin/env python3
"""Generate anatomy-separated parcellations and matching gene-expression matrices.

Standalone script counterpart of make_anat_parcellations.ipynb.
Run beside cge_core.py in CODE/::

    python make_anat_parcellations.py

SETTINGS (same as the notebook):
  * LEFT hemisphere STPT/BMA/MBM/MBCA atlas volumes; AP crop 93:318.
  * K-means on ALL region voxels, random_state=0, n_init=5.
  * Pieces per region: nearest-target best_n_pieces allocation (not bound-aware).
  * Reserve label zero for background/dropped regions.
  * Save six-/26-neighbour connectivity QC without altering parcel labels.
  * Generate genemat1 and genemat2 if EITHER hemisphere output is missing.
  * Validate BOTH hemispheres, gene by gene, against the saved anatsep290 matrices.
    The 237 gene volumes are read ONCE: the same pass builds the matrices and runs this check.
  * Summarize parcel counts, volumes, and save QC plots and tables.

Run time (24 cores): k-means ~14 min for all 10 parcellations (STPT cortex dominates:
one start on its 1.59 M voxels with 204 parcels takes ~52 s, x 5 starts), reading the gene volumes ~4 min.

Sections (same order and code as make_anat_parcellations.ipynb):
  1. configuration and safeguards   2. atlas helpers   3. parcellations   4. connectivity QC
  5. gene x parcel matrices + check against the saved anatsep290 matrices (one pass)   6. saved-matrix QC
  7. overview table and figures

Outputs are written only below OUTPUTS/fullvox_ninit5/parcellations/. Set the environment variable
CGE_REBUILD_PARCELLATIONS=1 to archive and regenerate existing parcellations,
rather than reusing them.

The script requires the same project-local dataset paths and
validation files as the notebook. Configure ROOT / GENE_LIST / ANATSEP290_DIR
below if your local data has moved. Both the notebook and script produce the
same files; you only need to run one of them.
"""

from __future__ import annotations

# Noninteractive backend: generate PNG output without opening GUI windows.
import matplotlib
matplotlib.use('Agg')


def main():
    """Run the sections listed in the module docstring, in order. All files are written below OUT."""

    # ======================================================================
    # Imports and core dependency
    # ======================================================================
    import matplotlib.pyplot as plt
    import pandas as pd

    import os, sys, json, csv, time, re
    import numpy as np
    import nibabel as nib
    import torch

    HERE = os.path.dirname(os.path.abspath(__file__))  # location of this .py and cge_core.py
    sys.path.insert(0, HERE)
    import cge_core as cg

    # ======================================================================
    # Configuration and safeguards
    # ======================================================================
    ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))   # postprocessing/
    DS = ROOT + '/downstream'
    SEGDIR = DS + '/DATA/resliced_2024/'
    OUT = DS + '/1_CGE/OUTPUTS/fullvox_ninit5/parcellations/'
    GENE_LIST = ROOT + '/202402_done_genes.txt'
    # the gene list holds the paths of the computing server; the second entry is the same data folder on this
    # computer (<pipeline_root>/data). Set the environment variable ISH_DATA or change the default.
    DATA_MOUNT = ('/disk/charissa/ISH_reg_pipeline/data', os.environ.get('ISH_DATA', '/path/to/ISH_reg_pipeline/data'))
    # LIMIT_ANT, LIMIT_POST: crop along the anterior-posterior axis (axis 1)
    # MIN_FRAC: a region smaller than MIN_FRAC x target parcel volume is dropped
    # SEED:     k-means seed (random_state), so every run gives the same parcels
    LIMIT_ANT, LIMIT_POST, MIN_FRAC, SEED = 93, 318, 0.75, 0
    N_INIT = 5  # required for ALL k-means parcellation fits; cluster centres use ALL voxels
    # saved anatsep290 parcellation and gene matrices: used only to check that the gene extraction reproduces them
    ANATSEP290_DIR = DS + '/1_CGE/OUTPUTS/FOR_REVISIONS/rosa_revision_20250408/WHOLEBRAIN/'
    SEG = {'stpt': 'STPT_population_average-atlas_segmentation_resliced2024.nii.gz',
           'bma': 'BMA_atlas_segmentation_resliced2024.nii.gz',
           'mbm': 'MBM_subcortical_and_cortex_vH_char_resliced2024.nii.gz',
           'mbca': 'MBCA_atlas_segmentation_resliced2024.nii.gz'}
    # STPT label ids (0STPT_population_average-atlas_segmentation.txt) of the cortex + hippocampus group:
    #   1 = CEREBRAL CORTEX (cortex_L)          2 = CEREBRAL CORTEX (cortex_R)
    #  17 = Hippocampal formation (hippocampus_L) 18 = Hippocampal formation (hippocampus_R)
    # Used ONLY by the two restricted jobs (see `jobs`). The whole-hemisphere parcellations do not use it.
    #   anat_stpt_subcortex300: these labels are set to 0, so everything except cortex + hippocampus is parcellated
    #   anat_stpt_cortex300:    only these labels are kept
    # Only the left half of the array is parcellated, and it contains labels 1 and 17 only (2 and 18 have 0 voxels
    # there). 2 and 18 are listed only so the set stays correct if the right half is used.
    # The hippocampus is grouped with the cortex, not with the subcortex.
    CTX_HIPPO_STPT = {1, 2, 17, 18}

    # ---- rebuild switch: True = move every existing parcellation folder to parcellations/archived_<time>/ and build again
    # REBUILD only affects folders inside the output folder (OUT).
    REBUILD = os.environ.get('CGE_REBUILD_PARCELLATIONS', '0') == '1'
    # Fail early if the imported cge_core.py does not match: kmeans_parcellate must have n_init (default 5) and no n_fit.
    # summary.json records kmeans_fit='all_voxels', kmeans_n_init=N_INIT, so the imported code must match that.
    import inspect
    kmeans_sig = inspect.signature(cg.kmeans_parcellate)
    if (kmeans_sig.parameters['n_init'].default != N_INIT
            or 'n_fit' in kmeans_sig.parameters):
        raise RuntimeError('Please use the full-voxel cge_core.py with n_init=5')
    print('Using CGE core:', cg.__file__)

    os.makedirs(OUT, exist_ok=True)
    if REBUILD:
        import shutil
        zdir = OUT + 'archived_' + time.strftime('%Y-%m-%d_%H%M') + '/'
        for d_ in sorted(os.listdir(OUT)):
            if d_.startswith('anat_') and os.path.isdir(OUT + d_):
                os.makedirs(zdir, exist_ok=True); shutil.move(OUT + d_, zdir + d_)
        print('existing parcellations moved to', zdir)

    # ======================================================================
    # Atlas helpers
    # ======================================================================
    def left_half(path):
        """atlas segmentation -> left hemisphere, cropped along A-P (int64)
        The first half of axis 0 is the left hemisphere: it holds the *_L labels of the STPT atlas (plus 4 stray
        right-hemisphere labels of 1-7 voxels each at the midline, which the 75% rule then drops)."""
        a = np.asarray(nib.load(path).dataobj)
        return a[:a.shape[0] // 2, LIMIT_ANT:LIMIT_POST, :].astype(np.int64)


    def region_names(atlas):
        """label -> name where a label table exists (STPT, MBM); BMA/MBCA have no table in the project
        STPT: all labels of the label table are read, and only the labels present in the left half are used
        (np.unique in anat_parcellate)."""
        names = {}
        if atlas == 'stpt':
            for l in open(SEGDIR + '0STPT_population_average-atlas_segmentation.txt').read().splitlines()[1:]:
                if l.strip():
                    f = l.split('|'); names[int(f[0])] = f[3].split('\t')[0].strip() + ' (' + f[3].split('\t')[-1].strip() + ')'
        elif atlas == 'mbm':
            lines = open(SEGDIR + '0mbm_combined_atlas.txt').read().splitlines()
            for l in lines:
                p = l.split()
                if len(p) == 6 and p[0].isdigit() and int(p[0]) > 0:
                    names[int(p[0])] = 'cortex ' + p[1]
                m = re.match(r'^\s*\w+\[([^\]]+)\]\s+\S+,\s*(\d+)\s*$', l)    # e.g. 'Thal[Thalamus] 3, 109'
                if m:
                    names[int(m.group(2))] = m.group(1).replace('_', ' ')
        return names


    def write_csv(rows, path):
        """list of dicts -> CSV; the columns are the union of all keys, in first-seen order"""
        with open(path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))); w.writeheader(); [w.writerow(r) for r in rows]

    # ======================================================================
    # Generate anatomy-separated parcellations
    # ======================================================================
    # one job per parcellation: (output name, atlas, target number of parcels N, restriction)
    # Whole brain, subcortex and cortex + hippocampus are rows of one list and use the same function.
    jobs = [(f'anat_{a}{n}', a, n, None) for a in ['stpt', 'bma', 'mbm', 'mbca'] for n in [300, 200]]
    jobs.append(('anat_stpt_subcortex300', 'stpt', 300, 'subcortex'))     # dense subcortex-only version
    jobs.append(('anat_stpt_cortex300', 'stpt', 300, 'cortex'))           # dense cortex + hippocampus-only version
    parcs = {}
    for name, atlas, N, restrict in jobs:
        od = OUT + name + '/'
        if os.path.exists(od + 'parcellation.npy'):
            # An existing parcellation is reused only if its summary.json records the all-voxel / n_init settings.
            summary_path = od + 'summary.json'
            if not os.path.exists(summary_path):
                raise RuntimeError(f'{name}: existing parcellation has no parameter summary; rebuild or use another folder')
            saved_settings = json.load(open(summary_path))
            assert saved_settings.get('kmeans_fit') == 'all_voxels' and saved_settings.get('kmeans_n_init') == N_INIT, (name, saved_settings)
            print(f'[exists, checked and kept] {name}')
            parcs[name] = np.load(od + 'parcellation.npy')
            continue
        t = time.time()
        seg = left_half(SEGDIR + SEG[atlas])
        # restricted versions: remove (subcortex) or keep only (cortex) the cortex + hippocampus labels; see CTX_HIPPO_STPT.
        # Target volume = remaining labelled volume / N, so these are denser (smaller parcels) than the whole-hemisphere one.
        if restrict == 'subcortex':
            seg = np.where(np.isin(seg, list(CTX_HIPPO_STPT)), 0, seg)
        elif restrict == 'cortex':
            seg = np.where(np.isin(seg, list(CTX_HIPPO_STPT)), seg, 0)
        # cg.anat_parcellate (cge_core.py) does, for this `seg`:
        #  1. region volumes: np.unique(seg[seg > 0])
        #  2. target = total labelled volume / N. Regions with volume < MIN_FRAC x target are dropped
        #  3. pieces per kept region = floor or floor+1 of volume/target, whichever gives pieces closer to the target
        #  4. k-means on the voxel coordinates of each kept region (cg.kmeans_parcellate: random_state=SEED, fitted on
        #     ALL voxels of the region used to fit centres, and ALL voxels assigned; n_init=5)
        #  5. labels 1..K; region after region, in increasing label order
        # Returns: parc (labels 1..K, 0 = background/dropped), rows (one dict per region), target (voxels), preg (region of each label)
        parc, rows, target, preg = cg.anat_parcellate(seg, N, seed=SEED, min_frac=MIN_FRAC)  # uses ALL region voxels, n_init=5 in cge_core.py
        names = region_names(atlas)
        for r in rows:
            r['name'] = names.get(r['region'], f'label {r["region"]} (no label table)')
        labels = np.arange(1, parc.max() + 1)
        vol = np.bincount(parc.ravel(), minlength=parc.max() + 1)[1:]
        # purity check: every parcel inside exactly one region
        # (parcel, region) pairs are encoded as one integer; if a parcel touched two regions there would be more
        # unique pairs than parcels.
        key = parc[parc > 0].astype(np.int64) * 100000 + seg[parc > 0]
        assert len(np.unique(key)) == len(labels), f'{name}: a parcel spans more than one region'
        # files:
        #  parcellation.npy    label volume, left half, 128 x 225 x 230
        #  allocation.csv      one row per region: voxels, target units, n parcels, dropped?
        #  dropped_regions.csv only the dropped regions, with the reason
        #  parcel_regions.csv  region of each parcel label
        #  summary.json        counts, dropped volume, parcel-volume spread
        os.makedirs(od, exist_ok=True)
        np.save(od + 'parcellation.npy', parc)
        write_csv(rows, od + 'allocation.csv')
        write_csv([r for r in rows if r['dropped']] or [dict(region='none dropped')], od + 'dropped_regions.csv')
        write_csv([dict(label=int(l), region=int(g), region_name=names.get(int(g), f'label {g}')) for l, g in zip(labels, preg)], od + 'parcel_regions.csv')
        dropped = [r for r in rows if r['dropped']]
        summ = dict(kmeans_fit='all_voxels', kmeans_n_init=N_INIT, allocation_rule='nearest_target',
                    name=name, atlas=atlas, target_N=N, restricted_to=restrict or 'whole hemisphere', min_frac=MIN_FRAC, seed=SEED,
                    target_voxels=float(target), n_parcels=int(len(labels)), n_regions=len(rows), n_regions_kept=len(rows) - len(dropped),
                    n_regions_dropped=len(dropped), n_dropped_stray_lt100=sum(r['voxels'] < 100 for r in dropped),
                    dropped_volume_fraction=float(sum(r['voxels'] for r in dropped) / sum(r['voxels'] for r in rows)),
                    parcel_voxels_mean=float(vol.mean()), parcel_voxels_cv=float(vol.std() / vol.mean()),
                    parcel_voxels_p5_p95=[float(np.percentile(vol, 5)), float(np.percentile(vol, 95))],
                    parcel_voxels_min_max=[int(vol.min()), int(vol.max())], parcel_size_vs_target_min_max=[float(vol.min() / target), float(vol.max() / target)],
                    every_parcel_in_one_region=True)
        json.dump(summ, open(od + 'summary.json', 'w'), indent=1)
        parcs[name] = parc
        print(f"{name:24s} {len(labels):3d} parcels | {summ['n_regions_dropped']} of {len(rows)} regions dropped "
              f"({summ['dropped_volume_fraction']:.2%} of volume) | volume CV {summ['parcel_voxels_cv']:.2f} | {time.time() - t:.0f} s")

    # ======================================================================
    # Connectivity QC (report only: no parcel is changed or removed)
    # ======================================================================
    # k-means inside a region cuts it into Voronoi cells; where the region is curved or thin, one cell can end up as
    # two or more separate pieces. This counts the pieces of every parcel, and how much of it lies outside its largest
    # piece. CGE_connectivity_sensitivity.ipynb uses connectivity_report.csv to refit λ without such parcels.
    from scipy import ndimage as ndi


    def parcel_connectivity_report(parcel_volume):
        """Count 3D connected components per parcel (labels 1..K; 0=background).

        6-neighbours share a voxel face; 26-neighbours share a face, edge or corner.
        Cropping to each parcel's bounding box avoids huge temporary masks.
        """
        rows = []
        for parcel_id, bbox in enumerate(ndi.find_objects(parcel_volume), start=1):
            if bbox is None:
                raise AssertionError(f'Parcel label {parcel_id} is absent')
            mask = parcel_volume[bbox] == parcel_id
            total = int(mask.sum())
            row = dict(parcel=parcel_id, volume_voxels=total)
            for structure_rank, suffix in [(1, '6'), (3, '26')]:
                conn = ndi.generate_binary_structure(3, structure_rank)
                connected, ncomp = ndi.label(mask, structure=conn)
                sizes = np.bincount(connected.ravel())[1:]
                outside = total - int(sizes.max())
                row[f'components_{suffix}'] = int(ncomp)
                row[f'outside_largest_{suffix}'] = outside
                row[f'outside_largest_fraction_{suffix}'] = outside / total
            rows.append(row)
        return pd.DataFrame(rows)


    # one row per parcellation: how many parcels are split (6- / 26-neighbour), how many have > 5% or > 1% of their
    # voxels outside the largest 26-connected piece, and the share of all voxels that lie outside it (already in %)
    connectivity_summary = []
    for name, parcel_volume in parcs.items():
        report = parcel_connectivity_report(parcel_volume)
        report.to_csv(OUT + name + '/connectivity_report.csv', index=False)
        n = len(report)
        detached_pct = 100 * report['outside_largest_26'].sum() / report['volume_voxels'].sum()
        connectivity_summary.append(dict(
            atlas=name, parcels=n,
            disconnected_6=int((report.components_6 > 1).sum()),
            disconnected_26=int((report.components_26 > 1).sum()),
            above_5pct_26=int((report.outside_largest_fraction_26 > .05).sum()),
            above_1pct_26=int((report.outside_largest_fraction_26 > .01).sum()),
            total_detached_voxel_pct_26=float(detached_pct)))
        print(f'{name}: {(report.components_6 > 1).sum()}/{n} disconnected (6-neighbour), '
              f'{(report.components_26 > 1).sum()}/{n} disconnected (26-neighbour); '
              f'{detached_pct:.3f}% of voxels outside largest 26-connected component')

    connectivity_summary = pd.DataFrame(connectivity_summary)
    connectivity_summary.to_csv(OUT + 'connectivity_summary_all_atlases.csv', index=False)
    print('\nConnectivity QC summary:')
    print(connectivity_summary.to_string(index=False))

    # ======================================================================
    # Gene x parcel matrices + check against the saved anatsep290 matrices (ONE pass over the 237 gene volumes)
    # ======================================================================
    # For every gene volume (img3D_BMCR.nii.gz) the summed ISH signal per parcel is computed for the left hemisphere
    # (-> genemat1) and for the mirrored right hemisphere (-> genemat2), at the same time for
    #   (a) every parcellation built above whose genemat1/genemat2 pair is missing ('need'; both files are always rebuilt
    #       together, so a half-built pair is never accepted), and
    #   (b) the anatsep290 parcellation ('_check'). Its saved matrices were made with one-hot sums; they must be
    #       reproduced gene by gene, in BOTH hemispheres, before anything is written.
    #       Because (b) uses the anatsep290 parcellation, it tests only the extraction code, not the parcel boundaries built above.
    # Each volume is read once (about 4 min over sshfs) and used for all of them.
    # The sums are computed with np.bincount (weights = voxel intensities), which needs no one-hot array.
    VALIDATE_AGAINST_ANATSEP290 = True  # False = skip (b); the volumes are then read only if some matrices are missing
    VALIDATION_RELATIVE_TOL = 1e-4      # per gene and hemisphere: max |computed - saved| / max(1, max |saved|) must be below this

    need = [n for n in parcs if (not os.path.exists(OUT + n + '/genemat1.npy')
                                 or not os.path.exists(OUT + n + '/genemat2.npy'))]
    paths = [l.strip() for l in open(GENE_LIST) if l.strip()]          # one gene folder per line = row order of the gene matrices
    flat = {n: parcs[n].ravel() for n in need}                         # label of every voxel, flattened like the gene volumes
    if VALIDATE_AGAINST_ANATSEP290:
        saved_parc = torch.load(ANATSEP290_DIR + 'WHOLEBRAIN_reparcellated.pt', map_location='cpu', weights_only=False)
        ref_parc = np.asarray(saved_parc.detach().cpu() if hasattr(saved_parc, 'detach') else saved_parc).squeeze().astype(np.int64)
        # anatsep290 has labels 0..290; label 0 (background + the first cortex parcel) is not analysed,
        # so the saved matrices have one column per label 1..290
        assert np.array_equal(np.unique(ref_parc[ref_parc > 0]), np.arange(1, int(ref_parc.max()) + 1))
        flat['_check'] = ref_parc.ravel()
        ref_left = np.load(ANATSEP290_DIR + '0stpt_w_added_kmeans_regionbyregion_1_genemat1_WHOLEBRAIN.npy').reshape(len(paths), -1)
        ref_right = np.load(ANATSEP290_DIR + '0stpt_w_added_kmeans_regionbyregion_1_genemat2_WHOLEBRAIN.npy').reshape(len(paths), -1)
        assert ref_left.shape == ref_right.shape == (len(paths), int(ref_parc.max()))

    if flat:
        K = {n: int(f.max()) + 1 for n, f in flat.items()}                   # number of bincount bins (labels 0..max)
        g1 = {n: np.zeros((len(paths), K[n])) for n in flat}; g2 = {n: np.zeros((len(paths), K[n])) for n in flat}
        t = time.time()
        for i, p in enumerate(paths):
            # server path -> local mount; img3D_BMCR.nii.gz, with the same A-P crop as the parcellations
            vol3 = np.asarray(nib.load(p.replace(*DATA_MOUNT) + '/3D/img3D_BMCR.nii.gz').dataobj).astype(np.float64)[:, LIMIT_ANT:LIMIT_POST, :]
            h = vol3.shape[0] // 2
            left, right = vol3[:h].ravel(), vol3[h:][::-1].ravel()          # right hemisphere mirrored
            for n, f in flat.items():
                assert f.size == left.size == right.size, f'{n}: parcellation and gene volume grids differ'
                g1[n][i] = np.bincount(f, weights=left, minlength=K[n]); g2[n][i] = np.bincount(f, weights=right, minlength=K[n])
            if (i + 1) % 25 == 0 or i + 1 == len(paths):
                print(f'  gene volumes read: {i + 1}/{len(paths)} ({time.time() - t:.0f} s)', flush=True)
        # column 0 of every bincount = label 0 = background (or dropped region), so it is dropped ([:, 1:])

        if VALIDATE_AGAINST_ANATSEP290:
            # (b) per-gene comparison with the saved anatsep290 matrices, both hemispheres; nothing is written if any gene fails
            calc_left, calc_right = g1['_check'][:, 1:], g2['_check'][:, 1:]
            err_left = np.abs(calc_left - ref_left).max(1) / np.maximum(1., np.abs(ref_left).max(1))
            err_right = np.abs(calc_right - ref_right).max(1) / np.maximum(1., np.abs(ref_right).max(1))
            extraction_qc = pd.DataFrame(dict(gene_index=np.arange(len(paths)), gene_path=paths, relative_error_left=err_left,
                                              relative_error_right=err_right,
                                              passed=(err_left < VALIDATION_RELATIVE_TOL) & (err_right < VALIDATION_RELATIVE_TOL)))
            extraction_qc.to_csv(OUT + 'extraction_validation_both_hemispheres.csv', index=False)
            print(f'check against the saved anatsep290 matrices: {int(extraction_qc.passed.sum())}/{len(paths)} genes pass; '
                  f'max relative error left {err_left.max():.2e}, right {err_right.max():.2e}')
            assert extraction_qc.passed.all(), 'gene extraction does not reproduce BOTH saved anatsep290 matrices; nothing written'

        # (a) genemat1 (left), genemat2 (right, mirrored): genes x parcels, parcels in label order 1..K.
        # CGE_vs_distance.ipynb averages them, G = (genemat1 + genemat2) / 2
        for n in need:
            np.save(OUT + n + '/genemat1.npy', g1[n][:, 1:].astype(np.float32)); np.save(OUT + n + '/genemat2.npy', g2[n][:, 1:].astype(np.float32))
            print(f'  written: {n}/genemat1.npy, genemat2.npy')
    else:
        print('all gene matrices exist and VALIDATE_AGAINST_ANATSEP290 = False: no gene volumes read')

    # ======================================================================
    # Saved gene-matrix quality checks
    # ======================================================================
    # Runs whether the matrices were written in this run or already existed: labels must be 1..K without gaps, both hemisphere files
    # must exist, have one row per gene (202402_done_genes.txt) and one column per parcel, and contain no NaN/inf.
    expected_gene_count = sum(bool(line.strip()) for line in open(GENE_LIST))
    for name, parc in parcs.items():
        assert np.array_equal(np.unique(parc[parc > 0]), np.arange(1, int(parc.max())+1))
        g1_path, g2_path = OUT + name + '/genemat1.npy', OUT + name + '/genemat2.npy'
        if not os.path.isfile(g1_path) or not os.path.isfile(g2_path):
            raise FileNotFoundError(f'{name}: BOTH hemisphere matrices are required')
        g1, g2 = np.load(g1_path), np.load(g2_path)
        shape = (expected_gene_count, int(parc.max()))
        assert g1.shape == g2.shape == shape, (name, g1.shape, g2.shape, shape)
        assert np.isfinite(g1).all() and np.isfinite(g2).all(), name
        print('[matrix QC passed]', name, shape)

    # ======================================================================
    # Parcellation summary table -> overview.csv
    # ======================================================================
    # one row per parcellation: parcels, dropped regions (stray = < 100 voxels), dropped volume, parcel volume
    # (mean and the range covering the central 95% of parcels, in mm^3), volume CV
    ov = []
    for name, atlas, N, restrict in jobs:
        sm = json.load(open(OUT + name + '/summary.json'))
        vol = np.bincount(np.load(OUT + name + '/parcellation.npy').ravel())[1:] / 1000      # mm^3 (0.1 mm voxels)
        ov.append(dict(parcellation=name, atlas=atlas.upper(), coverage={None: 'whole hemisphere', 'subcortex': 'subcortex only', 'cortex': 'cortex + hippocampus only'}[restrict],
                       target_N=N, parcels=sm['n_parcels'], regions_dropped=f"{sm['n_regions_dropped']} of {sm['n_regions']} ({sm['n_dropped_stray_lt100']} stray)",
                       dropped_volume=f"{sm['dropped_volume_fraction']:.2%}", mean_volume_mm3=round(vol.mean(), 2),
                       volume_95pct_range_mm3=f"{np.percentile(vol, 2.5):.2f}–{np.percentile(vol, 97.5):.2f}", volume_cv=round(vol.std() / vol.mean(), 3),
                       folder=OUT + name))
    OV = pd.DataFrame(ov); OV.to_csv(OUT + 'overview.csv', index=False)
    print('\nParcellation overview:')
    print(OV.drop(columns='folder').to_string(index=False))

    # ======================================================================
    # Summary figures
    # ======================================================================
    # overview_parcellations.png: per parcellation, the atlas regions and the parcels (sagittal slice 64, horizontal 150)
    fig, axes = plt.subplots(len(jobs), 3, figsize=(13, 3.1 * len(jobs)))
    for (name, atlas, N, restrict), ax in zip(jobs, axes):
        parc = np.load(OUT + name + '/parcellation.npy'); seg = left_half(SEGDIR + SEG[atlas])
        rng_ = np.random.default_rng(0); lut = np.r_[0, rng_.permutation(parc.max()) + 1]          # shuffled colours so neighbours differ
        ax[0].imshow(np.where(seg[64] > 0, seg[64] % 23 + 1, 0).T, cmap='tab20b', origin='lower', interpolation='nearest'); ax[0].set_title(f'{atlas.upper()} atlas regions, sagittal slice 64', fontsize=8)
        ax[1].imshow(lut[parc[64, :, :]].T, cmap='tab20b', origin='lower', interpolation='nearest'); ax[1].set_title(f'{name}: {parc.max()} parcels (sagittal slice 64)', fontsize=8)
        ax[2].imshow(lut[parc[:, :, 150]].T, cmap='tab20b', origin='lower', interpolation='nearest'); ax[2].set_title('same, horizontal slice 150', fontsize=8)
        for a in ax: a.axis('off')
    plt.tight_layout(); fig.savefig(OUT + 'overview_parcellations.png', dpi=130, bbox_inches='tight'); plt.close(fig)

    # overview_parcel_volumes.png: distribution of parcel volume / mean parcel volume for every parcellation
    fig, ax = plt.subplots(1, 1, figsize=(9, 3.5))
    for name, *_ in jobs:
        vol = np.bincount(np.load(OUT + name + '/parcellation.npy').ravel())[1:]
        ax.hist(vol / vol.mean(), 40, histtype='step', label=name)
    ax.axvline(.75, c='k', ls='--', lw=.6); ax.axvline(4 / 3, c='k', ls='--', lw=.6)
    ax.set_xlabel('parcel volume / mean parcel volume'); ax.legend(fontsize=7); ax.set_title('parcel volumes (dashed: 3/4 and 4/3)')
    plt.tight_layout(); fig.savefig(OUT + 'overview_parcel_volumes.png', dpi=130, bbox_inches='tight'); plt.close(fig)


if __name__ == '__main__':
    main()
