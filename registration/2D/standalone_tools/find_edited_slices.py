#!/usr/bin/env python3
"""
find_edited_slices.py

List which 2D .nii.gz slices were manually altered, by comparing an edited
folder (e.g. ISH_reg_pipeline_data) against an original folder
(e.g. ISH_reg_pipeline_raw), slice by slice.

For each file it reports yes/no columns plus two memo columns:
  memo_background      details of differing pixels OUTSIDE the tissue mask (padding/fill)
  memo_else            everything else: changes on tissue / dark marks, neighbour and
                       orientation match, shape, header, duplicate notes
Columns:
  altered              overall: is the image or header different from the original?
  replaced_by_neighbour image comes from another original slice (+-1..max_offset)
  mirrored             flipped left-right / up-down / transposed
  rotated              rotated 90 / 180 / 270 degrees
  erased               part of the tissue (or marks on it) was painted over: the
                       edited pixels are much flatter than the original ones
  background_only_change  pixels differ ONLY outside the tissue (padding / fill /
                       background), e.g. streaky corners. Often a processing
                       difference rather than a hand edit
  other_change         a change none of the above explains (e.g. a dark mark
                       present in one version only, a shifted/cropped section)
  shape_changed        image size differs from the original slice
  header_changed       pixels identical but affine / voxel size / dtype differ
  missing              file exists in only one of the two folders
  Any column with the same value in every written row (e.g. series when only img
  is checked, or rotated when nothing was rotated) is left out of the CSV; use
  --keep-constant-columns to write them all.

How it compares
  * Images are decoded with nibabel and compared pixel by pixel, allowing a tiny
    tolerance (--atol, default 1e-6) for float rounding. Byte checksums
    are NOT used, because re-saving an unchanged image changes the bytes
    (gzip timestamp, compression level, header fields).
  * For each edited slice, every candidate "source" is tried: the original slice
    at offsets 0, +-1 .. +-max_offset (by position in the sorted list of that
    series, not by the number in the name), each under 8 orientations (identity,
    flips, rotations, transposes). The candidate with the largest fraction of
    exactly-equal pixels is the source.
  * Pixels that still differ from that source are the "residual". A tissue mask
    (pixels darker than the background by --tissue-delta, dilated by --dilate-px)
    splits it: residual only outside tissue -> background_only_change; residual on
    tissue that became much flatter -> erased; anything else -> other_change.
    These are heuristics, so read the memo and look at the image when it matters.

  Direction: "original" = --raw-root, "edited" = --data-root. Words like
  brighter/darker/flat in the memo describe the edited file relative to the
  original.

Nothing is written to either data folder; only the CSV report is written.

compare_series and COLUMNS are also imported by registration/preprocessing/
create_bl_gene_niftis_byslice.ipynb, which writes the report for each compartment it
regenerates.

Usage examples
  # one gene, one marmoset
  python find_edited_slices.py --marmosets R08_0383 --genes 03_gene

  # several marmosets, every ##_gene folder found in both roots
  python find_edited_slices.py --marmosets R08_0383 R08_0457 --out report.csv

  # on the server (paths there differ from the sshfs mounts)
  python find_edited_slices.py --data-root /disk/charissa/ISH_reg_pipeline/data \\
      --raw-root /disk/charissa/ISH_reg_pipeline/raw --marmosets R08_0383

Requires: numpy, nibabel (scipy optional, for dilating the tissue mask)
"""

import argparse
import csv
import datetime
import time
import os
import re
import sys

import numpy as np
import nibabel as nib
try:
    from scipy.ndimage import binary_dilation
except ImportError:  # scipy optional: tissue mask is just not dilated
    binary_dilation = None

DEFAULT_DATA_ROOT = '/home/username/projects_mnt/ISH_reg_pipeline_data'
DEFAULT_RAW_ROOT = '/home/username/projects_mnt/ISH_reg_pipeline_raw'

# orientation name -> (function, kind). kind is '', 'mirror' or 'rotate'
TRANSFORMS = {
    'none':           (lambda a: a,                      ''),
    'flip_LR':        (lambda a: a[:, ::-1],             'mirror'),
    'flip_UD':        (lambda a: a[::-1, :],             'mirror'),
    'rot180':         (lambda a: a[::-1, ::-1],          'rotate'),
    'transpose':      (lambda a: a.T,                    'mirror'),
    'anti_transpose': (lambda a: a[::-1, ::-1].T,        'mirror'),
    'rot90':          (lambda a: np.rot90(a, 1),         'rotate'),
    'rot270':         (lambda a: np.rot90(a, 3),         'rotate'),
}

COLUMNS = ['marmoset', 'gene', 'series', 'file',
           'altered', 'replaced_by_neighbour', 'mirrored', 'rotated', 'erased',
           'background_only_change', 'other_change', 'shape_changed', 'header_changed', 'missing',
           'source_file', 'source_offset', 'orientation', 'pct_pixels_changed',
           'memo_background', 'memo_else']


def yn(b):
    """'yes' or 'no' for a boolean."""
    return 'yes' if b else 'no'


def load(path):
    """Read a NIfTI file. Returns (array without axes of length 1, header, affine)."""
    img = nib.load(path)
    arr = np.asanyarray(img.dataobj)
    arr = np.squeeze(arr)
    return arr, img.header, img.affine


def header_diffs(h1, a1, h2, a2):
    """List what differs between two headers and affines: affine, voxel size, dtype.
    h1, a1 belong to the edited file, h2, a2 to the raw file (the memo reads 'raw -> edited')."""
    out = []
    if not np.allclose(a1, a2, atol=1e-6, equal_nan=True):
        out.append('affine')
    if not np.allclose(h1.get_zooms(), h2.get_zooms(), atol=1e-6):
        out.append(f'voxel size {tuple(map(float, h2.get_zooms()))} -> {tuple(map(float, h1.get_zooms()))}')
    if h1.get_data_dtype() != h2.get_data_dtype():
        out.append(f'dtype {h2.get_data_dtype()} -> {h1.get_data_dtype()}')
    return out


def equal_mask(a, b, atol):
    """Boolean array: True where a and b are equal within atol (exactly equal if atol is 0)."""
    if atol == 0:
        return a == b
    return np.abs(a.astype(np.float64) - b.astype(np.float64)) <= atol


def find_source(edit, raw_list, i, max_offset, atol):
    """Best (offset, orientation, frac_equal) among neighbours and orientations.
    Ties prefer offset 0, then smaller |offset|, then 'none', in TRANSFORMS order."""
    best = None
    offsets = sorted(range(-max_offset, max_offset + 1), key=lambda k: (abs(k), k < 0))
    for k in offsets:
        j = i + k
        if not (0 <= j < len(raw_list)) or raw_list[j] is None:
            continue
        for tname, (f, _) in TRANSFORMS.items():
            cand = f(raw_list[j][0])
            if cand.shape != edit.shape:
                continue
            frac = float(equal_mask(edit, cand, atol).mean())
            if best is None or frac > best[2] + 1e-12:
                best = (k, tname, frac)
            if frac == 1.0:
                return best
    return best


def tissue_mask(src, edit, tissue_delta, dilate_px):
    """Pixels that are tissue (or dark marks) in either image: darker than the
    background (median of the source image's border) by more than tissue_delta."""
    border = np.concatenate([src[0], src[-1], src[:, 0], src[:, -1]]).astype(np.float64)
    bg = float(np.median(border))
    m = (src < bg - tissue_delta) | (edit < bg - tissue_delta)
    if dilate_px > 0 and binary_dilation is not None:
        m = binary_dilation(m, iterations=dilate_px)
    return m, bg


def _region(edit, src, m):
    """Short description of the pixels in mask m: count, %, bounding box, median old -> new."""
    n = int(m.sum())
    ys, xs = np.nonzero(m)
    old, new = np.median(src[m]), np.median(edit[m])
    return (f'{n} px ({100*n/edit.size:.2f}% of image), rows {ys.min()}-{ys.max()}, cols {xs.min()}-{xs.max()}, '
            f'edited px {"brighter" if new > old else "darker"} (median {old:.4f} -> {new:.4f})')


def describe_residual(edit, src, mask_diff, args):
    """Classify the pixels that still differ from the source.
    Returns (kind, memo_background, memo_else); kind is 'background', 'erased' or 'other'.
    The classification uses ALL differing pixels; the two memos describe the part outside
    the tissue mask (background/padding) and the part on tissue/dark marks separately."""
    n = int(mask_diff.sum())
    new = edit[mask_diff].astype(np.float64)
    old = src[mask_diff].astype(np.float64)
    std_new, std_old = float(new.std()), float(old.std())

    tissue, bg = tissue_mask(src, edit, args.tissue_delta, args.dilate_px)
    m_t = mask_diff & tissue
    m_b = mask_diff & ~tissue
    n_t = int(m_t.sum())

    memo_bg = []
    if m_b.any():
        memo_bg.append(f'outside tissue: {_region(edit, src, m_b)}; background ~{bg:.4f}')

    if n_t <= args.background_max_tissue_frac * n:
        kind = 'background'
        if n_t:
            memo_bg.append(f'{n_t} px touch the tissue mask ({100*n_t/n:.1f}% of changed px, under the '
                           f'{100*args.background_max_tissue_frac:.0f}% limit, so counted as background)')
        return kind, '; '.join(memo_bg), ''

    if std_old > 1e-4 and std_new < args.erase_std_ratio * std_old:
        kind, label = 'erased', f'erased/painted over (changed px much flatter, spread {std_old:.4f} -> {std_new:.4f})'
    elif std_old <= 1e-4 < std_new:
        kind, label = 'other', f'edited has marks/content where original is flat (spread {std_old:.1e} -> {std_new:.4f})'
    else:
        kind, label = 'other', f'pixels edited (spread {std_old:.4f} -> {std_new:.4f})'
    return kind, '; '.join(memo_bg), f'{label}: on tissue/dark marks: {_region(edit, src, m_t)}'


def series_files(folder, series):
    """{index_number: filename} for files like <series>_<digits>.nii.gz"""
    pat = re.compile(rf'^{re.escape(series)}_(\d+)\.nii(\.gz)?$')
    out = {}
    if not os.path.isdir(folder):
        return out
    for fn in os.listdir(folder):
        m = pat.match(fn)
        if m:
            out[int(m.group(1))] = fn
    return out


def compare_series(data_dir, raw_dir, series, args, marm, gene):
    """Compare the files <series>_<number>.nii.gz of one edited folder (data_dir) with those of the
    raw folder (raw_dir). Returns one dict per file, with the keys of COLUMNS.
    args holds the settings max_offset, atol, min_match, erase_std_ratio, tissue_delta, dilate_px and
    background_max_tissue_frac (the command-line options of the same names); marm and gene fill the
    columns marmoset and gene."""
    rows = []
    dfiles = series_files(data_dir, series)
    rfiles = series_files(raw_dir, series)
    raw_nums = sorted(rfiles)
    raw_list = []
    for num in raw_nums:
        try:
            raw_list.append(load(os.path.join(raw_dir, rfiles[num])))
        except Exception as e:  # unreadable original
            print(f'  ! cannot read raw {rfiles[num]}: {e}', file=sys.stderr)
            raw_list.append(None)

    # exact duplicates inside each folder, used for memo notes
    def dup_notes(files, loaded_get):
        """{number: [names of identical files]} among files at most max_offset positions apart."""
        nums = sorted(files)
        notes = {}
        cache = {}
        for a_i, a in enumerate(nums):
            for b in nums[a_i + 1:a_i + 1 + args.max_offset]:
                A = cache.setdefault(a, loaded_get(a))
                B = cache.setdefault(b, loaded_get(b))
                if A is not None and B is not None and A.shape == B.shape and np.array_equal(A, B):
                    notes.setdefault(a, []).append(files[b])
                    notes.setdefault(b, []).append(files[a])
        return notes

    raw_by_num = {n: (raw_list[i][0] if raw_list[i] is not None else None) for i, n in enumerate(raw_nums)}
    data_cache = {}

    def get_data(num):
        """Load an edited file once; None if it cannot be read."""
        if num not in data_cache:
            try:
                data_cache[num] = load(os.path.join(data_dir, dfiles[num]))
            except Exception as e:
                print(f'  ! cannot read data {dfiles[num]}: {e}', file=sys.stderr)
                data_cache[num] = None
        return data_cache[num]

    raw_dups = dup_notes(rfiles, lambda n: raw_by_num.get(n))
    data_dups = dup_notes(dfiles, lambda n: (get_data(n) or (None,))[0])

    for num in sorted(set(dfiles) | set(rfiles)):
        fn = dfiles.get(num) or rfiles.get(num)
        r = dict.fromkeys(COLUMNS, '')
        r.update(marmoset=marm, gene=gene, series=series, file=fn)
        for c in ('altered', 'replaced_by_neighbour', 'mirrored', 'rotated', 'erased',
                  'background_only_change', 'other_change', 'shape_changed', 'header_changed', 'missing'):
            r[c] = 'no'
        memo = []

        if num not in rfiles or num not in dfiles:
            r['missing'] = 'yes'
            r['altered'] = 'yes'
            memo.append('only in ' + ('edited (data) folder' if num in dfiles else 'original (raw) folder'))
            r['memo_else'] = '; '.join(memo)
            rows.append(r)
            continue

        i = raw_nums.index(num)
        d = get_data(num)
        if d is None or raw_list[i] is None:
            r['altered'] = 'yes'
            r['other_change'] = 'yes'
            r['memo_else'] = 'could not read file'
            rows.append(r)
            continue
        edit, dh, daff = d
        orig, rh, raff = raw_list[i]

        if edit.shape != orig.shape:
            r['shape_changed'] = 'yes'
            memo.append(f'shape {orig.shape} -> {edit.shape}')

        best = find_source(edit, raw_list, i, args.max_offset, args.atol)

        if best is None or best[2] < args.min_match:
            r['other_change'] = 'yes'
            if best is None:
                same_shape = [raw_list[j] is not None and raw_list[j][0].shape == edit.shape
                              for j in range(len(raw_list))]
                hits = [rfiles[raw_nums[j]] for j, s in enumerate(same_shape) if s]
                memo.append('no original slice within +-%d has this shape in any orientation'
                            % args.max_offset + (f'; same shape as {", ".join(hits[:5])}' if hits else ''))
            else:
                k, t, frac = best
                memo.append(f'no confident source; closest is {rfiles[raw_nums[i+k]]} ({k:+d}, {t}) '
                            f'with only {100*frac:.1f}% equal pixels')
        else:
            k, t, frac = best
            src_arr = TRANSFORMS[t][0](raw_list[i + k][0])
            kind = TRANSFORMS[t][1]
            r['source_file'] = rfiles[raw_nums[i + k]]
            r['source_offset'] = f'{k:+d}'
            r['orientation'] = t
            if k != 0:
                r['replaced_by_neighbour'] = 'yes'
                memo.append(f'replaced by original {rfiles[raw_nums[i+k]]} ({k:+d})')
            if kind == 'mirror':
                r['mirrored'] = 'yes'
                memo.append(t)
            elif kind == 'rotate':
                r['rotated'] = 'yes'
                memo.append(t)
            mask_diff = ~equal_mask(edit, src_arr, args.atol)
            r['pct_pixels_changed'] = f'{100*mask_diff.mean():.3f}'
            if mask_diff.any():
                kind, m_bg, m_else = describe_residual(edit, src_arr, mask_diff, args)
                r[{'background': 'background_only_change', 'erased': 'erased',
                   'other': 'other_change'}[kind]] = 'yes'
                r['memo_background'] = m_bg
                if m_else:
                    memo.append(m_else)

        hd = header_diffs(dh, daff, rh, raff) if edit.shape == orig.shape else []
        if hd:
            r['header_changed'] = 'yes'
            memo.append('header: ' + ', '.join(hd))

        if num in raw_dups:
            memo.append('note: original is identical to original ' + ', '.join(raw_dups[num]))
        if num in data_dups:
            memo.append('note: identical to edited ' + ', '.join(data_dups[num]))

        r['altered'] = yn(any(r[c] == 'yes' for c in (
            'replaced_by_neighbour', 'mirrored', 'rotated', 'erased',
            'background_only_change', 'other_change',
            'shape_changed', 'header_changed')))
        r['memo_else'] = '; '.join(memo)
        rows.append(r)
    return rows


def main():
    """Compare the chosen marmosets, gene folders and series, write the CSV report and print a summary."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data-root', default=DEFAULT_DATA_ROOT, help='edited folder root (default: %(default)s)')
    p.add_argument('--raw-root', default=DEFAULT_RAW_ROOT, help='original folder root (default: %(default)s)')
    p.add_argument('--marmosets', nargs='+', required=True, help='e.g. R08_0383 R08_0457')
    p.add_argument('--genes', nargs='*', default=None,
                   help='e.g. 03_gene 05_gene (default: every ##_gene folder present in both roots)')
    p.add_argument('--series', nargs='+', default=['img', 'imgR'],
                   help='file prefixes to check (default: img imgR; imgB/imgG/imgRGB are skipped)')
    p.add_argument('--max-offset', type=int, default=2, help='check neighbours up to +-N slices (default: 2)')
    p.add_argument('--atol', type=float, default=1e-6,
                   help='pixel tolerance for "equal" (default 1e-6). The raw files differ from untouched '
                        'data files by ~1e-16 float rounding, so 0 (exact) flags everything')
    p.add_argument('--min-match', type=float, default=0.5,
                   help='min fraction of equal pixels to accept a source slice (default: 0.5)')
    p.add_argument('--erase-std-ratio', type=float, default=0.5,
                   help='tissue residual counts as erased if its spread drops below this fraction of the original (default 0.5)')
    p.add_argument('--tissue-delta', type=float, default=0.03,
                   help='pixels darker than background by more than this are tissue/marks (default 0.03, for 0-1 images)')
    p.add_argument('--dilate-px', type=int, default=3,
                   help='grow the tissue mask by this many pixels (default 3)')
    p.add_argument('--background-max-tissue-frac', type=float, default=0.05,
                   help='a change counts as background-only if at most this fraction of its pixels touch '
                        'the tissue mask (default 0.05; streaky padding has a few dark pixels)')
    p.add_argument('--out', default=None,
                   help='CSV path (default: edited_slices_<date>.csv in the current folder)')
    p.add_argument('--only-altered', action='store_true', help='write only rows with altered = yes')
    p.add_argument('--keep-constant-columns', action='store_true',
                   help='write every column, even ones with the same value in every row '
                        '(by default these are left out)')
    args = p.parse_args()

    out = args.out or f'edited_slices_{datetime.date.today():%Y%m%d}.csv'
    all_rows = []
    timings = []
    t_start = time.perf_counter()
    gene_pat = re.compile(r'^\d\d_gene$')
    for marm in args.marmosets:
        ddir, rdir = os.path.join(args.data_root, marm), os.path.join(args.raw_root, marm)
        if args.genes:
            genes = args.genes
        else:
            genes = sorted(g for g in os.listdir(rdir) if gene_pat.match(g)
                           and os.path.isdir(os.path.join(ddir, g)))
        skipped = sorted(g for g in os.listdir(rdir) if gene_pat.match(g)
                         and not os.path.isdir(os.path.join(ddir, g))) if not args.genes else []
        if skipped:
            print(f'{marm}: no matching data folder for {", ".join(skipped)} (skipped)', file=sys.stderr)
        for gene in genes:
            t_gene = time.perf_counter()
            for s in args.series:
                t0 = time.perf_counter()
                print(f'{marm} {gene} {s}_ ...', file=sys.stderr, flush=True)
                rows = compare_series(os.path.join(ddir, gene), os.path.join(rdir, gene), s, args, marm, gene)
                n_alt = sum(r['altered'] == 'yes' for r in rows)
                print(f'    {len(rows)} files, {n_alt} altered  ({time.perf_counter() - t0:.1f} s)', file=sys.stderr)
                all_rows.extend(rows)
            timings.append((marm, gene, time.perf_counter() - t_gene))
            print(f'  {marm} {gene} done in {timings[-1][2]:.1f} s', file=sys.stderr, flush=True)

    write_rows = [r for r in all_rows if r['altered'] == 'yes'] if args.only_altered else all_rows
    # leave out columns with only one value in every row (e.g. series, rotated, missing all 'no'):
    # they flag nothing and only add columns to check by hand
    columns = COLUMNS if args.keep_constant_columns else \
        [c for c in COLUMNS if c in ('marmoset', 'gene', 'file') or len({r[c] for r in write_rows}) > 1]
    dropped = [c for c in COLUMNS if c not in columns]
    if dropped:
        print(f'columns left out (one value in every row): {", ".join(dropped)}', file=sys.stderr)
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        w.writeheader()
        w.writerows(write_rows)

    print('\ntime per gene folder:', file=sys.stderr)
    for marm, gene, t in timings:
        print(f'  {marm} {gene}  {t:7.1f} s', file=sys.stderr)
    print(f'  total          {time.perf_counter() - t_start:7.1f} s', file=sys.stderr)

    n_alt = sum(r['altered'] == 'yes' for r in all_rows)
    print(f'\n{len(all_rows)} files checked, {n_alt} altered. Report: {os.path.abspath(out)}', file=sys.stderr)
    for c in ('replaced_by_neighbour', 'mirrored', 'rotated', 'erased', 'background_only_change', 'other_change',
              'shape_changed', 'header_changed', 'missing'):
        print(f'  {c:22s} {sum(r[c] == "yes" for r in all_rows)}', file=sys.stderr)


if __name__ == '__main__':
    main()
