#!/usr/bin/env python3
"""Accuracy of ANTs-placed landmarks vs. manually corrected landmarks.

Annotation protocol
-------------------
Each annotator started from the ANTs landmarks and moved them by hand to where they judged the
anatomical point to be. A human landmark is therefore a correction of the ANTs point, and the
ANTs-to-human distance is the size of that correction. A landmark the annotator did not move
sits at (almost) exactly the ANTs position: these are detected and reported as "unmoved"
(--unmoved-tol, default 1 µm) and can be excluded with --drop-unmoved.

Metric
------
Landmark displacement = Euclidean distance between the SAME landmark (matched by name, same
side) placed by two raters in the SAME image: the target registration error (TRE; Fitzpatrick
& West 1998), the standard landmark metric in registration benchmarks (DIR-Lab, Castillo et al.
2009; ANHIR, Borovec et al. 2020; Learn2Reg, Hering et al. 2022).

Coordinates in the .ano.json files are in mm, in each brain's native section-stack space (all
points fall inside gene_org.nii.gz: 44.6 x 267.9 x 44.6 µm voxels, y = section axis). They are
used at full precision: every value is parsed as float64, checked to keep all of its digits,
differences are taken in mm and only then converted to µm, and pairwise distances are
cross-checked against exact Decimal arithmetic. Results are in µm, unrounded in CSVs.

Regions (left + right combined)
-------------------------------
Every distance is computed per landmark and side (left only with left, right only with right).
Only afterwards are the two sides of a structure pooled into one region, e.g. 'STN left' and
'STN right' -> 'STN'. Name variants are unified ('from Cerebellum left' = front Cerebellum,
'SupThalamus'/'supThalamus'). Midline landmarks without a side stay as they are. In a region,
pooled statistics use every (image, side) value; tests use one value per image (mean of the
sides), so pooling the sides does not inflate n.

Analyses (per image = one gene section stack)
---------------------------------------------
M  PRIMARY: median consensus. Reference = geometric median of the annotators' landmarks (the
   3D point minimising the summed Euclidean distance; rotation-invariant and robust to one
   outlying annotator of five). Coordinate-wise median reported as a variant.
   M_full  ANTs -> median of all annotators (headline TRE).
   M_loo   fair paired comparison: each annotator -> median of the OTHER annotators, and ANTs
           -> the same leave-one-out median (same reference, same size).
N  Anchoring-aware null (sign-flip test). Annotators started from ANTs, so the annotator median
   lies some distance from ANTs from annotator scatter alone, even if ANTs is correct. Under
   H0 "ANTs is at the true point and annotators scatter symmetrically around it", flipping the
   sign of any annotator's correction vector (human - ANTs) is equally likely, so the exact
   null distribution of |ANTs -> median| comes from all 2^n sign patterns. Excess = observed -
   null expectation estimates systematic ANTs error. If annotators under-correct because they
   start at ANTs, this estimate is conservative (biased towards 0).
A  Best pair (secondary). Among the human raters, the pair (a, b) whose landmarks are closest
   gives the human baseline d(a, b). ANTs error = distance from ANTs to the closer of a and b.
   Sensitivity variant: distance from ANTs to the midpoint of (a, b).
A' Rater-swap control for A. The human baseline is a minimum over C(n,2) pairs and the ANTs
   error a minimum over 2 distances, so A favours the humans. Here each human in turn plays
   "ANTs" against the other n-1 humans with exactly the same procedure, and ANTs is scored
   against the same n-1 humans.
B  Consensus TRE (DIR-Lab / ANHIR style). Reference = mean of the human landmarks. Fair
   version: each human vs. the leave-one-out mean of the others, ANTs vs. the same mean.
C  Mean pairwise distance and the Williams index (Williams 1976; Chalana & Kim 1997):
   WI = mean_j 1/D(ANTs, h_j) / mean_{j<k} 1/D(h_j, h_k), D = image-level mean distance.

Because the humans are anchored to ANTs, B and C favour ANTs (it is the common starting point).
Read the ANTs-to-human distances as "how far annotators moved ANTs", and compare them with
how far annotators disagree with each other.

Correction-direction diagnostic (per region)
--------------------------------------------
For each region: the spread of (human - ANTs) per axis, and the mean correlation of those
offsets between annotators. If ANTs is consistently wrong at a landmark, annotators move it in
the same direction (positive correlation). Correlation ~0 means the corrections do not agree
in direction, i.e. the ANTs-human distance mostly reflects annotator scatter.

Statistics: tests use image-level means (paired Wilcoxon signed-rank); CIs use a hierarchical
bootstrap (resample brains, then images). Per-region tests are Holm-corrected.

Inputs and outputs
------------------
Reads   <data-root>/<marmoset>/<gene folder>/<set>/marmoset_landmarks_<rater>.ano.json, one file per rater; the
        rater ANTS holds the ANTs landmarks. If present, <data-root>/<marmoset>/<gene folder>/gene_org.nii.gz is
        read for its voxel size (printed only).
Writes  to ../results/<set>/ (or --out): rater_copy_check.csv, unmoved_points.csv, pairwise_distances_um.csv,
        median_per_landmark.csv, best_pair_per_landmark.csv, consensus_per_landmark.csv,
        correction_diagnostic_by_region.csv, summary_overall.csv, summary_per_axis.csv, summary_by_region.csv,
        run_log.txt (the printed text) and, unless --no-figures, fig1_median_consensus, fig2_per_region,
        fig3_per_image_paired and fig4_best_pair_secondary (.png and .svg).

Usage
-----
  python landmark_displacement.py                          # landmarks/ (22 points, 13 regions)
  python landmark_displacement.py --set annotations        # annotations/ (7 points)
  python landmark_displacement.py --drop-unmoved           # leave out points never moved from ANTs
Needs numpy, scipy, matplotlib (nibabel optional, for voxel size).
"""
import argparse, csv, glob, html, itertools, json, os, re, sys, time
from collections import defaultdict
from decimal import Decimal, getcontext

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA = os.path.normpath(os.path.join(HERE, '../../../data_shared/2022_adult_run1_from_nora'))
DEFAULT_OUT = os.path.normpath(os.path.join(HERE, '../results'))
PIPELINE = 'ANTS'        # rater name of the ANTs landmarks (file marmoset_landmarks_ANTS.ano.json)
AXES = ('x', 'y', 'z')   # y = section (through-plane) axis in gene_org space
UM = 1000.0              # mm -> µm, applied after differencing
getcontext().prec = 50

# region names: lower-case base name -> display name (unifies the spelling and case variants in the files)
# Abbreviations follow the paper's abbreviation list (ac, cc, ic); MB, STN, cerebellum, pons and
# midline1 are kept as named in the landmark files.
REGION_ALIASES = {
    'from cerebellum': 'front Cerebellum',         # 'from Cerebellum left' = front Cerebellum, left
    'front cerebellum': 'front Cerebellum',
    'anterior commisure': 'ac',                    # anterior commissure
    'anterior cc': 'cc, anterior (midline)',       # corpus callosum
    'antcctip': 'cc, anterior tip',
    'intersection alic/ac': 'ic/ac intersection',  # anterior limb of the internal capsule x ac
    'anterior thalamus': 'thalamus, anterior',
    'latthalamus': 'thalamus, lateral',
    'supthalamus': 'thalamus, superior',           # 'SupThalamus left' / 'supThalamus right'
}


# ----------------------------------------------------------------------------- io
def retry(fn, *a, tries=8, **k):
    """The data sit on sshfs, which occasionally returns EPERM for a readable file."""
    for i in range(tries):
        try:
            return fn(*a, **k)
        except (PermissionError, OSError):
            if i == tries - 1:
                raise
            time.sleep(1.5)


def read_json_decimal(path):
    """Read a JSON file with every number parsed as Decimal (all digits are kept)."""
    with open(path) as fh:
        return json.load(fh, parse_float=Decimal, parse_int=Decimal)


def clean_name(name):
    """Landmark name without HTML tags and entities, with single spaces."""
    return re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', '', name))).strip()


def region_of(landmark):
    """'STN left' -> ('STN', 'left'); 'midline1' -> ('midline1', '')."""
    m = re.match(r'^(.*?)\s+(left|right)$', landmark, flags=re.I)
    base, side = (m.group(1), m.group(2).lower()) if m else (landmark, '')
    return REGION_ALIASES.get(base.lower(), base), side


def load(data_root, subset):
    """-> mm[(mid, gene)][rater][landmark] = float64 xyz (mm); dec[...] = Decimal xyz (mm);
    number of files used; names of the files that were skipped. Exits if a coordinate loses digits as float64."""
    mm, dec = defaultdict(dict), defaultdict(dict)
    files = sorted(glob.glob(os.path.join(data_root, '*', '*', subset, 'marmoset_landmarks_*.ano.json')))
    if not files:
        sys.exit(f'no landmark files under {data_root}/*/*/{subset}/')
    lossy, skipped = 0, []
    for f in files:
        mid, gene = f.split(os.sep)[-4:-2]
        rater = re.sub(r'^marmoset_landmarks_|\.ano\.json$', '', os.path.basename(f))
        if '_cmp_' in rater:          # per-gene extra files in annotations/
            skipped.append(os.path.basename(f))
            continue
        d = retry(read_json_decimal, f)
        lm_f, lm_d = {}, {}
        for ann in d['annotations']:
            for p in ann['points']:
                n = clean_name(p['name'])
                if n in lm_f:
                    sys.exit(f'duplicate landmark {n!r} in {f}')
                c = list(p['coords'])
                if len(c) == 4:       # homogeneous coordinate written by the viewer
                    if c[3] != 1:
                        sys.exit(f'4th coordinate {c[3]} != 1 in {f} ({n})')
                    c = c[:3]
                if len(c) != 3:
                    sys.exit(f'{len(c)} coordinates in {f} ({n})')
                xyz = np.array([float(v) for v in c])
                lossy += sum(Decimal(repr(float(v))) != v and Decimal(float(v)) != v for v in c)
                lm_f[n], lm_d[n] = xyz, c
        mm[(mid, gene)][rater], dec[(mid, gene)][rater] = lm_f, lm_d
    if lossy:
        sys.exit(f'{lossy} coordinate values lose digits as float64 - aborting')
    return mm, dec, len(files) - len(skipped), skipped


def voxel_size(data_root, images):
    """Voxel size (µm; x, y, z) of gene_org.nii.gz for each image that has one. {} if nibabel is not installed."""
    try:
        import nibabel as nib
    except ImportError:
        return {}
    out = {}
    for mid, gene in images:
        f = os.path.join(data_root, mid, gene, 'gene_org.nii.gz')
        if os.path.exists(f):
            out[(mid, gene)] = np.array(retry(lambda: nib.load(f).header.get_zooms()[:3]), float) * UM
    return out


def write_csv(path, rows, header):
    """Floats are written with str(), i.e. the shortest repr that round-trips (no rounding)."""
    with open(path, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows([[float(v) if isinstance(v, np.floating) else v for v in r] for r in rows])


# ----------------------------------------------------------------------------- qc
def find_copies(mm, humans_all):
    """Rater pairs with identical coordinates for every landmark of an image."""
    rows, identical = [], defaultdict(int)
    for img, rs in sorted(mm.items()):
        for a, b in itertools.combinations(sorted(r for r in rs if r in humans_all), 2):
            common = sorted(set(rs[a]) & set(rs[b]))
            same = sum(np.array_equal(rs[a][n], rs[b][n]) for n in common)
            rows.append([img[0], img[1], a, b, len(common), same])
            if common and same == len(common):
                identical[(a, b)] += 1
    return rows, identical


# ----------------------------------------------------------------------------- stats
def holm(pvals):
    """Holm-adjusted p-values, in the order of the input."""
    p = np.asarray(pvals, float)
    adj, running = np.empty_like(p), 0.0
    for rank, i in enumerate(np.argsort(p)):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def hier_boot(groups, stat, n_boot, rng):
    """groups: list (per brain) of 2D arrays (images x k). Resample brains, then images."""
    vals = np.empty(n_boot)
    for b in range(n_boot):
        brains = rng.integers(0, len(groups), len(groups))
        parts = [groups[i][rng.integers(0, len(groups[i]), len(groups[i]))] for i in brains]
        vals[b] = stat(np.concatenate(parts))
    return np.nanpercentile(vals, [2.5, 97.5])


def wilcoxon(x, y):
    """Paired two-sided Wilcoxon signed-rank test on the pairs without NaN -> (statistic, p).
    (nan, 1.0) with fewer than 2 pairs or when all differences are 0."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    if len(x) < 2 or np.allclose(x - y, 0):
        return np.nan, 1.0
    r = stats.wilcoxon(x, y, zero_method='wilcox', alternative='two-sided')
    return r.statistic, r.pvalue


def describe(v):
    """Statistics of the values that are not NaN: n, mean, SD, median, quartiles, 90th percentile, maximum."""
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    return dict(n=len(v), mean=v.mean(), sd=v.std(ddof=1), median=np.median(v),
                q1=np.percentile(v, 25), q3=np.percentile(v, 75), p90=np.percentile(v, 90), max=v.max())


def dist_um(u, v):
    """Distance in µm between two mm vectors: difference in mm first, then scale."""
    return float(np.linalg.norm(u - v)) * UM


def geometric_median(pts, tol=1e-12, max_iter=10000):
    """Weiszfeld's algorithm (with the Vardi & Zhang 2000 step when an iterate hits a data point).
    pts: (n, 3) in mm. Returns the point minimising sum_i ||pts_i - m||."""
    pts = np.asarray(pts, float)
    if len(pts) == 1:
        return pts[0].copy()
    m = pts.mean(0)
    for _ in range(max_iter):
        d = np.linalg.norm(pts - m, axis=1)
        at = d < 1e-15
        w = 1.0 / np.where(at, 1.0, d)
        w[at] = 0.0
        T = (w[:, None] * pts).sum(0) / w.sum()
        if at.any():  # Vardi-Zhang step
            R = (w[:, None] * (pts - m)).sum(0)
            r = np.linalg.norm(R)
            eta = at.sum()
            T = m if r <= eta else (1 - eta / r) * T + min(1.0, eta / r) * m
        if np.linalg.norm(T - m) < tol:
            return T
        m = T
    return m


# all 2^n sign patterns (+1 / -1 per annotator) for n = 2 .. 11 annotators
SIGNS = {n: np.array(list(itertools.product([1.0, -1.0], repeat=n))) for n in range(2, 12)}


def signflip_null(offsets):
    """offsets: (n, 3) human - ANTs (mm). Exact null of |geometric median| over all 2^n sign flips."""
    return np.array([np.linalg.norm(geometric_median(s[:, None] * offsets)) for s in SIGNS[len(offsets)]])


def nan_corr(a, b):
    """Pearson r of the pairs without NaN; NaN with fewer than 3 pairs."""
    ok = ~(np.isnan(a) | np.isnan(b))
    return np.corrcoef(a[ok], b[ok])[0, 1] if ok.sum() > 2 else np.nan


# ----------------------------------------------------------------------------- main
def main():
    """Load the landmarks, run the checks, compute the analyses M, N, A, A', B and C for every image and landmark,
    and write the tables, run_log.txt and the figures (see the top of this file)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-root', default=DEFAULT_DATA)
    ap.add_argument('--set', default='landmarks', choices=['landmarks', 'annotations'],
                    help='landmarks/ (22-point sets) or annotations/ (7-point sets)')
    ap.add_argument('--out', default=None, help='default: ../results/<set>')
    ap.add_argument('--exclude-raters', default='auto',
                    help='"auto" (default) drops a rater whose coordinates are an exact copy of another '
                         'rater\'s in every landmark of an image; or a comma-separated list; or "" for none')
    ap.add_argument('--unmoved-tol', type=float, default=1.0,
                    help='a human point within this many µm of the ANTs point counts as unmoved (default 1)')
    ap.add_argument('--drop-unmoved', action='store_true',
                    help='leave unmoved human points out of the comparisons (default: keep, report)')
    ap.add_argument('--min-humans', type=int, default=3)
    ap.add_argument('--n-boot', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--no-figures', action='store_true')
    args = ap.parse_args()
    out = args.out or os.path.join(DEFAULT_OUT, args.set)
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    log = []

    def say(*a):
        """Print a line and keep it for run_log.txt."""
        s = ' '.join(str(x) for x in a)
        print(s)
        log.append(s)

    mm, dec, nfiles, skipped = load(args.data_root, args.set)
    raters_all = sorted({r for rs in mm.values() for r in rs})
    humans_all = [r for r in raters_all if r != PIPELINE]
    say(f'[{args.set}/] {nfiles} files, {len(mm)} images, raters: {", ".join(raters_all)}')
    if skipped:
        say(f'  not used (per-gene extras): {len(skipped)} files, e.g. {skipped[0]}')
    say('  all coordinates keep every decimal digit as float64 (checked)')

    # --- copies
    qc_rows, identical = find_copies(mm, humans_all)
    write_csv(os.path.join(out, 'rater_copy_check.csv'), qc_rows,
              ['marmoset', 'gene_folder', 'rater_a', 'rater_b', 'n_common_landmarks', 'n_identical_landmarks'])
    if args.exclude_raters == 'auto':
        excluded = set()
        for (a, b), n in sorted(identical.items()):
            if a not in excluded:
                excluded.add(b)
    else:
        excluded = {r for r in args.exclude_raters.split(',') if r}
    for (a, b), n in sorted(identical.items()):
        say(f'  QC: {a} and {b} identical in every landmark in {n} image(s) -> '
            + ('excluded ' + (b if b in excluded else a) if {a, b} & excluded else 'NOT EXCLUDED'))
    humans = [r for r in humans_all if r not in excluded]
    say(f'  humans used: {", ".join(humans)}; excluded: {", ".join(sorted(excluded)) or "none"}')

    # --- landmark names and regions; every distance is computed within one landmark (= one side)
    sets_ = [set(lm) for rs in mm.values() for lm in rs.values()]
    landmarks = sorted(set.intersection(*sets_))
    extra = sorted(set.union(*sets_) - set(landmarks))
    say(f'  {len(landmarks)} landmarks present in every file' + (f'; ignored (not in every file): {extra}' if extra else ''))
    reg_side = [region_of(n) for n in landmarks]
    regions = sorted({r for r, _ in reg_side}, key=str.lower)
    reg_idx = {r: [i for i, (rr, _) in enumerate(reg_side) if rr == r] for r in regions}
    for r in regions:
        sides = [reg_side[i][1] for i in reg_idx[r]]
        if len(sides) != len(set(sides)):
            sys.exit(f'region {r!r} has duplicate sides: {[landmarks[i] for i in reg_idx[r]]}')
    say(f'  {len(regions)} regions (left + right combined): '
        + '; '.join(f'{r} <- ' + ' + '.join(repr(landmarks[i]) for i in reg_idx[r]) for r in regions))

    # images used: those with the ANTs landmarks and at least --min-humans annotators.
    # P[image][rater] = (L, 3) float64 array in mm; PD = the same coordinates as Decimal. The L landmarks are in the
    # order of `landmarks`.
    images, P, PD = [], {}, {}
    for img, rs in sorted(mm.items()):
        hs = [h for h in humans if h in rs]
        if PIPELINE not in rs or len(hs) < args.min_humans:
            say(f'  skip {img}: pipeline={"yes" if PIPELINE in rs else "no"}, humans={len(hs)}')
            continue
        images.append(img)
        P[img] = {r: np.stack([rs[r][n] for n in landmarks]) for r in [PIPELINE] + hs}
        PD[img] = {r: [dec[img][r][n] for n in landmarks] for r in [PIPELINE] + hs}
    say(f'  {len(images)} images, {len({i[0] for i in images})} marmosets, '
        f'humans per image: {sorted({len(P[i]) - 1 for i in images})}')
    vs = voxel_size(args.data_root, images)
    if vs:
        say('  gene_org voxel size (µm, x/y/z): ' + ' / '.join(f'{v:.1f}' for v in np.median(np.array(list(vs.values())), 0)))

    L = len(landmarks)

    # --- unmoved human points (never moved away from the ANTs starting position)
    unmoved_rows, unmoved = [], {}
    cnt_rater, cnt_region = defaultdict(int), defaultdict(int)
    for img in images:
        hs = [r for r in P[img] if r != PIPELINE]
        U = np.zeros((len(hs), L), bool)
        for h_i, h in enumerate(hs):
            for li in range(L):
                d = dist_um(P[img][h][li], P[img][PIPELINE][li])
                if d <= args.unmoved_tol:
                    U[h_i, li] = True
                    unmoved_rows.append([*img, landmarks[li], reg_side[li][0], reg_side[li][1], h, d])
                    cnt_rater[h] += 1
                    cnt_region[reg_side[li][0]] += 1
        unmoved[img] = U
    write_csv(os.path.join(out, 'unmoved_points.csv'), unmoved_rows,
              ['marmoset', 'gene_folder', 'landmark', 'region', 'side', 'rater', 'distance_to_ants_um'])
    n_hpts = sum(U.size for U in unmoved.values())
    say(f'  unmoved human points (<= {args.unmoved_tol:g} µm from ANTs): {len(unmoved_rows)} of {n_hpts}'
        + (f'; by rater {dict(cnt_rater)}; by region {dict(cnt_region)}' if unmoved_rows else '')
        + (' -> dropped' if args.drop_unmoved and unmoved_rows else ' -> kept' if unmoved_rows else ''))
    if unmoved_rows:
        closest = min(r[-1] for r in unmoved_rows)
    else:
        closest = min(dist_um(P[i][h][li], P[i][PIPELINE][li]) for i in images for h in P[i] if h != PIPELINE
                      for li in range(L))
        say(f'  closest human point to its ANTs point: {closest:.3f} µm')

    # --- all analyses, per image and landmark
    # rec[measure] = (images x landmarks) array in µm; NaN where fewer than --min-humans annotators are left
    rec = defaultdict(lambda: np.full((len(images), L), np.nan))
    long_rows, A_rows, B_rows, M_rows = [], [], [], []
    NULLS = {}
    max_dec_err = 0.0

    for ii, img in enumerate(images):
        R = P[img]
        hs = [r for r in R if r != PIPELINE]
        X = np.stack([R[h] for h in hs])  # (H, L, 3) mm
        A = R[PIPELINE]                   # (L, 3) mm

        # every pair of raters (ANTs included): distance per landmark, as float64 and as exact Decimal
        for a, b in itertools.combinations([PIPELINE] + hs, 2):
            for li in range(L):
                dmm = R[a][li] - R[b][li]
                d = float(np.linalg.norm(dmm)) * UM
                exact = float(sum((x - y) ** 2 for x, y in zip(PD[img][a][li], PD[img][b][li])).sqrt() * 1000)
                max_dec_err = max(max_dec_err, abs(d - exact))
                um_flag = any(unmoved[img][hs.index(r), li] for r in (a, b) if r != PIPELINE)
                long_rows.append([*img, landmarks[li], *reg_side[li], a, b, *(dmm * UM), exact, um_flag])

        # the analyses, one landmark (one side) at a time
        for li in range(L):
            lm, (reg, side) = landmarks[li], reg_side[li]
            valid = [h for h in range(len(hs)) if not (args.drop_unmoved and unmoved[img][h, li])]
            if len(valid) < args.min_humans:
                continue
            Xl = X[valid, li]             # (h, 3) mm, this landmark (this side) only
            names = [hs[v] for v in valid]
            a = A[li]
            pairs = list(itertools.combinations(range(len(valid)), 2))

            # M: median consensus
            gm = geometric_median(Xl)
            rec['M_ants_full'][ii, li] = dist_um(a, gm)
            rec['Mc_ants_full'][ii, li] = dist_um(a, np.median(Xl, 0))
            m_h, m_a = [], []
            for h in range(len(valid)):
                gmh = geometric_median(np.delete(Xl, h, axis=0))
                m_h.append(dist_um(Xl[h], gmh))
                m_a.append(dist_um(a, gmh))
            rec['M_human_loo'][ii, li], rec['M_ants_loo'][ii, li] = np.mean(m_h), np.mean(m_a)
            rec['M_human_full'][ii, li] = np.mean([dist_um(Xl[h], gm) for h in range(len(valid))])
            # N: sign-flip null for |ANTs -> median|
            null = signflip_null(Xl - a) * UM
            NULLS[(ii, li)] = null
            rec['N_null_mean'][ii, li] = null.mean()
            rec['N_excess'][ii, li] = rec['M_ants_full'][ii, li] - null.mean()
            M_rows.append([*img, lm, reg, side, len(valid), rec['M_ants_full'][ii, li], rec['Mc_ants_full'][ii, li],
                           rec['M_human_full'][ii, li], np.mean(m_a), np.mean(m_h), null.mean(),
                           rec['N_excess'][ii, li], float(np.mean(null >= rec['M_ants_full'][ii, li] - 1e-9))])

            # A: best pair
            dhh = np.array([dist_um(Xl[j], Xl[k]) for j, k in pairs])
            j, k = pairs[int(np.argmin(dhh))]
            dA = [dist_um(a, Xl[j]), dist_um(a, Xl[k])]
            closer = (j, k)[int(np.argmin(dA))]
            comp_a = np.abs(a - Xl[closer]) * UM
            comp_h = np.abs(Xl[j] - Xl[k]) * UM
            mid = dist_um(a, (Xl[j] + Xl[k]) / 2)
            rec['A_hh'][ii, li], rec['A_ants'][ii, li], rec['A_ants_mid'][ii, li] = dhh.min(), min(dA), mid
            for ax in range(3):
                rec[f'A_hh_{AXES[ax]}'][ii, li] = comp_h[ax]
                rec[f'A_ants_{AXES[ax]}'][ii, li] = comp_a[ax]
            A_rows.append([*img, lm, reg, side, len(valid), names[j], names[k], dhh.min(), names[closer],
                           min(dA), mid, *comp_h, *comp_a])

            # A': rater swap
            sw_h, sw_a = [], []
            for h in range(len(valid)):
                rp = list(itertools.combinations([r for r in range(len(valid)) if r != h], 2))
                a_, b_ = rp[int(np.argmin([dist_um(Xl[p], Xl[q]) for p, q in rp]))]
                sw_h.append(min(dist_um(Xl[h], Xl[a_]), dist_um(Xl[h], Xl[b_])))
                sw_a.append(min(dist_um(a, Xl[a_]), dist_um(a, Xl[b_])))
            rec['Asw_human'][ii, li], rec['Asw_ants'][ii, li] = np.mean(sw_h), np.mean(sw_a)

            # B: consensus
            rec['B_ants_full'][ii, li] = dist_um(a, Xl.mean(0))
            loo_h, loo_a, ax_h, ax_a = [], [], [], []
            for h in range(len(valid)):
                c = np.delete(Xl, h, axis=0).mean(0)
                loo_h.append(dist_um(Xl[h], c))
                loo_a.append(dist_um(a, c))
                ax_h.append(np.abs(Xl[h] - c) * UM)
                ax_a.append(np.abs(a - c) * UM)
            rec['B_human_loo'][ii, li], rec['B_ants_loo'][ii, li] = np.mean(loo_h), np.mean(loo_a)
            for ax in range(3):
                rec[f'B_human_loo_{AXES[ax]}'][ii, li] = np.mean(ax_h, 0)[ax]
                rec[f'B_ants_loo_{AXES[ax]}'][ii, li] = np.mean(ax_a, 0)[ax]

            # C: mean pairwise
            rec['C_hh_mean'][ii, li] = dhh.mean()
            rec['C_ah_mean'][ii, li] = np.mean([dist_um(a, Xl[h]) for h in range(len(valid))])
            B_rows.append([*img, lm, reg, side, len(valid), rec['B_ants_full'][ii, li], np.mean(loo_h),
                           np.mean(loo_a), dhh.mean(), rec['C_ah_mean'][ii, li]])

    say(f'  float64 vs exact Decimal pairwise distance: max |difference| = {max_dec_err:.3g} µm')
    write_csv(os.path.join(out, 'pairwise_distances_um.csv'), long_rows,
              ['marmoset', 'gene_folder', 'landmark', 'region', 'side', 'rater_a', 'rater_b',
               'dx_um', 'dy_um', 'dz_um', 'distance_um', 'involves_unmoved_point'])
    write_csv(os.path.join(out, 'best_pair_per_landmark.csv'), A_rows,
              ['marmoset', 'gene_folder', 'landmark', 'region', 'side', 'n_humans', 'best_pair_a', 'best_pair_b',
               'human_best_pair_um', 'closer_human_to_ants', 'ants_to_closer_human_um', 'ants_to_best_pair_midpoint_um',
               'human_abs_dx_um', 'human_abs_dy_um', 'human_abs_dz_um', 'ants_abs_dx_um', 'ants_abs_dy_um', 'ants_abs_dz_um'])
    write_csv(os.path.join(out, 'median_per_landmark.csv'), M_rows,
              ['marmoset', 'gene_folder', 'landmark', 'region', 'side', 'n_humans',
               'ants_to_geometric_median_um', 'ants_to_coordinatewise_median_um', 'mean_human_to_geometric_median_um',
               'ants_to_loo_median_um', 'human_to_loo_median_um', 'signflip_null_mean_um', 'excess_over_null_um',
               'signflip_p_exact'])
    write_csv(os.path.join(out, 'consensus_per_landmark.csv'), B_rows,
              ['marmoset', 'gene_folder', 'landmark', 'region', 'side', 'n_humans', 'ants_to_human_mean_um',
               'human_to_loo_mean_um', 'ants_to_loo_mean_um', 'mean_human_pairwise_um', 'mean_ants_to_human_um'])

    G = dict(rec)

    def region_values(key, r):
        """pooled: every (image, side) value; per_image: mean of the sides per image."""
        g = G[key][:, reg_idx[r]]
        with np.errstate(all='ignore'):
            per_image = np.nanmean(g, 1)
        return g.ravel(), per_image

    # ------------------------------------------------------------------ correction-direction diagnostic
    say('\n=== Correction diagnostic per region: offsets (human - ANTs), each side vs its own ANTs point ===')
    say(f'{"region":22s} {"n":>4s} {"SD x":>6s} {"SD y":>6s} {"SD z":>6s} {"|bias|":>7s} {"r between annotators":>21s}')
    diag_rows, rs_all = [], []
    for r in regions:
        # V[h] = (n_images * n_sides, 3); dropped points are NaN
        V = []
        for h in humans:
            rows = []
            for img in images:
                hs = [x for x in P[img] if x != PIPELINE]
                for li in reg_idx[r]:
                    if h not in hs or (args.drop_unmoved and unmoved[img][hs.index(h), li]):
                        rows.append([np.nan] * 3)
                    else:
                        rows.append((P[img][h][li] - P[img][PIPELINE][li]) * UM)
            V.append(rows)
        V = np.array(V, float)
        flat = V.reshape(-1, 3)
        flat = flat[~np.isnan(flat).any(1)]
        sd = flat.std(0, ddof=1)
        bias = np.linalg.norm(flat.mean(0))
        rr = np.nanmean([nan_corr(V[a, :, ax], V[b, :, ax])
                         for a, b in itertools.combinations(range(len(humans)), 2) for ax in range(3)])
        rs_all.append(rr)
        diag_rows.append([r, len(reg_idx[r]), len(flat), *sd, bias, rr])
        say(f'{r:22s} {len(flat):4d} {sd[0]:6.0f} {sd[1]:6.0f} {sd[2]:6.0f} {bias:7.0f} {rr:21.3f}')
    write_csv(os.path.join(out, 'correction_diagnostic_by_region.csv'), diag_rows,
              ['region', 'n_sides', 'n_offsets', 'sd_dx_um', 'sd_dy_um', 'sd_dz_um', 'abs_mean_offset_um',
               'mean_between_annotator_r'])
    ratio_c = np.nanmean(G['C_ah_mean']) / np.nanmean(G['C_hh_mean'])
    no_shared = abs(np.nanmean(rs_all)) < 1 / np.sqrt(len(images))
    say(f'mean between-annotator r = {np.nanmean(rs_all):.3f} (noise level ±{1 / np.sqrt(len(images)):.2f}); '
        f'mean ANTs-human / mean human-human = {ratio_c:.3f}')
    say('NOTE: human points are corrections of the ANTs points, so they are anchored to ANTs. '
        + ('The corrections show no shared direction (r ~ 0), so ANTs-human distances mainly reflect how far '
           'annotators moved points, not a consistent ANTs error that annotators agree on. ' if no_shared else '')
        + 'Consensus-based comparisons (B, C, Williams index) favour ANTs because ANTs is the common starting point.')

    # ------------------------------------------------------------------ overall
    brains = sorted({m for m, _ in images})
    by_brain = [np.array([i for i, img in enumerate(images) if img[0] == b]) for b in brains]

    def img_mean(k):
        """Mean over the landmarks of measure k, one value per image."""
        with np.errstate(all='ignore'):
            return np.nanmean(G[k], 1)

    def boot(k1, k2=None, kind='diff'):
        """95% CI (hierarchical bootstrap) of the mean of measure k1 over the images or, with k2, of the mean difference
        k1 - k2 (kind='diff') or of the ratio of the means (kind='ratio')."""
        cols = [img_mean(k1)] + ([img_mean(k2)] if k2 else [])
        groups = [np.stack([c[idx] for c in cols], 1) for idx in by_brain]
        f = {None: lambda a: np.nanmean(a[:, 0]), 'diff': lambda a: np.nanmean(a[:, 0] - a[:, 1]),
             'ratio': lambda a: np.nanmean(a[:, 0]) / np.nanmean(a[:, 1])}[kind if k2 else None]
        return hier_boot(groups, f, args.n_boot, rng)

    # code, name, measure of ANTs, measure of the annotators, and the labels of the two measures
    comparisons = [
        ('M_loo', 'median consensus, leave-one-out (PRIMARY)', 'M_ants_loo', 'M_human_loo',
         'ANTs -> geometric median of the other n-1 annotators',
         'annotator -> geometric median of the other n-1 annotators'),
        ('N', 'ANTs -> median of all annotators vs sign-flip null', 'M_ants_full', 'N_null_mean',
         'ANTs -> geometric median of all annotators (TRE)', 'expected from annotator scatter alone (H0)'),
        ('A', 'best pair (secondary)', 'A_ants', 'A_hh', 'ANTs -> closer human of best pair', 'best human pair'),
        ('A_mid', 'best pair, midpoint variant', 'A_ants_mid', 'A_hh', 'ANTs -> midpoint of best pair', 'best human pair'),
        ("A_swap", 'rater-swap control', 'Asw_ants', 'Asw_human', 'ANTs, best-pair procedure on n-1 humans',
         'held-out human, same procedure'),
        ('B_loo', 'consensus, leave-one-out', 'B_ants_loo', 'B_human_loo', 'ANTs -> mean of n-1 humans',
         'human -> mean of the other n-1 humans'),
        ('C', 'mean pairwise', 'C_ah_mean', 'C_hh_mean', 'mean ANTs-human distance', 'mean human-human distance'),
    ]
    say('\n=== Overall (µm). Pooled = all image x landmark values; tests on image-level means ===')
    summ = []
    keys = ('median', 'q1', 'q3', 'mean', 'sd', 'p90', 'max')
    for code, name, ka, kh, la, lh in comparisons:
        pa, ph = describe(G[ka].ravel()), describe(G[kh].ravel())
        ia, ih = img_mean(ka), img_mean(kh)
        _, p = wilcoxon(ia, ih)
        lo, hi = boot(ka, kh, 'diff')
        rlo, rhi = boot(ka, kh, 'ratio')
        ratio = np.nanmean(ia) / np.nanmean(ih)
        say(f'\n{code}: {name}\n  ANTs : {la}: median {pa["median"]:.0f} (IQR {pa["q1"]:.0f}-{pa["q3"]:.0f}), '
            f'mean {pa["mean"]:.0f} ± {pa["sd"]:.0f}, p90 {pa["p90"]:.0f}, max {pa["max"]:.0f}'
            f'\n  Human: {lh}: median {ph["median"]:.0f} (IQR {ph["q1"]:.0f}-{ph["q3"]:.0f}), '
            f'mean {ph["mean"]:.0f} ± {ph["sd"]:.0f}, p90 {ph["p90"]:.0f}, max {ph["max"]:.0f}'
            f'\n  ANTs - human (image means): {np.nanmean(ia - ih):+.0f} µm [95% CI {lo:+.0f}, {hi:+.0f}], '
            f'ratio {ratio:.2f} [{rlo:.2f}, {rhi:.2f}], Wilcoxon p = {p:.2g}, n = {len(ia)} images')
        summ.append([code, name, la, lh, len(ia), *[pa[k] for k in keys], *[ph[k] for k in keys],
                     np.nanmean(ia - ih), lo, hi, ratio, rlo, rhi, p])
    write_csv(os.path.join(out, 'summary_overall.csv'), summ,
              ['code', 'analysis', 'ants_measure', 'human_measure', 'n_images',
               *[f'ants_{k}_um' for k in keys], *[f'human_{k}_um' for k in keys],
               'image_mean_diff_um', 'diff_ci_lo_um', 'diff_ci_hi_um', 'ratio', 'ratio_ci_lo', 'ratio_ci_hi', 'wilcoxon_p'])

    t = describe(G['B_ants_full'].ravel())
    lo, hi = boot('B_ants_full')
    say(f'\nANTs TRE vs consensus of all humans: mean {t["mean"]:.0f} ± {t["sd"]:.0f} µm '
        f'[95% CI of mean {lo:.0f}-{hi:.0f}], median {t["median"]:.0f}, p90 {t["p90"]:.0f}, max {t["max"]:.0f}')

    # C: Williams index, from the image-level mean distances D between raters
    num, den = [], []
    for ii, img in enumerate(images):
        R = P[img]
        hs = [r for r in R if r != PIPELINE]
        keep = ~unmoved[img] if args.drop_unmoved else np.ones((len(hs), L), bool)

        def D(a, b):
            """Mean distance (µm) between raters a and b in this image, over the landmarks kept for both."""
            m = np.ones(L, bool)
            for r in (a, b):
                if r != PIPELINE:
                    m &= keep[hs.index(r)]
            return np.linalg.norm(R[a][m] - R[b][m], axis=1).mean() * UM
        num.append(np.mean([1 / D(PIPELINE, h) for h in hs]))
        den.append(np.mean([1 / D(a, b) for a, b in itertools.combinations(hs, 2)]))
    num, den = np.array(num), np.array(den)
    wi = num.mean() / den.mean()
    wlo, whi = hier_boot([np.stack([num[i], den[i]], 1) for i in by_brain],
                         lambda a: a[:, 0].mean() / a[:, 1].mean(), args.n_boot, rng)
    say(f'Williams index: {wi:.3f} [95% CI {wlo:.3f}-{whi:.3f}] (>1: ANTs closer to the annotators than they are '
        f'to each other; expected > 1 when annotators start from ANTs)')

    # sign-flip test aggregated over images: per cell draw one of its 2^n null values
    def mc_signflip(cells, n_mc=args.n_boot):
        """cells: list of (image index, landmark index). Returns the observed mean |ANTs -> median| (µm), the mean of the
        null and the one-sided Monte Carlo p-value."""
        if not cells:
            return np.nan, np.nan, np.nan
        obs = np.mean([G['M_ants_full'][c] for c in cells])
        tables = [NULLS[c] for c in cells]
        null = np.array([np.mean([t[rng.integers(len(t))] for t in tables]) for _ in range(n_mc)])
        return obs, null.mean(), (1 + np.sum(null >= obs)) / (1 + n_mc)

    all_cells = sorted(NULLS)
    obs, exp_, p_mc = mc_signflip(all_cells)
    t = describe(G['M_ants_full'].ravel())
    tc = describe(G['Mc_ants_full'].ravel())
    lo, hi = boot('M_ants_full')
    elo, ehi = boot('N_excess')
    say(f'\n=== ANTs vs median of all annotators (geometric median) ===\n'
        f'  TRE: median {t["median"]:.0f} µm (IQR {t["q1"]:.0f}-{t["q3"]:.0f}), mean {t["mean"]:.0f} ± {t["sd"]:.0f} '
        f'[95% CI of mean {lo:.0f}-{hi:.0f}], p90 {t["p90"]:.0f}, max {t["max"]:.0f}\n'
        f'  coordinate-wise median variant: median {tc["median"]:.0f}, mean {tc["mean"]:.0f} µm\n'
        f'  expected from annotator scatter alone (sign-flip null): mean {exp_:.0f} µm\n'
        f'  excess (estimated systematic ANTs error): {obs - exp_:+.0f} µm [95% CI {elo:+.0f}, {ehi:+.0f}], '
        f'sign-flip p = {p_mc:.3g} (one-sided, H1: ANTs further from the median than scatter explains)')

    say('\n=== Per axis, median |component| (µm); y = through-plane (section) axis ===')
    ax_rows = []
    for label, pref in [('A ANTs -> closer human', 'A_ants'), ('A best human pair', 'A_hh'),
                        ('B ANTs -> LOO mean', 'B_ants_loo'), ('B human -> LOO mean', 'B_human_loo')]:
        meds = [np.nanmedian(G[f'{pref}_{a}']) for a in AXES]
        means = [np.nanmean(G[f'{pref}_{a}']) for a in AXES]
        say(f'  {label:26s} x {meds[0]:5.0f}   y {meds[1]:5.0f}   z {meds[2]:5.0f}')
        ax_rows.append([label, *meds, *means])
    write_csv(os.path.join(out, 'summary_per_axis.csv'), ax_rows,
              ['measure', *[f'median_abs_d{a}_um' for a in AXES], *[f'mean_abs_d{a}_um' for a in AXES]])

    # ------------------------------------------------------------------ per region (left + right combined)
    say('\n=== Per region (left + right combined), median consensus, µm (medians over images x sides) ===')
    say(f'{"region":22s} {"n":>4s} {"ANTs->median":>12s} {"null":>6s} {"excess":>7s} {"p":>7s}   '
        f'{"LOO: ANTs":>9s} {"annotator":>9s}')
    rg_rows, praw = [], defaultdict(list)
    for r in regions:
        row = [r, ' + '.join(landmarks[i] for i in reg_idx[r]), len(reg_idx[r])]
        for code, _, ka, kh, _, _ in comparisons:
            pa, ia = region_values(ka, r)
            ph, ih = region_values(kh, r)
            _, p = wilcoxon(ia, ih)
            praw[code].append(p)
            row += [int(np.sum(~np.isnan(pa))), np.nanmedian(pa), np.nanmedian(ph), np.nanmean(pa), np.nanmean(ph),
                    np.nanmedian(ia - ih), p]
        cells = [c for c in all_cells if c[1] in reg_idx[r]]
        o, e, pmc = mc_signflip(cells)
        mf, _ = region_values('M_ants_full', r)
        mc_, _ = region_values('Mc_ants_full', r)
        row += [np.nanmedian(mf), np.nanmean(mf), np.nanmedian(mc_), e, o - e, pmc]
        rg_rows.append(row)
        nm, _ = region_values('N_null_mean', r)
        sa, _ = region_values('M_ants_loo', r)
        sh, _ = region_values('M_human_loo', r)
        say(f'{r:22s} {int(np.sum(~np.isnan(mf))):4d} {np.nanmedian(mf):12.0f} {np.nanmedian(nm):6.0f} '
            f'{o - e:+7.0f} {pmc:7.3f}   {np.nanmedian(sa):9.0f} {np.nanmedian(sh):9.0f}')
    adj = {c: holm(v) for c, v in praw.items()}
    sf_holm = holm([row[-1] for row in rg_rows])
    for ri, row in enumerate(rg_rows):
        row += [sf_holm[ri]] + [adj[c][ri] for c, *_ in comparisons]
    say('sign-flip p < 0.05 after Holm correction over regions: '
        + (', '.join(f'{r} {q:.3g}' for r, q in zip(regions, sf_holm) if q < 0.05) or 'none'))
    hdr = ['region', 'landmarks_combined', 'n_sides']
    for code, *_ in comparisons:
        hdr += [f'{code}_n_values', f'{code}_ants_median_um', f'{code}_human_median_um', f'{code}_ants_mean_um',
                f'{code}_human_mean_um', f'{code}_median_paired_diff_per_image_um', f'{code}_wilcoxon_p']
    hdr += ['ants_to_geomedian_median_um', 'ants_to_geomedian_mean_um', 'ants_to_coordwise_median_median_um',
            'signflip_null_mean_um', 'excess_mean_um', 'signflip_p_mc', 'signflip_holm_p'] + [f'{c}_holm_p' for c, *_ in comparisons]
    write_csv(os.path.join(out, 'summary_by_region.csv'), rg_rows, hdr)

    with open(os.path.join(out, 'run_log.txt'), 'w') as fh:
        fh.write(f'# {" ".join(sys.argv)}\n# data: {args.data_root} [{args.set}/]\n'
                 f'# seed {args.seed}, n_boot {args.n_boot}, unmoved tol {args.unmoved_tol} µm, '
                 f'drop unmoved {args.drop_unmoved}\n\n' + '\n'.join(log) + '\n')
    if not args.no_figures:
        figures(out, G, regions, region_values, NULLS)
    print(f'\nwrote results to {out}')


# ----------------------------------------------------------------------------- figures
INK, INK2, MUTED, GRID, SURF = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#fcfcfb'
C_ANTS, C_HUM = '#2a78d6', '#eb6834'


def figures(out, G, regions, region_values, NULLS):
    """Write fig1 to fig4 (png and svg) to out. G: {measure: (images x landmarks) array in µm}; region_values: function
    of main(); NULLS: {(image index, landmark index): sign-flip null distances in µm}."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK2,
                         'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False,
                         'axes.spines.right': False, 'figure.facecolor': SURF, 'axes.facecolor': SURF,
                         'text.color': INK, 'savefig.facecolor': SURF})

    def style(ax):
        """Grid behind the data."""
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)

    def save(fig, name):
        """Save the figure as <name>.png and <name>.svg in out and close it."""
        for ext in ('png', 'svg'):
            fig.savefig(os.path.join(out, f'{name}.{ext}'), dpi=200, bbox_inches='tight')
        plt.close(fig)

    def ecdf(ax, v, c, lab):
        """Empirical cumulative distribution of v (NaN left out) with a dot at the median; the label gives the median."""
        v = np.sort(np.asarray(v, float)[~np.isnan(v)])
        ax.step(v, np.arange(1, len(v) + 1) / len(v), where='post', color=c, lw=2,
                label=f'{lab} (median {np.median(v):.0f} µm)')
        ax.plot([np.median(v)], [0.5], 'o', ms=6, color=c, mec=SURF, mew=2)

    # 1 primary: median consensus
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    ecdf(axs[0], G['M_ants_loo'].ravel(), C_ANTS, 'ANTs')
    ecdf(axs[0], G['M_human_loo'].ravel(), C_HUM, 'Annotator')
    axs[0].set_title('Distance to median of the other annotators', loc='left', color=INK, fontsize=11)
    ecdf(axs[1], G['M_ants_full'].ravel(), C_ANTS, 'ANTs → median, observed')
    ecdf(axs[1], np.concatenate(list(NULLS.values())), MUTED, 'Annotator scatter alone (null)')
    axs[1].set_title('ANTs to median of all annotators vs null', loc='left', color=INK, fontsize=11)
    for ax, loc in zip(axs, ('lower right', 'upper left')):
        ax.set_xlabel('landmark displacement (µm)')
        ax.legend(frameon=False, loc=loc, fontsize=9)
        style(ax)
    axs[0].set_ylabel('cumulative fraction (image × landmark)')
    save(fig, 'fig1_median_consensus')

    # 2 per region, median consensus (leave-one-out, same reference for ANTs and annotator)
    med = [np.nanmedian(region_values('M_ants_loo', r)[0]) for r in regions]
    order = list(np.argsort(med))
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(regions) + 1.6))
    y = np.arange(len(regions))
    for k, c, off, lab in [('M_ants_loo', C_ANTS, -0.17, 'ANTs → median of other annotators'),
                           ('M_human_loo', C_HUM, 0.17, 'Annotator → median of other annotators')]:
        vals = [region_values(k, regions[i])[0] for i in order]
        ax.hlines(y + off, [np.nanpercentile(v, 25) for v in vals], [np.nanpercentile(v, 75) for v in vals],
                  color=c, lw=2)
        ax.plot([np.nanmedian(v) for v in vals], y + off, 'o', ms=7, color=c, mec=SURF, mew=2, label=lab)
    ax.set_yticks(y, [regions[i] for i in order])
    ax.set_xlabel('Distance to annotator reference (µm)')
    ax.set_title('Per region (left + right combined)', loc='left', color=INK, fontsize=11, pad=28)
    ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2, fontsize=9)
    style(ax)
    save(fig, 'fig2_per_region')

    # 3 per image, median consensus
    fig, ax = plt.subplots(figsize=(5, 5))
    with np.errstate(all='ignore'):
        a, h = np.nanmean(G['M_ants_loo'], 1), np.nanmean(G['M_human_loo'], 1)
    lim = [0, np.nanmax([a.max(), h.max()]) * 1.08]
    ax.plot(lim, lim, color=MUTED, lw=1, ls='--')
    ax.text(lim[1] * 0.97, lim[1] * 0.99, 'equal', color=MUTED, ha='right', va='top', fontsize=8)
    ax.plot(h, a, 'o', ms=7, color=C_ANTS, mec=SURF, mew=1.5)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel('annotator → median of others, image mean (µm)')
    ax.set_ylabel('ANTs → same median, image mean (µm)')
    ax.set_title(f'Per image (n = {len(a)}): below the line = ANTs closer', loc='left', color=INK, fontsize=10)
    style(ax)
    save(fig, 'fig3_per_image_paired')

    # 4 secondary: best-pair metric and its rater-swap control
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    ecdf(axs[0], G['A_ants'].ravel(), C_ANTS, 'ANTs → closer human')
    ecdf(axs[0], G['A_hh'].ravel(), C_HUM, 'Best human pair')
    axs[0].set_title('Best-pair metric (secondary)', loc='left', color=INK, fontsize=11)
    ecdf(axs[1], G['Asw_ants'].ravel(), C_ANTS, 'ANTs')
    ecdf(axs[1], G['Asw_human'].ravel(), C_HUM, 'Held-out human')
    axs[1].set_title('Rater-swap control (same procedure)', loc='left', color=INK, fontsize=11)
    for ax in axs:
        ax.set_xlabel('landmark displacement (µm)')
        ax.legend(frameon=False, loc='lower right', fontsize=9)
        style(ax)
    axs[0].set_ylabel('cumulative fraction (image × landmark)')
    save(fig, 'fig4_best_pair_secondary')


if __name__ == '__main__':
    main()
