"""Convert the neonatal (P0) RNA-seq workbook into the sample-level CSV the NGS notebook reads.

Input : DATA/170407_CM_P0.xlsx, worksheet 'Sheet5' (gene + 4 unlabelled samples per region + averages)
Output: DATA/170407_CM_P0_samples.csv (new file; refuses to overwrite)

The workbook headers repeat the region name for each of its four samples (L1, L1, L1, L1, ...).
Here they are labelled by position, e.g. L1-s1 ... L1-s4. The workbook's own *_average columns are
kept for checking only: the script asserts each equals the mean of its four samples.
Uses only the standard library + numpy/pandas (no openpyxl needed). Cached cell values are read.
Run: python convert_P0_workbook.py (no arguments). The output is read by NGS_vs_ISH_neonate_P0.ipynb,
compare_P0_vs_1Y_RNAseq.py and fix_excel_gene_names.py.
"""
from pathlib import Path
import re
import sys
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / 'DATA'
SRC = DATA / '170407_CM_P0.xlsx'
DST = DATA / '170407_CM_P0_samples.csv'
SHEET = 'Sheet5'
REGIONS = [f'{s}{i}' for s in ('L', 'R') for i in range(1, 8)] + ['MB', 'TH', 'CEC']
N_SAMPLES = 4
# XML namespaces of the workbook files
M = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
REL = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id'


def col_index(ref):
    """Zero-based column index of a cell reference such as 'AB12'."""
    n = 0
    for ch in re.match('[A-Z]+', ref).group():
        n = n * 26 + ord(ch) - 64
    return n - 1


def read_sheet(path, name):
    """Read the cached cell values of the worksheet `name`.

    Returns (header row, data rows). Each row is a list over all columns; empty cells are None and
    numbers are kept as text.
    """
    with zipfile.ZipFile(path) as z:
        strings = [''.join(e.itertext()) for e in ET.fromstring(z.read('xl/sharedStrings.xml')).findall(M + 'si')]
        wb = ET.fromstring(z.read('xl/workbook.xml'))
        rid = next(s.get(REL) for s in wb.iter(M + 'sheet') if s.get('name') == name)
        rels = ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))
        target = next(r.get('Target') for r in rels if r.get('Id') == rid).lstrip('/')
        target = target if target.startswith('xl/') else 'xl/' + target
        rows = []
        with z.open(target) as x:
            for _, r in ET.iterparse(x):
                if r.tag != M + 'row':
                    continue
                d = {}
                for c in r.iter(M + 'c'):
                    v = c.findtext(M + 'v')
                    if v is not None:
                        d[col_index(c.attrib['r'])] = strings[int(v)] if c.get('t') == 's' else v
                rows.append(d)
                r.clear()
    width = max(max(r) for r in rows if r) + 1
    grid = [[r.get(i) for i in range(width)] for r in rows]
    return grid[0], grid[1:]


def main():
    """Check the layout of the worksheet, label the sample columns by position and write the CSV."""
    if DST.exists():
        sys.exit(f'{DST} exists; refusing to overwrite.')
    header, body = read_sheet(SRC, SHEET)
    assert header[0] == 'gene_short_name'
    # Sample columns: each region name repeated four times, in REGIONS order.
    expected = [r for r in REGIONS for _ in range(N_SAMPLES)]
    assert header[1:1 + len(expected)] == expected, header[:1 + len(expected)]
    avg_cols = header[1 + len(expected):]
    assert avg_cols == [r + '_average' for r in REGIONS], avg_cols
    names = ['gene_short_name'] + [f'{r}-s{k}' for r in REGIONS for k in range(1, N_SAMPLES + 1)] + [r + '_Average_workbook' for r in REGIONS]
    df = pd.DataFrame(body, columns=names)
    num = names[1:]
    df[num] = df[num].astype(float)  # a blank cell would become NaN and fail the checks below
    assert df.gene_short_name.notna().all()
    # Checks: every sample value is present and not negative; every workbook average is the mean of its samples.
    samples = df[names[1:1 + len(expected)]].to_numpy()
    assert np.isfinite(samples).all() and (samples >= 0).all(), 'missing or negative sample value'
    for r in REGIONS:
        mean4 = df[[f'{r}-s{k}' for k in range(1, N_SAMPLES + 1)]].mean(axis=1)
        np.testing.assert_allclose(df[r + '_Average_workbook'], mean4, rtol=1e-9, atol=1e-12, err_msg=r)
    df.to_csv(DST, index=False, float_format='%.10g')
    dup = df.gene_short_name[df.gene_short_name.duplicated()].unique()
    print(f'Wrote {DST}: {len(df)} genes, {len(REGIONS)} regions x {N_SAMPLES} samples; '
          f'all workbook averages = 4-sample means; duplicated gene names: {len(dup)}')


if __name__ == '__main__':
    main()
