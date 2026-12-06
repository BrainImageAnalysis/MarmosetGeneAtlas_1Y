"""Undo Excel's date conversion of gene symbols in the P0 and 1Y RNA-seq tables, then re-check duplicate names.

Excel stored MARCH*/SEPT*/MARC*/DEC1 symbols as dates: P0 keeps the serial number (42795 = 2017-03-01),
the 1Y CSV keeps the text form ('1-Mar'). Both files list the same loci on the same rows, so the 1Y
'locus' column is used for both.
  Sep d -> SEPTd   (current HGNC: SEPTINd), except Sep 15 -> SEP15 (selenoprotein; current SELENOF; no SEPTIN15 exists)
  Dec 1 -> DEC1    (current HGNC: DELEC1)
  Mar d -> MARCHd  (current HGNC: MARCHFd), except the two adjacent tandem loci on chr19
           (19:3823704-3855479, 19:3855577-3886942), which are MARC1/MARC2 (current: MTARC1/MTARC2).
           MARC1/MARC2 are a tandem pair in other primates, and MARCH1 and MARCH2 are present elsewhere
           (3:27.86 Mb, 22:8.09 Mb), so the assignment rests on locus and gene arrangement.
Writes new files; refuses to overwrite:
  DATA/170407_CM_P0_samples_genefix.csv, DATA/170407_CM_1Y_2026_genefix.csv,
  DATA/excel_date_gene_name_fix.csv (mapping), DATA/duplicate_gene_names_after_genefix.csv
Inputs: DATA/170407_CM_P0_samples.csv (written by convert_P0_workbook.py) and DATA/170407_CM_1Y_2026.csv.
Run: python fix_excel_gene_names.py (no arguments).
"""
from pathlib import Path
import datetime as dt
import sys

import pandas as pd

DATA = Path(__file__).resolve().parents[2] / 'DATA'
P0, Y1 = DATA / '170407_CM_P0_samples.csv', DATA / '170407_CM_1Y_2026.csv'
OUT = {k: DATA / v for k, v in dict(P0='170407_CM_P0_samples_genefix.csv', Y1='170407_CM_1Y_2026_genefix.csv',
                                     map='excel_date_gene_name_fix.csv', dup='duplicate_gene_names_after_genefix.csv').items()}
# the two loci named MARC, and the current HGNC prefix of each symbol family
MARC_LOCI = {'19:3823704-3855479': 'MARC1', '19:3855577-3886942': 'MARC2'}
CURRENT = {'SEPT': 'SEPTIN', 'MARCH': 'MARCHF', 'MARC': 'MTARC'}


def main():
    """Rename the date-converted symbols in both tables, write the tables and the mapping, and list the repeated names."""
    if any(p.exists() for p in OUT.values()):
        sys.exit('An output exists; refusing to overwrite.')
    p0 = pd.read_csv(P0, low_memory=False, dtype={'gene_short_name': str})
    y1 = pd.read_csv(Y1, low_memory=False, dtype={'gene_short_name': str})
    assert len(p0) == len(y1)
    rows = []
    # Rows whose P0 gene name is a five-digit Excel serial number (days after 1899-12-30).
    for i in p0.index[p0.gene_short_name.str.fullmatch(r'\d{5}')]:
        date = dt.date(1899, 12, 30) + dt.timedelta(int(p0.gene_short_name[i]))
        text, locus = y1.gene_short_name[i], y1.locus[i]
        assert text == f'{date.day}-{date:%b}', (i, text, date)   # same locus on the same row in both files
        month = date.strftime('%b')
        if month == 'Sep' and date.day == 15:
            fam = 'SEP'
        elif month == 'Sep':
            fam = 'SEPT'
        elif month == 'Dec':
            fam = 'DEC'
        elif locus in MARC_LOCI:
            fam = 'MARC'
        else:
            fam = 'MARCH'
        symbol = f'{fam}{date.day}'
        current = {'DEC1': 'DELEC1', 'SEP15': 'SELENOF'}.get(symbol) or CURRENT[fam] + str(date.day)
        # row_excel: row number in the spreadsheet (row 1 is the header)
        rows.append(dict(row_excel=i + 2, P0_value=p0.gene_short_name[i], Y1_value=text, locus=locus,
                         symbol=symbol, current_HGNC_symbol=current))
    fix = pd.DataFrame(rows)
    # 27 symbols are expected, and no other date-like name is left in the 1Y table.
    assert len(fix) == 27 and not y1.gene_short_name.str.fullmatch(r'\d{1,2}-[A-Z][a-z]{2}').drop(fix.row_excel - 2).any()
    for df in (p0, y1):
        df.loc[fix.row_excel - 2, 'gene_short_name'] = fix.symbol.to_numpy()
    assert (p0.gene_short_name == y1.gene_short_name).all(), 'gene order differs between P0 and 1Y'
    p0.to_csv(OUT['P0'], index=False, float_format='%.10g')
    y1.to_csv(OUT['Y1'], index=False)
    fix.to_csv(OUT['map'], index=False)

    # Gene names that occur on more than one row after the renaming.
    samples = [c for c in p0.columns if '-s' in c]
    d = p0[p0.gene_short_name.duplicated(keep=False)].copy()
    d['row_excel'] = d.index + 2
    d['locus_1Y'] = y1.locus[d.index]
    d['all_samples_zero_P0'] = (d[samples] == 0).all(axis=1)
    d['sum_samples_P0'] = d[samples].sum(axis=1).round(3)
    d.sort_values(['gene_short_name', 'row_excel'])[['gene_short_name', 'row_excel', 'locus_1Y', 'all_samples_zero_P0', 'sum_samples_P0']].to_csv(OUT['dup'], index=False)
    print(fix.to_string(index=False))
    names = d.groupby('gene_short_name')
    loci_distinct = names.locus_1Y.nunique().eq(names.size()).all()
    allzero = names.all_samples_zero_P0.all()
    print(f'\nAfter the fix: {d.gene_short_name.nunique()} repeated names on {len(d)} rows '
          f'({allzero.sum()} all-zero in P0, {(~allzero).sum()} with signal). Every repeat has its own locus: {loci_distinct}.')
    print('Repeated names that are date symbols:', sorted(set(d.gene_short_name) & set(fix.symbol)))


if __name__ == '__main__':
    main()
