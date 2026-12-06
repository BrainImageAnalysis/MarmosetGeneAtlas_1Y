#!/usr/bin/env python
"""Count slices that were 'rotated, mirrored' and slices that were 'replaced' in slice_changes_forsubmission.csv.

  python count_slice_changes.py                       # default: ../slice_changes_forsubmission.csv next to this folder
  python count_slice_changes.py path/to/sheet.csv --by-gene

Each row of the sheet is one slice. Labels are not uniform, so two kinds of count are printed:
  exact      the change column is exactly 'rotated, mirrored' / exactly 'replaced'
  inclusive  the change column mentions it anywhere, also in combined labels:
               rotated, mirrored : 'rotated, mirrored' or 'mirrored, rotated' (e.g. 'replaced, rotated, mirrored')
               replaced          : any 'replaced', split into
                                   - 'replaced' itself (the slice's own section was swapped out; 'replaced', 'replaced, flipped', ...)
                                   - 'replaced by slice N' (the slice is a copy of neighbour N)
                                   - other ('replaced by a different image')
A slice with a combined label (e.g. 'replaced, rotated, mirrored') is counted in both inclusive groups.

Input:  the sheet as CSV with the columns 'marmoset id', 'gene folder', 'slice', 'change' (and 'gene name' for --by-gene).
Output: the counts, printed to the terminal.
"""
import argparse, os, re
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(HERE, "..", "slice_changes_forsubmission.csv")

# patterns searched in the change column
ROT_MIR = re.compile(r"rotated, mirrored|mirrored, rotated")
REPL_ANY = re.compile(r"\breplaced\b")
REPL_BY_SLICE = re.compile(r"\breplaced by slice \d+")
REPL_SELF = re.compile(r"\breplaced\b(?! by)")


def counts(ch):
    """Counts of the labels in the change column ch (pandas Series of strings) -> {name of the count: number of
    slices}."""
    ch = ch.fillna("").str.strip()
    by_slice, self_ = ch.str.contains(REPL_BY_SLICE), ch.str.contains(REPL_SELF)
    any_ = ch.str.contains(REPL_ANY)
    return {
        "rotated, mirrored (exact)": int((ch == "rotated, mirrored").sum()),
        "rotated, mirrored (inclusive)": int(ch.str.contains(ROT_MIR).sum()),
        "replaced (exact)": int((ch == "replaced").sum()),
        "replaced (inclusive, all)": int(any_.sum()),
        "  of which 'replaced' itself": int(self_.sum()),
        "  of which 'replaced by slice N'": int(by_slice.sum()),
        "  of which other": int((any_ & ~self_ & ~by_slice).sum()),
    }


def main():
    """Read the sheet and print the counts (and, with --by-gene, the counts per marmoset and gene folder)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="?", default=DEFAULT)
    ap.add_argument("--by-gene", action="store_true", help="also print the counts per marmoset and gene folder")
    a = ap.parse_args()
    d = pd.read_csv(a.csv)
    dup = d.duplicated(["marmoset id", "gene folder", "slice"]).sum()
    print(f"{os.path.abspath(a.csv)}: {len(d)} rows (slices), {dup} duplicate slice rows")
    for k, v in counts(d["change"]).items():
        print(f"  {k:34s} {v:5d}")
    if a.by_gene:
        g = d.groupby(["marmoset id", "gene folder", "gene name"], dropna=False)["change"].apply(lambda s: pd.Series(counts(s)))
        print(g.unstack().to_string())


if __name__ == "__main__":
    main()
