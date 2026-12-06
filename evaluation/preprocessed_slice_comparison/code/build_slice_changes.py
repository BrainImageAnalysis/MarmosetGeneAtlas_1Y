"""Build slice_changes.{csv,xlsx}: ONE sheet, one row per slice that was changed by hand.

What counts as a change: replaced, mirrored, rotated/flipped, re-exported/fixed, erased or painted ON THE TISSUE
SECTION. Background clean-up (debris, letters, crosses, edge lines, loose fragments, crop/pad), whether done by the
preprocessing code or by hand, is not a change and is never flagged.

Precedence for each slice
  1. manual entries   slice_changes_manual_entries.csv (confirmed rows; also picked up automatically from
                      slice_changes.csv rows where confirmed = yes)
  2. sheets           the manual screening sheet (manual_screen_changes_202304.csv) and the annotator notes
                      (source_check_zbroken_matches.csv)
  3. detected         content checks: source_check_sheet.csv (which PNG each NIfTI came from) and tissue_check/*.csv
                      (tissue vs background). The edited-slice detector (edited_slices_*) is used only where
                      tissue_check has no result.
Level = where the change was made: PNG (compartment PNG) and/or NIfTI (pipeline NIfTI, before registration).
Taken from the files when they prove it (e.g. the two PNGs are identical -> PNG), otherwise from the manual screening
sheet.
check = only for real conflicts: the manual screening sheet says something the data does not show, or a tissue change
that no sheet explains and that could not be classified.

Inputs (CSV files in the folder above code/)
  source_check_sheet.csv                       one row per slice NIfTI (rows with sc_category A to F are used)
  manual_screen_changes_202304.csv             the manual screening sheet
  source_check_zbroken_matches.csv             annotator notes
  tissue_check/*.csv, tissue_check_png/*.csv, tissue_check_nifti_redo/*.csv   tissue checks at PNG and NIfTI level
  edited_slices_all_marmosets_img_recheck.csv  edited-slice detector
  slice_changes_manual_entries.csv             manual entries (if the file exists)
  slice_changes.csv                            if it exists, its rows with confirmed = yes are kept as manual entries
Outputs (same folder)
  slice_changes.csv, slice_changes.xlsx (sheets: changes, summary, how to read)
  slice_changes_manual_entries.csv (rewritten with the confirmed rows added)
  and a summary table printed to the terminal
usage: python code/build_slice_changes.py     (no arguments; needs openpyxl)
"""
import csv, glob, os, re
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
C = os.path.dirname(HERE)
OUT = f"{C}/slice_changes"                              # output name without extension
ENTRIES = f"{C}/slice_changes_manual_entries.csv"
# columns of slice_changes.csv / .xlsx
COLS = ["marmoset", "compartment", "gene", "slice", "file", "change", "level", "source", "details", "check", "notes",
        "confirmed"]

# --- thresholds (25 um pixels; 1000 px = 0.63 mm2) -------------------------------------------------------------------
ERASE_BLOB = 400      # erased (made lighter) patch on the section, not around a very dark mark
PAINT_BLOB = 1500     # darkened patch on the section, not a very dark mark
ADDED = 1500          # section area present only in the edited image (pasted content)
REMOVED = 1500        # section area gone in the edited image
MIRROR = 0.85         # share of the added area that equals the section's own mirror image
PNG_DIFFERENT = 0.30  # PNG vs zbroken: residual tissue change > 30% of the section -> a different image
PNG_RESIDUAL = 0.12   # ... > 12% -> edited, kind not determined

# rd: rows of a CSV file as dicts; K: key of a slice = (marmoset, compartment folder, NIfTI file name)
rd = lambda f: list(csv.DictReader(open(f, newline="", encoding="utf-8-sig")))
K = lambda m, c, f: (m, c, f)

# --- read the inputs -------------------------------------------------------------------------------------------------
# sc: one row per slice NIfTI; sheet: rows of the manual screening sheet per slice; annot_notes: annotator notes;
# tc[slice][level]: tissue-check rows at level "PNG" or "NIfTI"; det: edited-slice detector rows
sc = {K(r["marmoset"], r["gene"], r["file"]): r for r in rd(f"{C}/source_check_sheet.csv") if r["sc_category"][:1] in "ABCDEF"}
sheet = defaultdict(list)
for r in rd(f"{C}/manual_screen_changes_202304.csv"):
    sheet[K(r["marmoset"], r["gene"], r["expected_file"])].append(r)
annot_notes = {K(r["marmoset"], r["gene"], r["file"]): r for r in rd(f"{C}/source_check_zbroken_matches.csv")}
tc = defaultdict(dict)
for f in glob.glob(f"{C}/tissue_check/*.csv"):
    for r in rd(f):
        tc[K(r["marmoset"], r["gene"], r["file"])].setdefault(r["level"], []).append(r)
# PNG-level rows of tissue_check_png/ (with the unrotated/unflipped scores) replace the PNG rows of tissue_check/
for f in glob.glob(f"{C}/tissue_check_png/*.csv"):
    png_rows = defaultdict(list)
    for r in rd(f):
        png_rows[K(r["marmoset"], r["gene"], r["file"])].append(r)
    for k, v in png_rows.items():
        tc[k]["PNG"] = v
# NIfTI-level rows of tissue_check_nifti_redo/ (stricter test: opening, real intensity change) replace those of
# tissue_check/
for f in glob.glob(f"{C}/tissue_check_nifti_redo/*.csv"):
    for r in rd(f):
        tc[K(r["marmoset"], r["gene"], r["file"])]["NIfTI"] = [r]
det = {K(r["marmoset"], r["gene"], r["file"]): r for r in rd(f"{C}/edited_slices_all_marmosets_img_recheck.csv")}
by_slice = {(k[0], k[1], int(v["slice"])): k for k, v in sc.items()}

# manual entries: the entries file + the confirmed rows of the existing sheet
entries = {}
if os.path.exists(ENTRIES):
    entries = {K(r["marmoset"], r["compartment"], r["file"]): r for r in rd(ENTRIES)}
if os.path.exists(OUT + ".csv"):
    for r in rd(OUT + ".csv"):
        if r.get("confirmed", "").strip().lower() in ("yes", "y", "1", "x"):
            entries[K(r["marmoset"], r["compartment"], r["file"])] = {c: r.get(c, "") for c in COLS}


def n(x):
    """x as a float; 0.0 if x is empty or not a number."""
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


# flag column of the manual screening sheet -> wording in the change column
FLAGWORD = {"replace": "replaced", "mirrored": "mirrored", "rotflip": "rotated+flipped", "flip": "flipped",
            "fixed_cropped": "fixed (cropped)", "reexport": "re-exported", "uncertain": "uncertain"}


def nifti_detected(key, s):
    """Changes found at NIfTI level: list of (change, details), plus a check note."""
    out, chk = [], ""
    off = s["sc_offset"]
    if off not in ("", "0"):
        out.append((f"replaced by slice {int(s['slice']) + int(off)}", f"NIfTI = PNG of slice {int(s['slice']) + int(off)}"))
    if s["sc_orientation"] not in ("", "as is"):
        out.append(("rotated/flipped", f"NIfTI = PNG {s['sc_orientation']}"))
    if s["sc_category"][:1] in "BD":
        rows = tc.get(key, {}).get("NIfTI", [])
        t = rows[0] if rows else None
        if t and not t.get("note"):
            mir = n(t["mirror_score"]) >= MIRROR
            if n(t["added_px"]) >= ADDED:
                out.append(("mirrored" if mir else "part of section pasted in", f"{int(n(t['added_px']))} px of section added"
                            + (f" (mirror image of the other side, {t['mirror_score']})" if mir else "")))
            if n(t["removed_px"]) >= REMOVED:
                out.append(("part of section removed", f"{int(n(t['removed_px']))} px of section removed"))
            if n(t["erased_blob"]) >= ERASE_BLOB:
                out.append(("erased on tissue", f"{int(n(t['erased_blob']))} px patch erased on the section"))
            if n(t["darkened_blob"]) >= PAINT_BLOB:
                out.append(("painted on tissue", f"{int(n(t['darkened_blob']))} px patch darkened on the section"))
        elif key in det:      # fallback: edited-slice detector, tissue edits only
            d = det[key]
            try:
                tpx = int(float(d.get("tissue_px_changed") or 0))
            except ValueError:
                tpx = 0
            if d.get("background_only_change") != "yes" and tpx >= ERASE_BLOB:
                out.append(("edited on tissue", f"detector: {tpx} tissue px changed (tissue check unavailable"
                            + (f": {t['note']}" if t else "") + ")"))
                chk = "tissue check could not run; detector reports a tissue edit: look at it"
    return out, chk


def png_detected(key, s):
    """Changes found at PNG level (current PNG vs zbroken/zextra/zold original, or identical to a neighbour)."""
    out, chk = [], ""
    dup = s["png_level_duplicate_of"]
    if dup:
        dk = (key[0], key[1], dup + ".nii.gz")
        ds = sc.get(dk, {}).get("slice", "?")
        if s["zbroken_pngs"]:
            out.append((f"replaced by slice {ds}", f"PNG identical to slice {ds}'s PNG; original kept in zbroken"))
        elif not sc.get(dk, {}).get("zbroken_pngs"):
            out.append((f"replaced by slice {ds} (or slice {ds} by this one)",
                        f"PNG identical to slice {ds}'s PNG; no original kept, direction not recorded"))
    for t in tc.get(key, {}).get("PNG", []):
        if dup:
            break        # the PNG is a copy of a neighbour: the replacement explains the difference from the original
        if "zextra/" in t["compared"]:
            continue     # zextra = extra exports, not replaced originals
        if t.get("note"):
            out.append(("PNG changed", f"{t['compared']}: {t['note']}"))
            continue
        sec = max(n(t["section_px"]), 1)
        ori = t["orientation"]
        orig_sec_small = "could not" not in t.get("note", "") and n(t["removed_px"]) < 0.05 * sec and n(t["added_px"]) > 0.6 * sec
        d = t["compared"]
        if orig_sec_small:
            out.append(("re-exported (original was blank/broken)", d))
        elif n(t["tissue_blob"]) > PNG_DIFFERENT * sec or n(t["removed_px"]) > PNG_DIFFERENT * sec:
            if not dup:
                out.append(("replaced by a different image", f"{d}: different section/image"))
        else:
            if n(t["mirror_score"]) >= 0.9 and n(t["added_px"]) >= ADDED:
                out.append(("mirrored", f"{d}: {int(n(t['added_px']))} px added = mirror image of the other side"))
            # accept a rotation/flip only if it clearly beats the unrotated, unflipped comparison
            sb, sa, sn = n(t.get("score_best")), n(t.get("score_asis")), n(t.get("score_noflip"))
            if ori and ori != "as is" and t.get("score_asis", "") != "":
                rot_ok = sb < 0.6 * sa and sa - sb > 0.03 * sec
                flip_ok = not ori.startswith("as is") and sb < 0.6 * sn and sn - sb > 0.03 * sec
                if rot_ok and flip_ok:
                    out.append(("rotated/flipped", f"{d}: {ori}"))
                elif rot_ok:
                    m_ = re.search(r"rotated (-?\d+) deg", ori)
                    small = m_ is not None and abs(int(m_.group(1))) <= 6
                    out.append(("re-exported (slightly rotated)" if small else "rotated", f"{d}: rotated (best fit {ori})"))
                ori = ori if rot_ok else "as is"
            if n(t["tissue_blob"]) > PNG_RESIDUAL * sec and not any(c in ("mirrored", "rotated/flipped", "rotated", "re-exported (slightly rotated)") for c, _ in out):
                out.append(("edited (kind not determined)", f"{d}: {int(n(t['tissue_blob']))} px of the section differ"))
                chk = "PNG changed on the tissue, kind not determined: compare the current PNG with its original"
    return out, chk


def level_of(png, nii):
    """Levels with a detected change, as text: "PNG", "NIfTI" or "PNG + NIfTI" (png, nii: lists of detected changes)."""
    return " + ".join(x for x, y in (("PNG", png), ("NIfTI", nii)) if y)


# --- one row per slice with a change: from the manual screening sheet, else from the detected changes, else from an
# annotator note
rows = []
for key, s in sc.items():
    mid, cmp, f = key
    sh, an = sheet.get(key, []), annot_notes.get(key, {})
    png_d, chk_p = png_detected(key, s)
    nii_d, chk_n = nifti_detected(key, s)
    notes = []
    if an:
        notes += [v for v in (an.get("To-do", ""), an.get("slice_source_note", ""), an.get("review_after_registration", "")) if v]
    rr = s.get("review_after_registration", "")
    if "re-registered 2026-11-19" in rr:
        notes.append("re-registered with the corrected slice")
    elif s["sc_category"][:1] in "EF":
        notes.append(f"registered data uses a PNG that is not the current one: {s['sc_source_png']}")
    check = []
    if sh:
        # the manual screening sheet decides WHAT was done
        words = []
        for x in sh:
            words += [w for fl, w in FLAGWORD.items() if x.get(fl) == "1"]
        change = ", ".join(dict.fromkeys(words)) or "changed"
        txt = "; ".join(dict.fromkeys(x["notes"] for x in sh if x["notes"]))
        sheet_lvl = {"PNG" if x["edited_in"].startswith("compartments") else "NIfTI" for x in sh}
        # level: from the files when they show it, else from the sheet
        lvl = level_of(png_d, nii_d) or " + ".join(l for l in ("PNG", "NIfTI") if l in sheet_lvl)
        det_txt = "; ".join(f"{lv}: {d}" for lv, lst in (("PNG", png_d), ("NIfTI", nii_d)) for _, d in lst)
        details = txt + (f" | data: {det_txt}" if det_txt else "")
        source = "manual screening sheet"
        if s.get("user_sheet_vs_source_check") == "CONTRADICTED":
            check.append(f"the manual screening sheet says '{txt}', but the data does not show it")
    elif png_d or nii_d:
        change = ", ".join(dict.fromkeys(c for c, _ in png_d + nii_d))
        lvl = level_of(png_d, nii_d)
        details = "; ".join(f"{lv}: {d}" for lv, lst in (("PNG", png_d), ("NIfTI", nii_d)) for _, d in lst)
        source = "detected" + (" + annotator note" if an else "")
        check += [c for c in (chk_p, chk_n) if c]
    elif an:
        change, lvl, details, source = "see notes", "", "", "annotator note"
    else:
        continue
    row = dict(marmoset=mid, compartment=cmp, gene=s["published_gene"].split("_")[0], slice=s["slice"], file=f,
               change=change, level=lvl, source=source, details=details, check="; ".join(check),
               notes=" | ".join(dict.fromkeys(notes)), confirmed="")
    rows.append(row)

# apply the manual entries last (they win); an entry with change 'none' removes the row
idx = {K(r["marmoset"], r["compartment"], r["file"]): i for i, r in enumerate(rows)}
for k, c in entries.items():
    new = {col: c.get(col, "") for col in COLS}
    new["source"] = "manual entry"; new["confirmed"] = "yes"; new["check"] = ""
    if k in sc and not new.get("gene"):
        new["gene"] = sc[k]["published_gene"].split("_")[0]
    if k in idx:
        rows[idx[k]] = new
    else:
        rows.append(new)
rows = [r for r in rows if r["change"].strip().lower() not in ("none", "no change", "no")]
rows.sort(key=lambda x: (x["marmoset"], x["compartment"], int(x["slice"])))

# --- write the CSV files
with open(OUT + ".csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, COLS); w.writeheader(); w.writerows(rows)
with open(ENTRIES, "w", newline="") as fh:
    w = csv.DictWriter(fh, COLS); w.writeheader()
    w.writerows(sorted(entries.values(), key=lambda x: (x["marmoset"], x["compartment"], int(x["slice"]))))

# --- summary: number of slices per level, source and kind of change ("slice N" replaces the slice numbers)
cnt_change = Counter(c.strip() for r in rows for c in re.split(r",\s*(?![^()]*\))", r["change"]) if c.strip())
summ = [("slices with a change", len(rows)), ("with a check", sum(bool(r["check"]) for r in rows)), ("", "")]
summ += [("level", "slices")] + sorted(Counter(r["level"] or "(not determined)" for r in rows).items())
summ += [("", ""), ("source", "slices")] + sorted(Counter(r["source"] for r in rows).items())
summ += [("", ""), ("change", "slices")] + [(re.sub(r"slice \d+", "slice N", k), v) for k, v in
                                            Counter(re.sub(r"slice \d+", "slice N", k) for k in cnt_change.elements()).most_common()]
for s_ in summ:
    print(*s_, sep="\t")

# --- Excel workbook: sheet "changes" (rows with a check are filled orange), "summary" and "how to read"
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
wb = Workbook(); ws = wb.active; ws.title = "changes"
ws.append(COLS)
for c in ws[1]:
    c.font = Font(bold=True)
for r in rows:
    ws.append([r[c] for c in COLS])
    if r["check"]:
        for c in ws[ws.max_row]:
            c.fill = PatternFill("solid", fgColor="FCE4B6")
ws.freeze_panes = "F2"; ws.auto_filter.ref = ws.dimensions
for col, wdt in zip("ABCDEFGHIJKL", (10, 10, 9, 6, 17, 34, 12, 18, 70, 40, 60, 12)):
    ws.column_dimensions[col].width = wdt
ws2 = wb.create_sheet("summary")
for s_ in summ:
    ws2.append(list(s_))
ws2.column_dimensions["A"].width = 60
ws3 = wb.create_sheet("how to read")
for line in [
    "One row per slice that was changed by hand. Slices not listed were not changed (background clean-up does not count).",
    "change: what was done (replaced, mirrored, rotated+flipped, flipped, fixed (cropped), re-exported, erased/painted on tissue, ...).",
    "level: PNG = done in the compartment PNG; NIfTI = done in the pipeline NIfTI (before registration).",
    "source: manual entry > manual screening sheet / annotator note > detected (content checks).",
    "details: the manual screening sheet's wording, then what the data shows ('data: ...').",
    "check: only real conflicts (sheet vs data, or an unclassified tissue change). Rows with a check are orange.",
    "To correct a row: edit change/level/notes, put 'yes' in confirmed, save the CSV, and rebuild",
    "  (python code/build_slice_changes.py). Confirmed rows are kept in slice_changes_manual_entries.csv and always win.",
    "  To mark a listed slice as not changed, set change to 'none' and confirmed to 'yes'.",
]:
    ws3.append([line])
ws3.column_dimensions["A"].width = 140
wb.save(OUT + ".xlsx")
print("written", OUT + ".csv/.xlsx", len(rows), "rows")
