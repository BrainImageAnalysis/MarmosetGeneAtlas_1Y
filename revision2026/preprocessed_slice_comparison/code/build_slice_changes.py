"""Build slice_changes.{csv,xlsx}: ONE sheet, one row per slice that was changed by hand (2026-11-19).

What counts as a change: replaced, mirrored, rotated/flipped, re-exported/fixed, erased or painted ON THE TISSUE
SECTION. Background clean-up (debris, letters, crosses, edge lines, loose fragments, crop/pad), whether done by the
preprocessing code or by hand, is not a change and is never flagged.

Precedence for each slice
  1. my_corrections   slice_changes_my_corrections.csv (rows you confirmed; also picked up automatically from
                      slice_changes.csv rows where confirmed_by_me = yes)
  2. your sheets      2023 sheet (manual_screen_changes_202304.csv) and your 2026-11 notes (source_check_zbroken_matches.csv)
  3. detected         content checks: source_check_sheet.csv (which PNG each NIfTI came from) and tissue_check/*.csv
                      (tissue vs background, code/tissue_check.py). The old detector (edited_slices_*) is used only
                      where tissue_check has no result.
Level = where the change was made: PNG (compartment PNG) and/or NIfTI (pipeline NIfTI, before registration).
Taken from the files when they prove it (e.g. the two PNGs are identical -> PNG), otherwise from your sheet.
check = only for real conflicts: your sheet says something the data does not show, or a tissue change that no sheet
explains and that could not be classified.
usage: python code/build_slice_changes.py
"""
import csv, glob, os, re
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
C = os.path.dirname(HERE)
OUT = f"{C}/slice_changes"
CORR = f"{C}/slice_changes_my_corrections.csv"
COLS = ["marmoset", "compartment", "gene", "slice", "file", "change", "level", "source", "details", "check", "notes",
        "confirmed_by_me"]

# --- thresholds (25 um pixels; 1000 px = 0.63 mm2) -------------------------------------------------------------------
ERASE_BLOB = 400      # erased (made lighter) patch on the section, not around a very dark mark
PAINT_BLOB = 1500     # darkened patch on the section, not a very dark mark
ADDED = 1500          # section area present only in the edited image (pasted content)
REMOVED = 1500        # section area gone in the edited image
MIRROR = 0.85         # share of the added area that equals the section's own mirror image
PNG_DIFFERENT = 0.30  # PNG vs zbroken: residual tissue change > 30% of the section -> a different image
PNG_RESIDUAL = 0.12   # ... > 12% -> edited, kind not determined

rd = lambda f: list(csv.DictReader(open(f, newline="", encoding="utf-8-sig")))
K = lambda m, c, f: (m, c, f)

sc = {K(r["marmoset"], r["gene"], r["file"]): r for r in rd(f"{C}/source_check_sheet.csv") if r["sc_category"][:1] in "ABCDEF"}
sheet = defaultdict(list)
for r in rd(f"{C}/manual_screen_changes_202304.csv"):
    sheet[K(r["marmoset"], r["gene"], r["expected_file"])].append(r)
notes26 = {K(r["marmoset"], r["gene"], r["file"]): r for r in rd(f"{C}/source_check_zbroken_matches.csv")}
tc = defaultdict(dict)
for f in glob.glob(f"{C}/tissue_check/*.csv"):
    for r in rd(f):
        tc[K(r["marmoset"], r["gene"], r["file"])].setdefault(r["level"], []).append(r)
# PNG-level rows re-run with the unrotated/unflipped scores replace the first run's PNG rows
for f in glob.glob(f"{C}/tissue_check_png/*.csv"):
    redo = defaultdict(list)
    for r in rd(f):
        redo[K(r["marmoset"], r["gene"], r["file"])].append(r)
    for k, v in redo.items():
        tc[k]["PNG"] = v
# NIfTI-level rows re-measured with the stricter test (opening, real intensity change) replace the first run's
for f in glob.glob(f"{C}/tissue_check_nifti_redo/*.csv"):
    for r in rd(f):
        tc[K(r["marmoset"], r["gene"], r["file"])]["NIfTI"] = [r]
det = {K(r["marmoset"], r["gene"], r["file"]): r for r in rd(f"{C}/edited_slices_all_marmosets_img_recheck.csv")}
by_slice = {(k[0], k[1], int(v["slice"])): k for k, v in sc.items()}

# my corrections: file + confirmed rows in the current sheet
corr = {}
if os.path.exists(CORR):
    corr = {K(r["marmoset"], r["compartment"], r["file"]): r for r in rd(CORR)}
if os.path.exists(OUT + ".csv"):
    for r in rd(OUT + ".csv"):
        if r.get("confirmed_by_me", "").strip().lower() in ("yes", "y", "1", "x"):
            corr[K(r["marmoset"], r["compartment"], r["file"])] = {c: r.get(c, "") for c in COLS}


def n(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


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
        elif key in det:      # fallback: old detector, tissue edits only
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
        old_sec_small = "could not" not in t.get("note", "") and n(t["removed_px"]) < 0.05 * sec and n(t["added_px"]) > 0.6 * sec
        d = t["compared"]
        if old_sec_small:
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
    return " + ".join(x for x, y in (("PNG", png), ("NIfTI", nii)) if y)


rows = []
for key, s in sc.items():
    mid, cmp, f = key
    sh, n26 = sheet.get(key, []), notes26.get(key, {})
    png_d, chk_p = png_detected(key, s)
    nii_d, chk_n = nifti_detected(key, s)
    notes = []
    if n26:
        notes += [v for v in (n26.get("To-do", ""), n26.get("slice_source_note", ""), n26.get("review_after_registration", "")) if v]
    rr = s.get("review_after_registration", "")
    if "re-registered 2026-11-19" in rr:
        notes.append("re-registered 2026-11-19 with the corrected slice; PROCESSED updated")
    elif s["sc_category"][:1] in "EF":
        notes.append(f"registered data still uses the old PNG {s['sc_source_png']}")
    check = []
    if sh:
        # your 2023 sheet decides WHAT was done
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
        source = "your 2023 sheet"
        if s.get("user_sheet_vs_source_check") == "CONTRADICTED":
            check.append(f"your sheet says '{txt}', but the data does not show it")
    elif png_d or nii_d:
        change = ", ".join(dict.fromkeys(c for c, _ in png_d + nii_d))
        lvl = level_of(png_d, nii_d)
        details = "; ".join(f"{lv}: {d}" for lv, lst in (("PNG", png_d), ("NIfTI", nii_d)) for _, d in lst)
        source = "detected" + (" + your 2026 note" if n26 else "")
        check += [c for c in (chk_p, chk_n) if c]
    elif n26:
        change, lvl, details, source = "see notes", "", "", "your 2026 note"
    else:
        continue
    row = dict(marmoset=mid, compartment=cmp, gene=s["published_gene"].split("_")[0], slice=s["slice"], file=f,
               change=change, level=lvl, source=source, details=details, check="; ".join(check),
               notes=" | ".join(dict.fromkeys(notes)), confirmed_by_me="")
    rows.append(row)

# apply my corrections last (they win); a correction with change 'none' removes the row
idx = {K(r["marmoset"], r["compartment"], r["file"]): i for i, r in enumerate(rows)}
for k, c in corr.items():
    new = {col: c.get(col, "") for col in COLS}
    new["source"] = "my correction"; new["confirmed_by_me"] = "yes"; new["check"] = ""
    if k in sc and not new.get("gene"):
        new["gene"] = sc[k]["published_gene"].split("_")[0]
    if k in idx:
        rows[idx[k]] = new
    else:
        rows.append(new)
rows = [r for r in rows if r["change"].strip().lower() not in ("none", "no change", "no")]
rows.sort(key=lambda x: (x["marmoset"], x["compartment"], int(x["slice"])))

with open(OUT + ".csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, COLS); w.writeheader(); w.writerows(rows)
with open(CORR, "w", newline="") as fh:
    w = csv.DictWriter(fh, COLS); w.writeheader()
    w.writerows(sorted(corr.values(), key=lambda x: (x["marmoset"], x["compartment"], int(x["slice"]))))

# summary
cnt_change = Counter(c.strip() for r in rows for c in re.split(r",\s*(?![^()]*\))", r["change"]) if c.strip())
summ = [("slices with a change", len(rows)), ("with a check", sum(bool(r["check"]) for r in rows)), ("", "")]
summ += [("level", "slices")] + sorted(Counter(r["level"] or "(not determined)" for r in rows).items())
summ += [("", ""), ("source", "slices")] + sorted(Counter(r["source"] for r in rows).items())
summ += [("", ""), ("change", "slices")] + [(re.sub(r"slice \d+", "slice N", k), v) for k, v in
                                            Counter(re.sub(r"slice \d+", "slice N", k) for k in cnt_change.elements()).most_common()]
for s_ in summ:
    print(*s_, sep="\t")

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
    "source: my correction > your 2023 sheet / your 2026 note > detected (content checks).",
    "details: your sheet's wording, then what the data shows ('data: ...').",
    "check: only real conflicts (sheet vs data, or an unclassified tissue change). Rows with a check are orange.",
    "To correct a row: edit change/level/notes, put 'yes' in confirmed_by_me, save the CSV, and rebuild",
    "  (python code/build_slice_changes.py). Confirmed rows are kept in slice_changes_my_corrections.csv and always win.",
    "  To mark a listed slice as not changed, set change to 'none' and confirmed_by_me to 'yes'.",
]:
    ws3.append([line])
ws3.column_dimensions["A"].width = 140
wb.save(OUT + ".xlsx")
print("written", OUT + ".csv/.xlsx", len(rows), "rows")
