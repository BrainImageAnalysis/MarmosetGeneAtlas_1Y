#!/usr/bin/env python
"""Selected sections per gene: manipulated section next to its original, with the matching BMCR coronal plane of
bmcr_map without vs with the manual corrections. Helpers come from make_manualcorrs_figure.py.

  python make_manualcorrs_figure_selected.py --cmp 04_gene --gene ATP2C1 --slices 5,27,31,38,58,62,78,86
  python make_manualcorrs_figure_selected.py --cmp 10_gene --gene IDH3A  --slices 14,32,35,48,65,81,88

- Change labels: preprocessed_slice_comparison/slice_changes_forsubmission.csv; only "replaced" and "rotated, mirrored".
- ISH sections are shown with their unaltered RGB values (no contrast stretch); maps greyscale 0-1.
- Output (refuses to overwrite): .../compare_manualcorrs/figures/manualcorrs_<gene>_selected.{pdf,svg,png,_rows.csv}
- --slices: comma-separated slice numbers (0-based positions in the sorted list of the img_ files of the compartment).
- Reads the same rerun folders, template and INR warp as make_manualcorrs_figure.py (without the bmcr_img volumes).
"""
import argparse, csv, os, sys
import numpy as np, nibabel as nib
import matplotlib.pyplot as plt
import make_manualcorrs_figure as M   # sets matplotlib backend, fonts (6-8 pt), line widths

SHEET = os.path.join(M.HERE, "..", "preprocessed_slice_comparison", "slice_changes_forsubmission.csv")
KEEP = ("replaced", "rotated, mirrored")   # change labels that are shown, in the order of the figure rows


def main():
    """Make the figure of the selected sections of one gene and its table of rows."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmp", required=True); ap.add_argument("--gene", required=True); ap.add_argument("--slices", required=True)
    a = ap.parse_args()
    want = [int(s) for s in a.slices.split(",")]
    out = M.ROOTS["no"] + "compare_manualcorrs/figures/"; os.makedirs(out, exist_ok=True)
    stem = out + f"manualcorrs_{a.gene}_selected"

    # check each requested slice against the sheet and against the two inputs
    sheet = {int(r["slice"]): r for r in csv.DictReader(open(SHEET))
             if r["marmoset id"] == "R08_0678" and r["gene folder"] == a.cmp}
    files = sorted(f for f in os.listdir(M.ROOTS["with"] + a.cmp) if f.startswith("img_"))
    rows = []
    for z in want:
        r = sheet.get(z)
        if r is None or r["change"] not in KEEP:
            sys.exit(f"slice {z}: not listed as {KEEP} in {SHEET} ({r['change'] if r else 'not listed'})")
        f = files[z]
        if f != r["file name"]:
            sys.exit(f"slice {z}: file {f} != sheet {r['file name']}")
        x = {k: nib.load(f"{M.ROOTS[k]}{a.cmp}/{f}").get_fdata() for k in M.ROOTS}
        if x["no"].shape == x["with"].shape and np.array_equal(x["no"], x["with"]):
            sys.exit(f"slice {z}: input identical without and with corrections; nothing to show")
        rows.append(dict(slice=z, file=f, change=r["change"]))
    rows.sort(key=lambda r: (KEEP.index(r["change"]), r["slice"]))

    # BMCR coronal plane (template y) that matches each section
    y2z = M.slice_to_plane(len(files))
    zmin, zmax = np.nanmin(y2z), np.nanmax(y2z)
    for r in rows:
        r["bmcr_y"] = M.Y0 + int(np.nanargmin(np.abs(y2z - r["slice"])))
        r["outside_bmcr_range"] = not (zmin - 0.5 <= r["slice"] <= zmax + 0.5)

    # BMCR expression maps of both reruns (0..1) and one coronal crop for all map panels (template tissue + 4 voxels)
    vol = {}
    for k in M.ROOTS:
        m = np.asanyarray(nib.load(f"{M.ROOTS[k]}out_seg/{a.cmp}/3D/img3D_BMCR.nii.gz").dataobj).astype(np.float32)
        vol[k] = m / 255.0 if m.max() > 1.5 else m
    T = nib.load(M.TEMPLATE).get_fdata()
    xs, zs = np.where((T[:, M.Y0:M.Y1, :] < 200).any(1)); pad = 4
    bx = (max(xs.min() - pad, 0), min(xs.max() + pad, T.shape[0])); bz = (max(zs.min() - pad, 0), min(zs.max() + pad, T.shape[2]))

    # layout: 2 blocks side by side, 4 panels per block; lengths in inches (mm * MM)
    MM = M.MM; nb, npan = 2, 4
    nrow = int(np.ceil(len(rows) / nb))
    W = 180 * MM; lm, rm, gap = 2 * MM, 2 * MM, 5 * MM
    pw = (W - lm - rm - gap * (nb - 1)) / (nb * npan)
    lab_h, head_h, top_h = 3.0 * MM, 6.0 * MM, 5.0 * MM
    rh = pw + lab_h
    H = top_h + head_h + nrow * rh + 1 * MM
    fig = plt.figure(figsize=(W, H))
    fig.text(0.5, 1 - 1.0 * MM / H, f"{a.gene}: manually manipulated sections and their effect on the BMCR segmentation map",
             fontsize=8, ha="center", va="top")
    heads = ["original\nsection", "manipulated\nsection", "bmcr_map\nwithout corrections", "bmcr_map\nwith corrections"]
    for b in range(nb):
        x0 = lm + b * (npan * pw + gap)
        for j, h in enumerate(heads):
            fig.text((x0 + (j + 0.5) * pw) / W, 1 - (top_h + head_h * 0.45) / H, h, ha="center", va="center", fontsize=7)
        if b:
            xl = (x0 - gap / 2) / W
            fig.add_artist(plt.Line2D([xl, xl], [0.01, 1 - top_h / H], lw=0.5, color="0.5"))

    # one row of four panels per section: original and manipulated section, bmcr_map without and with
    for i, r in enumerate(rows):
        b, rr = divmod(i, nrow)
        x0 = lm + b * (npan * pw + gap); ytop = top_h + head_h + rr * rh
        fig.text(x0 / W, 1 - (ytop + lab_h * 0.55) / H,
                 f"slice {r['slice']}: {r['change']}   ·   BMCR plane y = {r['bmcr_y']}"
                 + (" (outside BMCR range)" if r["outside_bmcr_range"] else ""), fontsize=6, va="center")
        imgs = []
        for k in ("no", "with"):   # original (= input of the run without corrections), manipulated (= published input)
            s = nib.load(f"{M.ROOTS[k]}{a.cmp}/imgRGB_{r['file'][4:]}").get_fdata().squeeze()
            c = M.crop_pad(s, M.tissue_bbox(s.min(-1)), np.nan)   # unaltered RGB; any padding beyond the image edge is
            fill = np.median(np.concatenate([s[0], s[-1], s[:, 0], s[:, -1]]), axis=0)   # filled with its own background
            imgs.append((np.clip(np.where(np.isnan(c), fill, c), 0, 1), None))
        for k in ("no", "with"):
            imgs.append((np.rot90(vol[k][bx[0]:bx[1], r["bmcr_y"], bz[0]:bz[1]], 1), "gray"))
        for j, (img, cm) in enumerate(imgs):
            ax = fig.add_axes([(x0 + j * pw + 0.15 * MM) / W, 1 - (ytop + lab_h + pw - 0.15 * MM) / H,
                               (pw - 0.3 * MM) / W, (pw - 0.3 * MM) / H])
            if cm:
                ax.imshow(img, cmap=cm, vmin=0, vmax=1, interpolation="nearest")
            else:
                ax.imshow(img, interpolation="bilinear")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.5); sp.set_color("0.6")

    # save the figure and the table of rows
    for ext, kw in (("pdf", {}), ("svg", {}), ("png", {"dpi": 400})):
        fig.savefig(M.new_file(f"{stem}.{ext}"), **kw)
    if M.FONT != "Arial":
        s = open(f"{stem}.svg").read()
        open(f"{stem}.svg", "w").write(s.replace(f"font-family:'{M.FONT}'", "font-family:Arial")
                                       .replace(f"font-family: '{M.FONT}'", "font-family: Arial"))
    with open(M.new_file(f"{stem}_rows.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"{a.gene}: {len(rows)} rows -> {stem}.pdf/.svg/.png ({W / MM:.0f} x {H / MM:.0f} mm, font {M.FONT})")


if __name__ == "__main__":
    main()
