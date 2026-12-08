#!/usr/bin/env python
"""One figure per gene: each manually manipulated section next to its original, with the approximately matching BMCR
coronal plane of bmcr_img (colour) and bmcr_map (greyscale), without vs with the manual corrections.

  python make_manualcorrs_figure.py --cmp 10_gene --gene IDH3A
  python make_manualcorrs_figure.py --cmp 04_gene --gene ATP2C1

Sections shown: slices listed in preprocessed_slice_comparison/slice_changes.csv whose input really differs between the two
reruns, plus unlisted slices whose input differs in shape or in > 0.5 % of pixels (by > 0.01).
BMCR plane: from the INR warp (R08_0678/INR/stack/warp_g), the plane y in 93..317 whose median source-slice coordinate
(over template tissue) is closest to the section.
Output (refuses to overwrite): <rerun>/rerun_noslurm_nomanualcorrs/R08_0678/compare_manualcorrs/figures/
  manualcorrs_<gene>.{pdf,svg,png} and manualcorrs_<gene>_rows.csv (slice, change, BMCR plane).
Fonts: Arial if installed, otherwise Nimbus Sans for PDF/PNG; the SVG keeps text editable with font-family Arial.

Reads, from both rerun roots (rerun_noslurm_nomanualcorrs/ and rerun_noslurm_withmanualcorrs/, marmoset R08_0678):
<cmp>/img_*.nii.gz and imgRGB_*.nii.gz (the input sections), out/<cmp>/3D/img3D_BMCR.nii.gz (bmcr_img, written by
map2BMCR_rerun.py) and out_seg/<cmp>/3D/img3D_BMCR.nii.gz (bmcr_map, written by rerun_seg.py); and the template
(new_ref_bl.nii). Slice numbers are 0-based positions in the sorted list of the img_ files.
"""
import argparse, csv, os, sys
import numpy as np, nibabel as nib, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

MNT = os.environ.get("SHIMO_MNT", os.path.expanduser("~/projects_mnt/"))   # folder that holds the data folders (ends with "/")
RR = MNT + "ISH_reg_pipeline_rerun_noslurm/"
ROOTS = {"no": RR + "rerun_noslurm_nomanualcorrs/R08_0678/", "with": RR + "rerun_noslurm_withmanualcorrs/R08_0678/"}
HERE = os.path.dirname(os.path.abspath(__file__))
SC = os.path.join(HERE, "..", "preprocessed_slice_comparison", "slice_changes.csv")
WARP = MNT + "skibbe_database/ISH/R08_0678/INR/stack/warp_g.tar.gz"
TEMPLATE = MNT + "skibbe_database/template/STPT/new_ref_bl.nii"
Y0, Y1 = 93, 318     # template y slices (axis 1) that the INR warp covers: Y0 .. Y1 - 1
MM = 1 / 25.4        # inches per mm: figure sizes below are given in mm

# font of the figure text: Arial if installed, otherwise Nimbus Sans
fams = [f.name for f in font_manager.fontManager.ttflist]
FONT = "Arial" if "Arial" in fams else "Nimbus Sans"
plt.rcParams.update({"font.family": FONT, "font.size": 6, "axes.linewidth": 0.5, "lines.linewidth": 0.75,
                     "pdf.fonttype": 42, "svg.fonttype": "none"})


def new_file(p):
    """Refuse to write over an existing file."""
    if os.path.lexists(p):
        sys.exit(f"refused to overwrite {p}")
    return p


def slice_to_plane(nsec):
    """median subject slice index for each BMCR plane y = Y0.. (from the INR warp's section coordinate)."""
    g = torch.load(WARP)[0, ..., 1].numpy()                    # (256, 225, 230), normalised coord along sections
    z = (nsec - 1) - (g + 1) / 2 * (nsec - 1)                  # map2BMCR sorts sections in reverse
    T = nib.load(TEMPLATE).get_fdata()[:, Y0:Y0 + g.shape[1], :]
    tis = T < 200                                              # template: tissue dark, background 255
    return np.array([np.median(z[:, j, :][tis[:, j, :]]) if tis[:, j, :].any() else np.nan for j in range(g.shape[1])])


def tissue_bbox(a, pad=0.06):
    """bounding box of tissue (darker than background by > 0.03) in a 2D grey image, padded, made square."""
    m = a < np.percentile(a, 90) - 0.03
    from scipy.ndimage import binary_opening
    m = binary_opening(m, iterations=3)
    if not m.any():
        return 0, a.shape[0], 0, a.shape[1]
    r, c = np.where(m)
    r0, r1, c0, c1 = r.min(), r.max(), c.min(), c.max()
    s = int(max(r1 - r0, c1 - c0) * (1 + 2 * pad)); cr, cc = (r0 + r1) // 2, (c0 + c1) // 2
    return cr - s // 2, cr - s // 2 + s, cc - s // 2, cc - s // 2 + s


def crop_pad(img, bb, fill):
    """Crop img to the box bb = (r0, r1, c0, c1); the part of the box outside the image is filled with `fill`."""
    r0, r1, c0, c1 = bb
    out = np.full((r1 - r0, c1 - c0) + img.shape[2:], fill, dtype=img.dtype)
    rr0, cc0 = max(r0, 0), max(c0, 0); rr1, cc1 = min(r1, img.shape[0]), min(c1, img.shape[1])
    out[rr0 - r0:rr1 - r0, cc0 - c0:cc1 - c0] = img[rr0:rr1, cc0:cc1]
    return out


def main():
    """Make the figure of one gene and its table of rows (see the top of this file)."""
    ap = argparse.ArgumentParser(); ap.add_argument("--cmp", required=True); ap.add_argument("--gene", required=True)
    a = ap.parse_args()
    out = ROOTS["no"] + "compare_manualcorrs/figures/"; os.makedirs(out, exist_ok=True)
    stem = out + f"manualcorrs_{a.gene}"

    # sections to show: listed in the sheet and different between the two reruns, or different in shape or in > 0.5 % of
    # the pixels
    sheet = {r["file"]: r for r in csv.DictReader(open(SC))
             if r["marmoset"] == "R08_0678" and r["compartment"] == a.cmp and r["change"].lower() != "none"}
    files = sorted(f for f in os.listdir(ROOTS["with"] + a.cmp) if f.startswith("img_"))
    nsec = len(files)
    rows = []
    for z, f in enumerate(files):
        x = {k: nib.load(f"{ROOTS[k]}{a.cmp}/{f}").get_fdata() for k in ROOTS}
        same_shape = x["no"].shape == x["with"].shape
        pct = float((np.abs(x["no"] - x["with"]) > 0.01).mean() * 100) if same_shape else 100.0
        differs = (not same_shape) or np.abs(x["no"] - x["with"]).max() > 0
        if (f in sheet and differs) or (not same_shape) or pct > 0.5:
            ch = f"{sheet[f]['change']} ({sheet[f]['level']})" if f in sheet else "NIfTI edited (not in sheet)"
            rows.append(dict(slice=z, file=f, change=ch, pct_px_changed=round(pct, 2)))
    print(f"{a.gene}: {len(rows)} sections to show")

    # BMCR coronal plane (template y) that matches each section
    y2z = slice_to_plane(nsec)
    zmin, zmax = np.nanmin(y2z), np.nanmax(y2z)
    for r in rows:
        r["bmcr_y"] = Y0 + int(np.nanargmin(np.abs(y2z - r["slice"])))
        r["outside_bmcr_range"] = not (zmin - 0.5 <= r["slice"] <= zmax + 0.5)

    # BMCR volumes of both reruns: gene image (RGB, uint8) and expression map (0..1)
    vol = {}
    for k in ROOTS:
        d = np.asanyarray(nib.load(f"{ROOTS[k]}out/{a.cmp}/3D/img3D_BMCR.nii.gz").dataobj)
        vol[("img", k)] = np.stack([d["R"], d["G"], d["B"]], -1)
        m = np.asanyarray(nib.load(f"{ROOTS[k]}out_seg/{a.cmp}/3D/img3D_BMCR.nii.gz").dataobj).astype(np.float32)
        vol[("map", k)] = m / 255.0 if m.max() > 1.5 else m
    # one fixed coronal crop for all BMCR panels: template tissue over the planes used
    T = nib.load(TEMPLATE).get_fdata()
    tis = (T[:, Y0:Y1, :] < 200).any(1)
    xs, zs = np.where(tis); pad = 4
    bx = (max(xs.min() - pad, 0), min(xs.max() + pad, T.shape[0])); bz = (max(zs.min() - pad, 0), min(zs.max() + pad, T.shape[2]))

    # one contrast stretch for every colour panel (2D sections and bmcr_img): luminance 1st percentile of the tissue in the
    # corrected bmcr_img -> 0, its 95th percentile -> 1
    L = vol[("img", "with")].astype(np.float32).mean(-1) / 255.0
    Lt = L[:, Y0:Y1, :][(T[:, Y0:Y1, :] < 200)]
    lo, hi = float(np.percentile(Lt, 1)), float(np.percentile(Lt, 95))
    stretch = lambda x: np.clip((x - lo) / (hi - lo), 0, 1)
    print(f"colour stretch: {lo:.3f} -> 0, {hi:.3f} -> 1")

    # layout: 2 blocks side by side, 6 panels per block; lengths in inches (mm * MM)
    ncol_blocks, npan = 2, 6
    nrow = int(np.ceil(len(rows) / ncol_blocks))
    W = 180 * MM; lm, rm, gap = 2 * MM, 2 * MM, 4 * MM
    pw = (W - lm - rm - gap * (ncol_blocks - 1)) / (ncol_blocks * npan)
    lab_h, head_h, top_h = 2.6 * MM, 6.0 * MM, 5.0 * MM
    rh = pw + lab_h
    H = top_h + head_h + nrow * rh + 1 * MM
    fig = plt.figure(figsize=(W, H))
    heads = ["original\nsection", "manipulated\nsection", "bmcr_img\nwithout", "bmcr_img\nwith",
             "bmcr_map\nwithout", "bmcr_map\nwith"]
    # column headings, line between the blocks, title
    for b in range(ncol_blocks):
        x0 = lm + b * (npan * pw + gap)
        for j, h in enumerate(heads):
            fig.text((x0 + (j + 0.5) * pw) / W, 1 - (top_h + head_h * 0.45) / H, h, ha="center", va="center", fontsize=7)
        if b:
            xl = (x0 - gap / 2) / W
            fig.add_artist(plt.Line2D([xl, xl], [0.005, 1 - top_h / H], lw=0.5, color="0.5"))
    fig.text(0.5, 1 - 1.0 * MM / H, f"{a.gene}: manually manipulated sections and their effect on the BMCR volumes "
             f"(without vs with manual corrections)", fontsize=8, ha="center", va="top")

    # one row of six panels per section: original and manipulated section, bmcr_img and bmcr_map without and with
    for i, r in enumerate(rows):
        b, rr = divmod(i, nrow)
        x0 = lm + b * (npan * pw + gap)
        ytop = top_h + head_h + rr * rh
        fig.text(x0 / W, 1 - (ytop + lab_h * 0.55) / H,
                 f"slice {r['slice']}: {r['change']}   ·   BMCR plane y = {r['bmcr_y']}"
                 + (" (outside BMCR range)" if r["outside_bmcr_range"] else ""),
                 fontsize=6, va="center")
        sec = {k: nib.load(f"{ROOTS[k]}{a.cmp}/imgRGB_{r['file'][4:]}").get_fdata().squeeze() for k in ROOTS}
        panels = []
        for k in ("no", "with"):
            s = np.clip(sec[k], 0, 1)
            panels.append((stretch(crop_pad(s, tissue_bbox(s.min(-1)), 1.0)), None))
        y = r["bmcr_y"]
        for kind in ("img", "map"):
            for k in ("no", "with"):
                p = vol[(kind, k)][bx[0]:bx[1], y, bz[0]:bz[1]]
                p = np.rot90(p, 1)
                panels.append((p, "gray") if kind == "map" else (stretch(p.astype(np.float32) / 255.0), None))
        for j, (img, cm) in enumerate(panels):
            ax = fig.add_axes([(x0 + j * pw + 0.15 * MM) / W, 1 - (ytop + lab_h + pw - 0.15 * MM) / H,
                               (pw - 0.3 * MM) / W, (pw - 0.3 * MM) / H])
            if cm:
                ax.imshow(img, cmap=cm, vmin=0, vmax=1, interpolation="nearest")
            else:
                ax.imshow(img, interpolation="bilinear")
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_facecolor("black" if cm else "white")
            for sp in ax.spines.values():
                sp.set_linewidth(0.5); sp.set_color("0.6")

    # save the figure and the table of rows
    for ext, kw in (("pdf", {}), ("svg", {}), ("png", {"dpi": 400})):
        fig.savefig(new_file(f"{stem}.{ext}"), **kw)
    if FONT != "Arial":   # tag the editable SVG text as Arial so it renders in Arial where installed
        s = open(f"{stem}.svg").read()
        open(f"{stem}.svg", "w").write(s.replace(f"font-family:'{FONT}'", "font-family:Arial")
                                       .replace(f"font-family: '{FONT}'", "font-family: Arial")
                                       .replace(f'font-family="{FONT}"', 'font-family="Arial"'))
    with open(new_file(f"{stem}_rows.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"written {stem}.pdf/.svg/.png  ({W / MM:.0f} x {H / MM:.0f} mm, font {FONT})")


if __name__ == "__main__":
    main()
