#!/usr/bin/env python
"""Compare the rerun WITHOUT manual slice corrections (_nomanualcorrs) with the rerun WITH them (_withmanualcorrs,
identical input to the published run) and with the published PROCESSED volumes. Read-only on every input.

  python compare_manualcorrs.py --cmp 10_gene --gene IDH3A_1Y_678-10
  python compare_manualcorrs.py --cmp 04_gene --gene ATP2C1_1Y_678-4

Writes to <rerun>/rerun_noslurm_nomanualcorrs/R08_0678/compare_manualcorrs/<cmp>/ (refuses to overwrite):
  per_slice.csv      one row per slice: edited or not (input_fixes_nomanualcorrs.csv + slice_changes.csv),
                     tissue Dice with the backlit for each version, no-vs-with agreement of the registered image and
                     of the segmentation probability
  volumes.csv        Pearson r and Dice@0.5 between no / with / published for bmcr_map, subject_map, bmcr_img (lum.)
  edited_slices_pXX.png  edited slices: backlit | with corrections | without | prob with | prob without
  bmcr_map_views.png     BMCR maps (with / without / published), 3 coronal + 1 axial + 1 sagittal view

Reads, for marmoset R08_0678 and the given compartment:
  both rerun roots (written by rerun_2d.py, map2BMCR_rerun.py and rerun_seg.py): out/<cmp>/3/img/, 3/rgb/ and
      3/log/<file>.args.json (names the backlit slice each section was registered to), out_seg/<cmp>/prob/,
      out/<cmp>/3D/img3D_BMCR.nii.gz, out_seg/<cmp>/3D/img3D_BMCR.nii.gz and subject_map.nii.gz
  ISH_reg_pipeline_data/R08_0678/out/<cmp>/3/img/ (published registered sections, if present)
  PROCESSED/by_gene_all_reallinks/<--gene>/bmcr_map.nii.gz, subject_map.nii.gz, bmcr_img.nii.gz (published volumes)
  input_fixes_nomanualcorrs.csv (next to this script) and ../preprocessed_slice_comparison/slice_changes.csv
In the tables and figures "no" = rerun without the manual corrections, "with" = rerun with them, "pub" = published.
"""
import argparse, csv, glob, os, re, sys
import numpy as np, nibabel as nib

MNT = os.environ.get("SHIMO_MNT", os.path.expanduser("~/projects_mnt/"))   # folder that holds the data folders (ends with "/")
RR = MNT + "ISH_reg_pipeline_rerun_noslurm/"
ROOTS = {"no": RR + "rerun_noslurm_nomanualcorrs/", "with": RR + "rerun_noslurm_withmanualcorrs/"}
DATA = MNT + "ISH_reg_pipeline_data/"
# published volumes, one folder per gene map: by_gene_all/ of the data release if ATLAS_DATA is set
PROC = (os.environ["ATLAS_DATA"].rstrip("/") + "/by_gene_all/") if "ATLAS_DATA" in os.environ else MNT + "PROCESSED/by_gene_all_reallinks/"
TEMPLATE = MNT + "skibbe_database/template/STPT/new_ref_bl.nii"
HERE = os.path.dirname(os.path.abspath(__file__))
SC = os.path.join(HERE, "..", "preprocessed_slice_comparison", "slice_changes.csv")   # slices changed by hand
MID = "R08_0678"


def tissue(a):
    """Tissue mask of a 2D image: darker than the background (90th percentile) by > 0.03, holes filled, specks removed."""
    from scipy.ndimage import binary_fill_holes
    from skimage.morphology import remove_small_objects
    a = np.nan_to_num(a, nan=1.0)
    # ignore the white padding (value 1) around a warped gene canvas when estimating the background level; for the
    # backlit the background itself is ~1, so it is kept there
    v = a[a < 0.995]
    bg = np.percentile(v if v.size > 0.5 * a.size and np.median(v) < 0.95 else a, 90)
    m = binary_fill_holes(a < bg - 0.03)
    return remove_small_objects(m, 500)


def dice(a, b):
    """Dice of two boolean arrays; NaN if both are empty."""
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else float("nan")


def ncc(a, b, m=None):
    """Pearson correlation of two arrays (inside the boolean mask m, if given); NaN with fewer than 3 values or no
    variance."""
    a, b = a.ravel(), b.ravel()
    if m is not None:
        a, b = a[m.ravel()], b[m.ravel()]
    return float(np.corrcoef(a, b)[0, 1]) if a.size > 2 and a.std() > 0 and b.std() > 0 else float("nan")


def lum(rgb):
    """Luminance 0.299 R + 0.587 G + 0.114 B of an RGB NIfTI image (0..255); other images are returned as float32."""
    d = np.asanyarray(rgb.dataobj)
    return 0.299 * d["R"].astype(np.float32) + 0.587 * d["G"] + 0.114 * d["B"] if d.dtype.names else d.astype(np.float32)


def new_file(p):
    """Refuse to write over an existing file."""
    if os.path.lexists(p):
        sys.exit(f"refused to overwrite {p}")
    return p


def main():
    """Write per_slice.csv, volumes.csv and the figures for one compartment (see the top of this file)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmp", required=True); ap.add_argument("--gene", required=True)
    a = ap.parse_args()
    out = f"{ROOTS['no']}{MID}/compare_manualcorrs/{a.cmp}/"
    os.makedirs(out, exist_ok=True)

    # which slices were rebuilt from the original PNG, and what the slice sheet says was done to them
    fixes = {r["file"]: r for r in csv.DictReader(open(os.path.join(HERE, "input_fixes_nomanualcorrs.csv")))
             if r["cmp"] == a.cmp}
    sheet = {}
    if os.path.exists(SC):
        for r in csv.DictReader(open(SC)):
            if r["marmoset"] == MID and r["compartment"] == a.cmp and r["change"].lower() != "none":
                sheet[r["file"]] = f"{r['change']} [{r['level']}]"

    # per slice (state 3, in backlit space): tissue Dice of each version with the backlit slice it was registered to,
    # and agreement between the two reruns (registered image and segmentation probability)
    s3 = {k: sorted(glob.glob(f"{v}{MID}/out/{a.cmp}/3/img/img_*.nii.gz")) for k, v in ROOTS.items()}
    if not s3["no"] or len(s3["no"]) != len(s3["with"]):
        sys.exit(f"state 3 incomplete: {len(s3['no'])} vs {len(s3['with'])} slices")
    rows = []
    for f_no, f_w in zip(s3["no"], s3["with"]):
        fn = os.path.basename(f_no); sid = fn[4:-7]
        # slice number from the file id: id = 10000 + 12 * slice + (compartment number - 1)
        z = (int(sid) - 10000 - (int(a.cmp[:2]) - 1)) // 12
        import json
        fixed_n = json.load(open(f"{ROOTS['no']}{MID}/out/{a.cmp}/3/log/{fn}.args.json"))["FIXED_N"]
        bl = nib.load(fixed_n.replace("/filterd/", "/img/")).get_fdata()
        im = {"no": nib.load(f_no).get_fdata(), "with": nib.load(f_w).get_fdata()}
        pub_f = f"{DATA}{MID}/out/{a.cmp}/3/img/{fn}"
        if os.path.exists(pub_f):
            im["pub"] = nib.load(pub_f).get_fdata()
        tb = tissue(bl)
        tm = {k: tissue(v) for k, v in im.items()}
        r = dict(slice=z, file=fn, rebuilt_from_original=("yes: " + fixes[fn]["source"]) if fn in fixes else "no",
                 slice_sheet=sheet.get(fn, ""))
        for k in im:
            r[f"tissueDice_backlit_{k}"] = round(dice(tm[k], tb), 4)
        r["tissueDice_no_vs_with"] = round(dice(tm["no"], tm["with"]), 4)
        r["ncc_img_no_vs_with"] = round(ncc(im["no"], im["with"], tm["no"] | tm["with"]), 4)
        pr = {k: f"{v}{MID}/out_seg/{a.cmp}/prob/imgRGB_{sid}.nii.gz" for k, v in ROOTS.items()}
        if all(os.path.exists(p) for p in pr.values()):
            p = {k: nib.load(v).get_fdata() for k, v in pr.items()}
            r["prob_mean_absdiff_no_vs_with"] = round(float(np.abs(p["no"] - p["with"]).mean()), 5)
            r["prob_ncc_no_vs_with"] = round(ncc(p["no"], p["with"], tm["no"] | tm["with"]), 4)
        rows.append(r)
    with open(new_file(out + "per_slice.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]) + [k for k in rows[-1] if k not in rows[0]], restval="")
        w.writeheader(); w.writerows(rows)

    # summary per group
    ed = [r for r in rows if r["rebuilt_from_original"] != "no"]; un = [r for r in rows if r["rebuilt_from_original"] == "no"]
    print(f"{a.gene}: {len(rows)} slices, {len(ed)} rebuilt from the original PNG")
    for lab, grp in (("rebuilt (edited) slices", ed), ("unchanged slices", un)):
        if not grp: continue
        m = lambda k: np.nanmean([x[k] for x in grp if x.get(k, "") != ""])
        print(f"  {lab:24s} tissue Dice with backlit: with {m('tissueDice_backlit_with'):.3f}  no {m('tissueDice_backlit_no'):.3f}"
              + (f"  published {m('tissueDice_backlit_pub'):.3f}" if "tissueDice_backlit_pub" in grp[0] else "")
              + f" | no vs with: img ncc {m('ncc_img_no_vs_with'):.3f}"
              + (f", prob ncc {m('prob_ncc_no_vs_with'):.3f}" if "prob_ncc_no_vs_with" in grp[0] else ""))

    # volumes: Pearson r (inside the template for the BMCR volumes) and Dice at 0.5 between the three versions
    # name -> (file under a rerun root, file in the published gene folder)
    vols = {"bmcr_map": ("out_seg/{c}/3D/img3D_BMCR.nii.gz", "bmcr_map.nii.gz"),
            "subject_map": ("out_seg/{c}/3D/subject_map.nii.gz", "subject_map.nii.gz"),
            "bmcr_img": ("out/{c}/3D/img3D_BMCR.nii.gz", "bmcr_img.nii.gz")}
    tmpl = nib.load(TEMPLATE).get_fdata() if os.path.exists(TEMPLATE) else None
    vrows, V = [], {}
    for name, (rel, pub) in vols.items():
        f = {k: f"{v}{MID}/{rel.format(c=a.cmp)}" for k, v in ROOTS.items()}
        f["pub"] = f"{PROC}{a.gene}/{pub}"
        if not all(os.path.exists(p) for p in f.values()):
            print(f"  {name}: missing {[k for k, p in f.items() if not os.path.exists(p)]}"); continue
        d = {}
        for k, p in f.items():
            im = nib.load(p)
            d[k] = lum(im) / 255.0 if name == "bmcr_img" else np.asanyarray(im.dataobj).astype(np.float32)
            if name != "bmcr_img" and d[k].max() > 1.5:   # unscaled uint8 (nibabel applies scl_slope when present)
                d[k] = d[k] / 255.0
        V[name] = d
        m = None
        if name != "subject_map" and tmpl is not None and tmpl.shape == d["no"].shape:
            m = tmpl > 0
        for x, y in (("no", "with"), ("no", "pub"), ("with", "pub")):
            if d[x].shape != d[y].shape:
                vrows.append(dict(volume=name, pair=f"{x}_vs_{y}", note=f"shape {d[x].shape} vs {d[y].shape}")); continue
            row = dict(volume=name, pair=f"{x}_vs_{y}", pearson_r=round(ncc(d[x], d[y], m), 4),
                       mask="template>0" if m is not None else "all voxels")
            if name != "bmcr_img":
                row["dice_at_0.5"] = round(dice(d[x] > 0.5, d[y] > 0.5), 4)
                row["vox_gt0.5_" + x] = int((d[x] > 0.5).sum()); row["vox_gt0.5_" + y] = int((d[y] > 0.5).sum())
            vrows.append(row)
    if vrows:
        keys = []
        for r in vrows:
            keys += [k for k in r if k not in keys]
        with open(new_file(out + "volumes.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, keys, restval=""); w.writeheader(); w.writerows(vrows)
        for r in vrows:
            print("  ", {k: v for k, v in r.items() if not k.startswith("vox")})

    # figures: pages of up to 8 rebuilt slices (backlit | with | without | prob with | prob without) ...
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rgbdir = {k: f"{v}{MID}/out/{a.cmp}/3/rgb/" for k, v in ROOTS.items()}
    def rgb(k, sid):
        """RGB slice sid of rerun k ("no" or "with") as an array (rows, columns, 3)."""
        d = np.asanyarray(nib.load(f"{rgbdir[k]}imgRGB_{sid}.nii.gz").dataobj)
        return np.stack([d["R"], d["G"], d["B"]], -1)
    for page in range(0, len(ed), 8):
        grp = ed[page:page + 8]
        fig, ax = plt.subplots(len(grp), 5, figsize=(15, 3.1 * len(grp)), squeeze=False)
        for i, r in enumerate(grp):
            sid = r["file"][4:-7]
            fixed_n = __import__("json").load(open(f"{ROOTS['no']}{MID}/out/{a.cmp}/3/log/{r['file']}.args.json"))["FIXED_N"]
            panels = [(nib.load(fixed_n.replace("/filterd/", "/img/")).get_fdata(), "gray", "backlit")]
            panels += [(rgb("with", sid), None, "WITH corrections"), (rgb("no", sid), None, "WITHOUT (original PNG)")]
            for k in ("with", "no"):
                p = f"{ROOTS[k]}{MID}/out_seg/{a.cmp}/prob/imgRGB_{sid}.nii.gz"
                panels.append((nib.load(p).get_fdata() if os.path.exists(p) else np.zeros((2, 2)), "magma", f"prob {k}"))
            for j, (img, cm, t) in enumerate(panels):
                ax[i, j].imshow(np.rot90(img) if img.ndim == 2 else np.rot90(img), cmap=cm, vmin=0 if cm == "magma" else None,
                                vmax=0.6 if cm == "magma" else None)
                ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
                if j == 0:
                    ax[i, j].set_ylabel(f"slice {r['slice']}\n{r['slice_sheet'][:28]}", fontsize=8)
                ax[i, j].set_title(t + (f"  Dice {r['tissueDice_backlit_' + ('with' if 'WITH c' in t else 'no')]:.2f}"
                                        if t.startswith("WITH") else ""), fontsize=8)
        fig.suptitle(f"{a.gene}: slices rebuilt from the original PNG (state 3, in backlit space)", fontsize=10)
        fig.tight_layout(); fig.savefig(new_file(f"{out}edited_slices_p{page // 8 + 1:02d}.png"), dpi=80); plt.close(fig)
    # ... and the BMCR map of the three versions: coronal planes y = 140, 200, 260, the middle axial plane and one
    # sagittal plane
    if "bmcr_map" in V:
        d = V["bmcr_map"]; ys = [140, 200, 260]
        fig, ax = plt.subplots(3, 5, figsize=(15, 9))
        for i, k in enumerate(("with", "no", "pub")):
            vw = [d[k][:, y, :] for y in ys] + [d[k][:, :, d[k].shape[2] // 2], d[k][d[k].shape[0] // 2 - 30, :, :]]
            for j, s in enumerate(vw):
                ax[i, j].imshow(np.rot90(s), cmap="magma", vmin=0, vmax=1); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            ax[i, 0].set_ylabel({"with": "WITH corrections", "no": "WITHOUT", "pub": "published"}[k])
        for j, t in enumerate([f"coronal y={y}" for y in ys] + ["axial (mid)", "sagittal"]):
            ax[0, j].set_title(t, fontsize=9)
        fig.suptitle(f"{a.gene}: BMCR segmentation map", fontsize=10)
        fig.tight_layout(); fig.savefig(new_file(out + "bmcr_map_views.png"), dpi=80); plt.close(fig)
    print("written:", out)


if __name__ == "__main__":
    main()
