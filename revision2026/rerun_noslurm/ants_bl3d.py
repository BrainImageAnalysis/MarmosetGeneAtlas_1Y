"""3D -> BMCR for marmosets whose backlit was registered to the template with ANTs, not with an INR warp (2026-11-25).

R08_0457 has no skibbe_database/ISH/<MID>/INR/stack/warp_g.tar.gz. Its backlit 3D stack
ISH_reg_pipeline_data/<MID>/out/01_backlit/3D/img.nii.gz (784x130x699, 0.0446/0.268/0.0446 mm, origin 0) was registered to
the template in Jan 2024 (registration/3D/regme_avg3D_01_antspy.py, fixed = ref/new_ref_bl_charpad2.nii), giving
out/01_backlit/3D/trafo_01_Composite.h5 (affine + displacement field). The 2022 segmentation volumes of R08_0457
(out_seg/<cmp>_seg/3D/) were mapped with the same kind of transform via antsApplyTransforms.

That backlit stack is the 2D backlit slices (out/01_backlit/10/img/), rot90(k=3), in reverse order, with 20 copies of the
first and last slice on each side: the same recipe as rerun_seg.py's img_unmasked, but on the backlit's own grid. A gene
stack built the same way on that grid is warped with the composite onto the template grid (new_ref_bl.nii, 256x356x230).

Check (2026-11-25): warping the backlit img.nii.gz with this code reproduces the 2024 out/01_backlit/3D/img_2_STPT_8bit.nii.gz
within one uint8 step (corr 0.99987) inside y 70..318; the 2024 file is zero outside that band (the padded slices), so the
same band is kept here (Y_BAND).
"""
import os
import numpy as np

MNT = os.path.expanduser("~/projects_mnt/")
DATA = os.environ.get("SHIMO_DATA", MNT + "ISH_reg_pipeline_data/")
INR = os.environ.get("SHIMO_INR", MNT + "skibbe_database/ISH/")
PAD = 20
Y_BAND = (70, 319)          # template-grid y slices kept (as in the 2024 img_2_STPT_8bit.nii.gz of R08_0457)


def bl3d_dir(mid):
    return f"{DATA}{mid}/out/01_backlit/3D/"


def has_inr(mid, warp="INR/stack/warp_g.tar.gz"):
    return os.path.exists(f"{INR}{mid}/{warp}")


def has_ants(mid):
    d = bl3d_dir(mid)
    return os.path.exists(d + "trafo_01_Composite.h5") and os.path.exists(d + "img.nii.gz")


def ants_to_template(slices, mid, template):
    """slices: list of 2D float arrays (H, W) in ascending slice order (as the files sort), on the backlit 2D grid.
    Returns the warped volume (float32, template grid), zero outside Y_BAND."""
    import ants
    d = bl3d_dir(mid)
    bl = ants.image_read(d + "img.nii.gz")
    n = len(slices)
    H, W = slices[0].shape
    if bl.shape != (W, n + 2 * PAD, H):
        raise SystemExit(f"stack {(W, n + 2 * PAD, H)} does not match the backlit 3D grid {bl.shape} of {d}img.nii.gz")
    v = np.zeros((W, n + 2 * PAD, H), dtype=np.float32)
    for fi, t in enumerate(slices):
        v[:, n - fi - 1 + PAD, :] = np.rot90(t, k=3)
    v[:, :PAD, :] = v[:, PAD, None, :]
    v[:, PAD + n:, :] = v[:, PAD + n - 1, None, :]
    mv = ants.from_numpy(v, origin=bl.origin, spacing=bl.spacing, direction=bl.direction)
    fx = ants.image_read(template)
    w = ants.apply_transforms(fixed=fx, moving=mv, transformlist=[d + "trafo_01_Composite.h5"],
                              interpolator="linear", defaultvalue=0).numpy().astype(np.float32)
    w[:, :Y_BAND[0], :] = 0
    w[:, Y_BAND[1]:, :] = 0
    return w
