#!/usr/bin/env python
"""2D ISH -> backlit registration without SLURM, into a NEW folder tree. Nothing existing is ever overwritten.

Same steps and same python functions as align_ish() in
registration/2D/ISH_2Dreg_slurm_state12_affineinit.ipynb, which submits one SLURM job per slice:

  state 0  rigid/affine-init  registration/2D/regme_gene01_affineinit_antspy2.py   -> out/<cmp>/0/
  state 1  affine             registration/2D/regme_gene02_antspy2.py              -> out/<cmp>/1/
  state 3  SyN                registration/2D/regme_gene03_antspy2.py              -> out/<cmp>/3/
           (the code calls it state 2; the published results and map2BMCR.py use the folder name 3, and the
           published 3/ folder holds log_ish2blstate2. This runner uses the folder names: 0, 1, 3.)
  channels apply out/<cmp>/3/trafo/trafo_img_<X>Composite.h5 to imgR/imgG/imgB (linear, default 1; this re-applies
           the published state-3 output exactly), then build 3/rgb/imgRGB_<X> as in
           registration/2D/concatenate_state2_genes_2_rgb.ipynb
  after each state: filterd/ (save_filterd_niis) and a QC stack in out/stacks/ (create_stack)

Folder layout under --root (default ~/projects_mnt/ISH_reg_pipeline_rerun_noslurm/):
  <root>/<MID>/<cmp>/                 input NIfTIs: copy of ISH_reg_pipeline_data/<MID>/<cmp>/ with fixes applied
  <root>/<MID>/<cmp>/RERUN_INPUT.json what was copied and what was replaced (with md5s)
  <root>/<MID>/out/<cmp>/<state>/     img/ trafo/ filterd/ log/ (+ rgb/ for state 3)
  <root>/<MID>/out/stacks/

Commands
  prepare  --mid M --cmp C [--fixes <csv>]
      Copy ISH_reg_pipeline_data/<M>/<C>/ to <root>/<M>/<C>/ (refused if it exists) and apply the fixes listed
      for (M, C) in the fixes CSV (columns marmoset,cmp,file,action,source,note):
        action=raw         img_<X> is copied from ISH_reg_pipeline_raw/<M>/<C>/img_<X>; imgR/G/B/RGB_<X> are
                           regenerated from the current PNG (raw has only img_). Refused unless the img_
                           regenerated from the current PNG equals the raw file (raw is not trusted on its own).
        action=regen       all five files regenerated from the current PNG.
        action=regen_png   all five files regenerated from the PNG given in source (relative to the compartment
                           folder, e.g. zbroken/048.png); used for the _nomanualcorrs inputs (unedited PNGs).
        action=regen_rotated as regen_png (source e.g. ../02_gene_rotated/000.png), but first fills the pure-white
                           corners added by rotating the PNG with the slide colour (fill_rotation_corners), so the
                           cleanup does not leave a tilted grey rectangle and a cross in the padding. The PNG on
                           disk is not changed. Rule: a <cmp>_rotated/ PNG folder takes precedence over <cmp>/
                           (only R08_0457/02_gene_rotated exists).
        action=copy_slice  all five files copied from another slice of the same data folder (source=img_<Y>).
      Also regenerates up to three untouched slices from the middle of the stack and reports whether they equal the
      data files (checks the regeneration).
  update   --mid M --cmp C --slices NNN,NNN|all --reason "..." [--fixes <csv>]
      After PNG edits: regenerate those slices of a prepared input (action from the fixes CSV, default regen).
      Old files -> <input>/superseded_<stamp>/; the gene's out/<C>/<state>/ folders and stacks are moved to
      superseded_<stamp>/ (they no longer match the input); logged under "updates" in RERUN_INPUT.json.
  register --mid M --cmp C --states 0[,1[,3]] [--channels] [--bl-mid auto|<MID>] [--jobs 32] [--threads 4]
      Each state reads the previous state from <root> (never from the published out/). A state folder that
      already exists is refused, unless --resume: then only slices with no output yet are run.
  compare  --mid M --cmp C --state S
      Compare <root>/<M>/out/<C>/<S>/img/ with the published ISH_reg_pipeline_data/<M>/out/<C>/<S>/img/.

Default paths are the sshfs mounts under ~/projects_mnt/ (ISH_reg_pipeline_data, ISH_reg_pipeline_raw,
shimogori_adult_pngs, ISH_reg_pipeline_rerun_noslurm); they can be changed with the environment variables SHIMO_DATA, SHIMO_RAW, SHIMO_PNG, SHIMO_REPO, SHIMO_RERUN_ROOT.
"""
import argparse, csv, glob, hashlib, json, math, os, re, shutil, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

MNT = os.environ.get("SHIMO_MNT", os.path.expanduser("~/projects_mnt/"))   # folder that holds the data folders (ends with "/")
DATA = os.environ.get("SHIMO_DATA", MNT + "ISH_reg_pipeline_data/")   # published input NIfTIs and registration output
RAW = os.environ.get("SHIMO_RAW", MNT + "ISH_reg_pipeline_raw/")      # img_ NIfTIs used by action=raw
PNG = os.environ.get("SHIMO_PNG", MNT + "shimogori_adult_pngs/")      # section PNGs: <MID>/img2d/compartments/<cmp>/
REPO = os.environ.get("SHIMO_REPO", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")) + "/")  # repo holding this script
ROOT = os.environ.get("SHIMO_RERUN_ROOT", MNT + "ISH_reg_pipeline_rerun_noslurm/")   # default --root (all output)
HERE = os.path.dirname(os.path.abspath(__file__))
REG = os.path.join(REPO, "registration")
NB = os.path.join(REG, "preprocessing", "create_bl_gene_niftis_byslice.ipynb")   # its functions regenerate the NIfTIs
# folder name of a state -> its registration script in registration/2D/
SCRIPTS = {0: "regme_gene01_affineinit_antspy2.py", 1: "regme_gene02_antspy2.py", 3: "regme_gene03_antspy2.py"}
CODE_STATE = {0: 0, 1: 1, 3: 2}   # folder name -> state number in align_ish (sets the filterd/ smoothing)
PREV = {1: 0, 3: 1}               # state -> the state whose output it starts from
VARIANTS = ("img", "imgR", "imgG", "imgB", "imgRGB")   # the five files of a slice: grey, R, G, B and RGB image
D = lambda *p: os.path.join(*p)


# ----------------------------------------------------------------------------------------------- safety
def _real(p):
    """Path with symbolic links resolved, ending with '/'."""
    return os.path.realpath(p).rstrip("/") + "/"


def check_root(root):
    """Exit if --root lies inside, or contains, one of the data folders DATA, RAW, PNG. Returns the resolved root."""
    r = _real(root)
    for protected in (DATA, RAW, PNG):
        if r.startswith(_real(protected)) or _real(protected).startswith(r):
            sys.exit(f"refused: --root {root} overlaps {protected}. Use a separate folder.")
    return r


def new_file(path):
    """Refuse to write over an existing file."""
    if os.path.lexists(path):
        raise FileExistsError(f"refused to overwrite {path}")
    return path


def md5(p):
    """MD5 checksum of a file (hex string)."""
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------------------------- prepare
_NB = {}


def nb():
    """Functions and settings of the preprocessing notebook (NB), as a dict of names.
    Runs cells 2, 4, 6, 8 and 10 of the notebook (imports, global settings, helpers, cleanup parameters, processing
    functions; cells are counted from 0, markdown cells included) the first time it is called."""
    if not _NB:
        cells = json.load(open(NB))["cells"]
        for i in (2, 4, 6, 8, 10):
            exec("".join(cells[i]["source"]), _NB)
    return _NB


def current_png(mid, cmp, nnn):
    """Path of the PNG of slice nnn in the compartment folder; NNN_mirrored.png is taken before NNN.png."""
    cdir = f"{PNG}{mid}/img2d/compartments/{cmp}/"
    for name in (f"{nnn:03d}_mirrored.png", f"{nnn:03d}.png"):
        if os.path.isfile(cdir + name):
            return cdir + name
    raise FileNotFoundError(f"no PNG for slice {nnn} in {cdir}")


def slice_of(cmp, fname):
    """Slice number (0-based) from a NIfTI file name <variant>_<X>.nii.gz, where
    X = 10000 + 12 * slice + (compartment number - 1) and the compartment number is the first two characters of cmp."""
    return (int(re.search(r"_(\d+)\.nii", fname).group(1)) - 10000 - (int(cmp[:2]) - 1)) // 12


def fill_rotation_corners(im, dilate=3, band=40):
    """Fill pure-white (255) regions connected to the image border, which rotating a PNG adds around the slide,
    with the median colour of the slide in a `band`-px ring just inside them. The mask is dilated by `dilate` px
    to cover the anti-aliased edge. Returns (image, n filled px, fill colour)."""
    import numpy as np, scipy.ndimage as ndi
    rgb = im[..., :3]
    lab, _ = ndi.label(np.all(rgb == 255, axis=2))
    border = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    m = np.isin(lab, border[border > 0])
    if not m.any():
        return im, 0, None
    m = ndi.binary_dilation(m, iterations=dilate)
    ring = ndi.binary_dilation(m, iterations=band) & ~m
    col = np.median(rgb[ring], axis=0).round().astype(im.dtype)
    out = im.copy(); out[m, :3] = col
    return out, int(m.sum()), [int(c) for c in col]


def regen_variants(mid, cmp, nnn, png=None, fill_corners=False, info=None):
    """{variant: array} for one slice, exactly as the preprocessing notebook (NB) writes them.
    png: a given PNG (e.g. the unedited zbroken/NNN.png) instead of the current one.
    fill_corners: run fill_rotation_corners on the PNG first (for <cmp>_rotated/ PNGs); info gets what was filled."""
    import numpy as np
    g, png = nb(), (png or current_png(mid, cmp, nnn))
    src = png
    if fill_corners:
        import tempfile, imageio.v2 as iio
        im, n, col = fill_rotation_corners(iio.imread(png))
        if info is not None:
            info.update(corner_fill_px=n, corner_fill_rgb=col)
        fd, src = tempfile.mkstemp(suffix=".png"); os.close(fd)
        iio.imwrite(src, im)
    try:
        if "backlit" in cmp:
            return png, {"img": g["process_backlit"](src, g["DEFAULT_PARAMS"])}
        t = g["process_gene"](src, g["DEFAULT_PARAMS"])
    finally:
        if src != png:
            os.remove(src)
    return png, {"img": np.min(t, axis=2), "imgR": t[..., 0], "imgG": t[..., 1], "imgB": t[..., 2], "imgRGB": t}


def save_like_notebook(arr, path):
    """Write arr with the notebook's _save_nifti (3D for an RGB array, else 2D). An existing file is refused."""
    nb()["_save_nifti"](arr, new_file(path), ndim=3 if arr.ndim == 3 else 2)


def equal_to_file(arr, path, tol=1e-6):
    """True if the NIfTI at path has the shape of arr and differs from it by at most tol."""
    import numpy as np, nibabel as nib
    b = nib.load(path).get_fdata()
    return b.shape == arr.shape and float(np.abs(b - arr).max()) <= tol


def read_fixes(a):
    """Rows of the fixes CSV a.fixes for (a.mid, a.cmp); none when no CSV is given."""
    if a.fixes is None:
        return []
    return [r for r in csv.DictReader(open(a.fixes)) if r["marmoset"] == a.mid and r["cmp"] == a.cmp]


def cmd_prepare(a):
    """prepare: copy the input folder of one compartment to <root>/<MID>/<cmp>/ and apply the fixes of the fixes CSV.
    Writes RERUN_INPUT.json (what was copied and replaced, with md5s, and the regeneration check) into the new folder."""
    root = check_root(a.root)
    src, dst = f"{DATA}{a.mid}/{a.cmp}/", f"{root}{a.mid}/{a.cmp}/"
    if not os.path.isdir(src):
        sys.exit(f"no input folder {src}")
    if os.path.lexists(dst):
        sys.exit(f"refused: {dst} already exists. Delete it yourself or use another --root.")
    fixes = read_fixes(a)
    print(f"{len(fixes)} fixes for {a.mid}/{a.cmp} in {a.fixes or 'no fixes CSV'}")

    # build everything in a temporary folder first, rename at the end: a failed prepare leaves no half folder
    tmp = dst.rstrip("/") + f".incomplete_{os.getpid()}/"
    os.makedirs(os.path.dirname(tmp.rstrip("/")), exist_ok=True)
    shutil.copytree(src, tmp, copy_function=shutil.copy2)
    log = dict(created=datetime.now().isoformat(timespec="seconds"), source_folder=src, root=root, fixes=[])
    # apply each fix to the temporary copy
    for r in fixes:
        f, act = r["file"], r["action"]
        sid = re.search(r"_(\d+)\.nii", f).group(1)
        nnn = slice_of(a.cmp, f)
        entry = dict(file=f, slice=nnn, action=act, source=r.get("source", ""), note=r.get("note", ""), replaced={})
        # copy_slice: the five files are copied from another slice of the same data folder
        if act == "copy_slice":
            ssid = re.search(r"_(\d+)", r["source"]).group(1)
            for v in VARIANTS:
                s_, t_ = f"{src}{v}_{ssid}.nii.gz", f"{tmp}{v}_{sid}.nii.gz"
                if not os.path.exists(s_):
                    continue
                old = md5(t_) if os.path.exists(t_) else ""
                if old: os.remove(t_)   # only ever inside the new (temporary) copy
                shutil.copy2(s_, t_)
                entry["replaced"][v] = dict(old_md5=old, new_md5=md5(t_), from_=s_)
        # regenerate the files from a PNG; for action=raw img_ is then copied from ISH_reg_pipeline_raw
        elif act in ("raw", "regen", "regen_png", "regen_rotated"):
            given = None
            if act in ("regen_png", "regen_rotated"):   # source = PNG path relative to the compartment folder,
                given = os.path.normpath(f"{PNG}{a.mid}/img2d/compartments/{a.cmp}/{r['source']}")  # e.g. zbroken/048.png
                if not os.path.isfile(given):
                    shutil.rmtree(tmp); sys.exit(f"refused: {given} does not exist")
            png, arrs = regen_variants(a.mid, a.cmp, nnn, given, fill_corners=act == "regen_rotated", info=entry)
            entry["png"] = png
            if act == "raw":
                rawf = f"{RAW}{a.mid}/{a.cmp}/img_{sid}.nii.gz"
                if not os.path.exists(rawf):
                    shutil.rmtree(tmp); sys.exit(f"refused: {rawf} does not exist")
                if not equal_to_file(arrs["img"], rawf):
                    shutil.rmtree(tmp)
                    sys.exit(f"refused: {rawf} does NOT equal the img_ regenerated from {png}. "
                             f"ISH_reg_pipeline_raw is out of date for this slice; use action=regen.")
                entry["raw_equals_current_png"] = True
            for v, arr in arrs.items():
                t_ = f"{tmp}{v}_{sid}.nii.gz"
                old = md5(t_) if os.path.exists(t_) else ""
                if old: os.remove(t_)
                if act == "raw" and v == "img":
                    shutil.copy2(rawf, t_); how = rawf
                else:
                    save_like_notebook(arr, t_); how = f"regenerated from {png}"
                entry["replaced"][v] = dict(old_md5=old, new_md5=md5(t_), from_=how)
        else:
            shutil.rmtree(tmp); sys.exit(f"unknown action {act!r} for {f}")
        print(f"  {f}: {act} -> replaced {sorted(entry['replaced'])}")
        log["fixes"].append(entry)

    # check the regeneration on up to three untouched slices from the middle of the stack: a regenerated file should
    # equal the data file if that slice was never hand-edited
    fixed = {re.search(r"_(\d+)\.nii", r["file"]).group(1) for r in fixes}
    others = [p for p in sorted(glob.glob(f"{src}img_*.nii.gz")) if re.search(r"_(\d+)\.nii", p).group(1) not in fixed]
    chk = {}
    for p in others[len(others) // 2: len(others) // 2 + 3]:
        sid = re.search(r"_(\d+)\.nii", p).group(1)
        try:
            _, arrs = regen_variants(a.mid, a.cmp, slice_of(a.cmp, p))
            chk[sid] = {v: equal_to_file(arr, f"{src}{v}_{sid}.nii.gz") for v, arr in arrs.items()
                        if os.path.exists(f"{src}{v}_{sid}.nii.gz")}
        except Exception as e:
            chk[sid] = repr(e)
    log["regeneration_check_on_untouched_slices"] = chk
    print("regeneration check (untouched slices; True = regenerated file equals the data file):", chk)
    json.dump(log, open(new_file(f"{tmp}RERUN_INPUT.json"), "w"), indent=1)
    os.rename(tmp, dst)
    print(f"prepared {dst}")


def cmd_update(a):
    """Regenerate chosen slices of an already prepared input from the PNGs (after PNG edits). Nothing is deleted:
    the old files go to <input>/superseded_<stamp>/, and the gene's registration output and stacks (which no longer
    match the input) to out/<cmp>/superseded_<stamp>/ and out/stacks/superseded_<stamp>/, so register can run again."""
    root = check_root(a.root)
    inp, out, stacks = f"{root}{a.mid}/{a.cmp}/", f"{root}{a.mid}/out/{a.cmp}/", f"{root}{a.mid}/out/stacks/"
    if not os.path.exists(inp + "RERUN_INPUT.json"):
        sys.exit(f"no prepared input {inp}")
    files = sorted(os.path.basename(p) for p in glob.glob(inp + "img_*.nii.gz"))
    want = files if a.slices == "all" else [f"img_{10000 + int(z) * 12 + int(a.cmp[:2]) - 1}.nii.gz" for z in a.slices.split(",")]
    if any(f not in files for f in want):
        sys.exit(f"not in {inp}: {[f for f in want if f not in files]}")
    rows = {r["file"]: r for r in read_fixes(a)}
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    # regenerate everything in memory first: a failure leaves the input untouched
    new = {}
    for f in want:
        r = rows.get(f, {"action": "regen", "source": ""})
        info = dict(file=f, slice=slice_of(a.cmp, f), action=r["action"], source=r.get("source", ""))
        if r["action"] not in ("regen", "regen_png", "regen_rotated"):
            sys.exit(f"{f}: update only regenerates from PNGs, the fixes CSV says {r['action']!r}")
        given = None
        if r["action"] != "regen":
            given = os.path.normpath(f"{PNG}{a.mid}/img2d/compartments/{a.cmp}/{r['source']}")
        png, arrs = regen_variants(a.mid, a.cmp, info["slice"], given, fill_corners=r["action"] == "regen_rotated", info=info)
        info["png"] = png
        new[f] = (info, arrs)
        print(f"  regenerated {f} from {png}", flush=True)
    # move the replaced input files to superseded_<stamp>/ and write the regenerated ones
    sup = f"{inp}superseded_{stamp}/"
    os.makedirs(sup)
    log = json.load(open(inp + "RERUN_INPUT.json"))
    upd = dict(time=datetime.now().isoformat(timespec="seconds"), reason=a.reason, superseded_to=sup, slices=[])
    for f, (info, arrs) in new.items():
        sid = re.search(r"_(\d+)\.nii", f).group(1)
        info["replaced"] = {}
        for v, arr in arrs.items():
            t_ = f"{inp}{v}_{sid}.nii.gz"
            old = md5(t_) if os.path.exists(t_) else ""
            if old:
                os.rename(t_, sup + os.path.basename(t_))
            save_like_notebook(arr, t_)
            info["replaced"][v] = dict(old_md5=old, new_md5=md5(t_))
        changed = [v for v, x in info["replaced"].items() if x["old_md5"] != x["new_md5"]]
        info["changed_variants"] = changed
        upd["slices"].append(info)
        print(f"  {f}: {'changed ' + str(changed) if changed else 'unchanged (identical bytes)'}")
    # move the registration output and the stacks of this compartment aside
    moved = []
    for st in sorted(glob.glob(out + "[0-9]*")):
        os.makedirs(f"{out}superseded_{stamp}/", exist_ok=True)
        os.rename(st, f"{out}superseded_{stamp}/{os.path.basename(st)}"); moved.append(st)
    for s_ in sorted(glob.glob(f"{stacks}{a.cmp}_state*.nii.gz")):
        os.makedirs(f"{stacks}superseded_{stamp}/", exist_ok=True)
        os.rename(s_, f"{stacks}superseded_{stamp}/{os.path.basename(s_)}"); moved.append(s_)
    # record the update in RERUN_INPUT.json
    upd["moved_outputs"] = moved
    log.setdefault("updates", []).append(upd)
    tmpj = inp + "RERUN_INPUT.json.tmp"
    json.dump(log, open(tmpj, "w"), indent=1); os.replace(tmpj, inp + "RERUN_INPUT.json")
    print(f"updated {len(new)} slices; old inputs in {sup}; moved aside: {moved}")


# ----------------------------------------------------------------------------------------------- register
_MOD = {}


def _script(state):
    """The registration script of a state (registration/2D/, see SCRIPTS), imported as a module once."""
    if state not in _MOD:
        import importlib.util
        sys.path.insert(0, REG)
        p = D(REG, "2D", SCRIPTS[state])
        spec = importlib.util.spec_from_file_location(f"regme_{state}", p)
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        _MOD[state] = m
    return _MOD[state]


def _with_log(logf, fn, *args):
    """Run fn(*args) with stdout/stderr (including ANTs' C++ output) sent to logf."""
    fd = os.open(logf, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    so, se = os.dup(1), os.dup(2)
    sys.stdout.flush(); sys.stderr.flush()
    os.dup2(fd, 1); os.dup2(fd, 2)
    try:
        t = time.time(); fn(*args); return time.time() - t
    finally:
        sys.stdout.flush(); sys.stderr.flush()
        os.dup2(so, 1); os.dup2(se, 2); os.close(fd); os.close(so); os.close(se)


def job_state(state, kw, logf):
    """Register one slice in one state with run_reg() of the state's script; kw holds its arguments (file paths).
    The output of the registration goes to logf. Returns the run time in seconds."""
    m = _script(state)
    if state == 0:
        return _with_log(logf, m.run_reg, kw["POSTTRAFO"], kw["OUT"], kw["fixed_n"], kw["move_n"])
    return _with_log(logf, m.run_reg, kw["PRETRAFO"], kw["POSTTRAFO"], kw["BL0_N"], kw["BL2_N"], kw["FIXED_N"],
                     kw["CMPFIL_N"], kw["MOVE_N"], kw["OUT"])


def job_channels(trafo, fixed_img, moves, outs, logf):
    """Apply the state-3 transform of one slice to its channel images (moves -> outs) on the grid of fixed_img
    (linear interpolation, value 1 outside the image). Returns the run time in seconds."""
    def run():
        """Warp each channel image with the transform and write it; an existing output file is refused."""
        import ants, nibabel as nib, numpy as np
        sys.path.insert(0, REG)
        from myapply3 import myapply
        ref = nib.load(fixed_img).get_fdata(dtype=np.float32)
        R = ants.from_numpy(ref, spacing=(1., 1.))
        for mv, out in zip(moves, outs):
            w = myapply(fixed=R, moving=ants.from_numpy(nib.load(mv).get_fdata(), spacing=(1, 1)),
                        transformlist=[trafo], interpolator="linear", defaultvalue=1)
            ants.image_write(w, new_file(out))
    return _with_log(logf, run)


def bl_mid_auto(mid, cmp):
    """Backlit marmoset used for the published registration (read from the published state-0 log)."""
    for f in sorted(glob.glob(f"{DATA}{mid}/out/{cmp}/0/log_ish2blstate0/*.out"))[:3]:
        m = re.search(r"fixed_n: \S*/data/+(\w+)/out/01_backlit", open(f, errors="ignore").read())
        if m:
            return m.group(1)
    return mid


def save_filterd(odir_im, odir_fil, code_state):
    """save_filterd_niis() of the notebook, without the plots.
    Stacks the registered slices of odir_im, smooths the stack with a Gaussian (sigma in pixels: 3, 3 in the plane and
    7, 5 or 3 across slices, depending on code_state; value 1 outside the stack), averages it with its mirror image
    along axis 1 and writes one 2D NIfTI per slice to odir_fil. The next state reads these files (CMPFIL_N)."""
    import numpy as np, nibabel as nib, skimage.filters
    fs = sorted(glob.glob(odir_im + "img_*.nii.gz"))
    for z, f in enumerate(fs):
        d = nib.load(f)
        if z == 0:
            vol = np.zeros([d.shape[0], d.shape[1], len(fs)])
        vol[..., z] = d.get_fdata(dtype=np.float32)
    sig = [3, 3, 7] if code_state < 2 else ([3, 3, 5] if code_state < 5 else [3, 3, 3])
    vs = skimage.filters.gaussian(vol, sig, mode="constant", cval=1)
    vs = (vs + np.flip(vs, axis=1)) / 2.0
    for x, f in enumerate(fs):
        ni = nib.Nifti1Image(vs[..., x], affine=nib.load(f).affine)
        ni.header.set_xyzt_units(2); ni.header["dim"][0] = 2; ni.header["sform_code"] = 1; ni.header["pixdim"][4:] = 0
        nib.save(ni, new_file(odir_fil + os.path.basename(f)))


def create_stack(odir_im, out_path, pattern="img_*.nii.gz", rgb=False):
    """create_stack() / create_rgb_stack() from the notebooks.
    Writes the slices of odir_im as one 3D NIfTI (out_path) with axis 1 = slice axis: uint8 (values x 255), or the
    RGB values with rgb=True. Affine diag(-25, -100, -25), pixdim 25, 100, 25 (x, slice axis, z)."""
    import numpy as np, nibabel as nib
    fs = sorted(glob.glob(odir_im + pattern))
    for z, f in enumerate(fs):
        t = nib.load(f)
        d = np.asanyarray(t.dataobj) if rgb else (t.get_fdata() * 255).astype(np.uint8)
        if z == 0:
            vol = np.zeros((d.shape[0], d.shape[1], len(fs)), dtype=d.dtype)
        vol[:, :, z] = d
    # (rows, columns, slices) -> (columns, slices, rows)
    vol = np.transpose(vol, (1, 2, 0))
    ni = nib.Nifti1Image(vol, affine=t.affine)
    ni.affine[0, 0], ni.affine[1, 1], ni.affine[2, 2] = -25, -100, -25
    h = ni.header; h["dim"][0] = 3; h["dim"][3] = len(fs)
    h["dim"][1], h["dim"][2] = (t.shape[0], t.shape[1]) if rgb else (t.shape[1], t.shape[0])
    # pixdim must be positive for RGB too: with (-25,-100,-25) ITK-based viewers (ITK-SNAP, Slicer) divide the
    # sform by the negative spacing, cancel the axis flips, and show the RGB stack mirrored on all three axes.
    h["pixdim"][1:4] = (25, 100, 25)
    h["srow_x"], h["srow_y"], h["srow_z"] = ni.affine[0], ni.affine[1], ni.affine[2]
    h.set_xyzt_units(2)
    nib.save(ni, new_file(out_path))


def build_rgb(odir3):
    """Join the registered imgR_, imgG_ and imgB_ of each state-3 slice into rgb/imgRGB_<X>.nii.gz (uint8 R, G, B per
    pixel, values x 255). Files that exist are kept."""
    import numpy as np, nibabel as nib
    os.makedirs(odir3 + "rgb/", exist_ok=True)
    for f in sorted(glob.glob(odir3 + "img/img_*.nii.gz")):
        out = odir3 + "rgb/" + os.path.basename(f).replace("img_", "imgRGB_")
        if os.path.exists(out):
            continue
        nibo = nib.load(f)
        d8 = np.zeros(nibo.shape, dtype=np.dtype([("R", "u1"), ("G", "u1"), ("B", "u1")]))
        for il in ("imgR", "imgG", "imgB"):
            d8[il.replace("img", "")] = nib.load(f.replace("img_", il + "_")).get_fdata(dtype=np.float32) * 255
        nib.save(nib.Nifti1Image(d8, affine=nibo.affine), new_file(out))


def run_pool(jobs, n, label):
    """Run jobs = [(name, function, arguments)] in n processes and print one progress line per finished job.
    Exits with the list of failed jobs if any job raised an error."""
    t0, done, fails = time.time(), 0, []
    with ProcessPoolExecutor(max_workers=n) as ex:
        futs = {ex.submit(fn, *args): name for name, fn, args in jobs}
        for fu in as_completed(futs):
            done += 1
            try:
                dt = fu.result()
                msg = f"{dt:.0f} s"
            except Exception as e:
                fails.append(futs[fu]); msg = f"FAILED {e!r}"[:200]
            print(f"[{label}] {done}/{len(jobs)} {futs[fu]} {msg}  (elapsed {time.time() - t0:.0f} s)", flush=True)
    if fails:
        sys.exit(f"[{label}] {len(fails)} slices failed: {fails}. Fix and rerun with --resume.")


def cmd_register(a):
    """register: run the chosen states for one compartment, the slices of a state in parallel. After a complete state
    filterd/ and a stack in out/stacks/ are written; with --channels also the R, G, B and RGB images of state 3."""
    root = check_root(a.root)
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(a.threads)
    os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
    states = [int(s) for s in a.states.split(",") if s != ""]
    if any(s not in SCRIPTS for s in states):
        sys.exit("--states takes folder names 0, 1, 3 (e.g. 0  or  0,1  or  0,1,3  or  3)")
    inp = f"{root}{a.mid}/{a.cmp}/"
    if not os.path.exists(inp + "RERUN_INPUT.json"):
        sys.exit(f"no prepared input {inp} (run: prepare --mid {a.mid} --cmp {a.cmp})")
    # fixed images: the filtered backlit slices (state 10) of the backlit marmoset
    blmid = bl_mid_auto(a.mid, a.cmp) if a.bl_mid == "auto" else a.bl_mid
    bl_f = sorted(glob.glob(f"{DATA}{blmid}/out/01_backlit/10/filterd/img_*.nii.gz"))
    cmp_f = sorted(glob.glob(inp + "img_*.nii.gz"))
    if not bl_f:
        sys.exit(f"no filtered backlit in {DATA}{blmid}/out/01_backlit/10/filterd/")
    print(f"{a.mid}/{a.cmp}: {len(cmp_f)} slices, fixed = {blmid} backlit ({len(bl_f)} slices), states {states}, "
          f"{a.jobs} jobs x {a.threads} threads")
    # backlit slice for gene slice z; if the two stacks differ in length the slice index is scaled (rounded up)
    fixed_of = lambda z: bl_f[math.ceil(len(bl_f) / len(cmp_f) * z)] if len(bl_f) != len(cmp_f) else bl_f[z]
    out = f"{root}{a.mid}/out/{a.cmp}/"
    stacks = f"{root}{a.mid}/out/stacks/"
    os.makedirs(stacks, exist_ok=True)
    zs = range(len(cmp_f)) if not a.slices else [int(z) for z in a.slices.split(",")]

    for st in states:
        od = f"{out}{st}/"
        if os.path.exists(od) and not a.resume:
            sys.exit(f"refused: {od} exists. Use --resume to fill in missing slices only.")
        for sub in ("img", "trafo", "filterd", "log"):
            os.makedirs(od + sub, exist_ok=True)
        json.dump(dict(started=datetime.now().isoformat(timespec="seconds"), state=st, code_state=CODE_STATE[st],
                       script=SCRIPTS[st], input=inp, fixed_backlit_mid=blmid, threads=a.threads, jobs=a.jobs,
                       argv=sys.argv), open(f"{od}log/RUN_{datetime.now():%Y%m%d_%H%M%S}.json", "w"), indent=1)
        # states 1 and 3 start from the images, transforms and filtered images of the previous state
        if st in PREV:
            pd_ = f"{out}{PREV[st]}/"
            prev_img = sorted(glob.glob(pd_ + "img/img_*.nii.gz"))
            prev_fil = sorted(glob.glob(pd_ + "filterd/img_*.nii.gz"))
            if len(prev_img) != len(cmp_f) or len(prev_fil) != len(cmp_f):
                sys.exit(f"state {st} needs a complete state {PREV[st]} in {pd_} "
                         f"({len(prev_img)} img, {len(prev_fil)} filterd, need {len(cmp_f)})")
        jobs = []
        for z in zs:
            FNAME = os.path.basename(cmp_f[z])
            OUT, POST = f"{od}img/{FNAME}", f"{od}trafo/trafo_{FNAME[:-7]}"
            if os.path.exists(OUT) or os.path.exists(POST + "Composite.h5"):
                if os.path.exists(OUT) and os.path.exists(POST + "Composite.h5"):
                    continue          # done in an earlier run (--resume)
                if not a.resume:
                    sys.exit(f"refused: partial output for {FNAME} in {od} (one of img/trafo exists). Inspect it.")
                # an interrupted slice: move (never delete) its partial files aside, then run it again
                aside = f"{od}partial_{datetime.now():%Y%m%d_%H%M%S}/"
                os.makedirs(aside, exist_ok=True)
                for p_ in [OUT] + glob.glob(POST + "*"):
                    if os.path.exists(p_):
                        shutil.move(p_, new_file(aside + os.path.basename(p_)))
                print(f"  {FNAME}: interrupted earlier, partial files moved to {aside}")
            if st == 0:
                kw = dict(POSTTRAFO=POST, OUT=OUT, fixed_n=fixed_of(z), move_n=cmp_f[z])
            else:
                # neighbours exactly as align_ish (note: z == 1 also takes z+1)
                BL0 = prev_img[z - 1] if z - 1 > 0 else prev_img[z + 1]
                BL2 = prev_img[z - 1] if z + 1 > len(cmp_f) - 1 else prev_img[z + 1]
                kw = dict(PRETRAFO=f"{pd_}trafo/trafo_{FNAME[:-7]}Composite.h5", POSTTRAFO=POST, BL0_N=BL0,
                          BL2_N=BL2, FIXED_N=fixed_of(z), CMPFIL_N=prev_fil[z], MOVE_N=cmp_f[z], OUT=OUT)
            json.dump(kw, open(f"{od}log/{FNAME}.args.json", "w"), indent=1)
            jobs.append((FNAME, job_state, (st, kw, f"{od}log/{FNAME}.log")))
        print(f"state {st}: {len(jobs)} slices to run -> {od}")
        run_pool(jobs, a.jobs, f"state {st}")
        # after a complete state: filtered images and the stack of the registered slices
        n_img = len(glob.glob(od + "img/img_*.nii.gz"))
        if n_img == len(cmp_f) and not glob.glob(od + "filterd/img_*.nii.gz"):
            save_filterd(od + "img/", od + "filterd/", CODE_STATE[st])
            sp = f"{stacks}{a.cmp}_state{st}_img.nii.gz"
            if not os.path.exists(sp):
                create_stack(od + "img/", sp)
        elif n_img != len(cmp_f):
            print(f"state {st}: {n_img}/{len(cmp_f)} slices done (subset run); filterd/ and stack not made")

    # ---- channels: apply the state-3 transform to imgR/imgG/imgB, then build the RGB slices and the RGB stack
    if a.channels:
        od = f"{out}3/"
        jobs = []
        for z in zs:
            FNAME = os.path.basename(cmp_f[z]); sid = FNAME[4:-7]
            trafo, ref = f"{od}trafo/trafo_img_{sid}Composite.h5", f"{od}img/{FNAME}"
            if not (os.path.exists(trafo) and os.path.exists(ref)):
                sys.exit(f"--channels needs state 3 for {FNAME} in {od}")
            todo = [(f"{inp}{v}_{sid}.nii.gz", f"{od}img/{v}_{sid}.nii.gz") for v in ("imgR", "imgG", "imgB")]
            todo = [t for t in todo if not os.path.exists(t[1])]
            if todo:
                jobs.append((FNAME, job_channels, (trafo, ref, [t[0] for t in todo], [t[1] for t in todo],
                                                   f"{od}log/{FNAME}.channels.log")))
        print(f"channels: {len(jobs)} slices")
        run_pool(jobs, a.jobs, "channels")
        build_rgb(od)
        sp = f"{stacks}{a.cmp}_state3_rgb.nii.gz"
        if len(glob.glob(od + "rgb/imgRGB_*.nii.gz")) == len(cmp_f) and not os.path.exists(sp):
            create_stack(od + "rgb/", sp, "imgRGB_*.nii.gz", rgb=True)
    print("done")


# ----------------------------------------------------------------------------------------------- compare
def cmd_compare(a):
    """compare: compare each registered image of one state with the published image of the same name (maximum
    absolute difference, % of pixels that differ by > 0.01, identical or not). Writes
    compare_with_published_<time>.csv in the state folder and prints the files that are not identical."""
    import numpy as np, nibabel as nib
    root = check_root(a.root)
    rerun = sorted(glob.glob(f"{root}{a.mid}/out/{a.cmp}/{a.state}/img/*.nii.gz"))
    if not rerun:
        print(f"nothing to compare: no images yet in {root}{a.mid}/out/{a.cmp}/{a.state}/img/")
        return
    rows = []
    for f in rerun:
        pub = f"{DATA}{a.mid}/out/{a.cmp}/{a.state}/img/{os.path.basename(f)}"
        r = dict(file=os.path.basename(f), published_exists=os.path.exists(pub))
        if r["published_exists"]:
            x, y = nib.load(f).get_fdata(), nib.load(pub).get_fdata()
            if x.shape == y.shape:
                d = np.abs(x - y)
                r.update(max_absdiff=float(d.max()), pct_px_gt_0p01=float((d > 0.01).mean() * 100),
                         identical=bool(d.max() == 0))
            else:
                r.update(shape_rerun=x.shape, shape_published=y.shape)
        rows.append(r)
    outp = f"{root}{a.mid}/out/{a.cmp}/{a.state}/compare_with_published_{datetime.now():%Y%m%d_%H%M%S}.csv"
    with open(new_file(outp), "w", newline="") as fh:
        w = csv.DictWriter(fh, sorted({k for r in rows for k in r}), restval=""); w.writeheader(); w.writerows(rows)
    same = sum(r.get("identical", False) for r in rows)
    print(f"{len(rows)} files compared, {same} identical to the published output -> {outp}")
    for r in rows:
        if not r.get("identical"):
            print("  ", r)


def main():
    """Parse the command line and run the chosen command (prepare, update, register or compare)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("prepare", "update", "register", "compare"):
        s = sub.add_parser(name)
        s.add_argument("--mid", required=True); s.add_argument("--cmp", required=True)
        s.add_argument("--root", default=ROOT)
        if name in ("prepare", "update"):
            s.add_argument("--fixes", default=None, help="CSV of slice fixes; without it no slice is fixed")
        if name == "update":
            s.add_argument("--slices", required=True, help="slice numbers NNN (0-based, as in the PNG names), comma-separated, or 'all'")
            s.add_argument("--reason", required=True, help="recorded in RERUN_INPUT.json")
        if name == "register":
            s.add_argument("--states", required=True, help="folder names: 0 | 0,1 | 0,1,3 | 1,3 | 3")
            s.add_argument("--channels", action="store_true", help="after state 3: imgR/G/B + rgb/")
            s.add_argument("--bl-mid", default="auto", help="backlit marmoset; auto = as in the published run")
            s.add_argument("--jobs", type=int, default=32); s.add_argument("--threads", type=int, default=4)
            s.add_argument("--resume", action="store_true"); s.add_argument("--slices", default="",
                           help="test only: comma-separated slice positions (0-based)")
        if name == "compare":
            s.add_argument("--state", required=True)
    a = p.parse_args()
    {"prepare": cmd_prepare, "update": cmd_update, "register": cmd_register, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
