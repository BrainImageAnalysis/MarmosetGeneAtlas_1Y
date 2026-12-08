#!/usr/bin/env python
"""Segmentation of registered 2D ISH slices -> 2D probability maps -> subject stack -> BMCR, into a NEW folder tree.

Follows, step by step, how the published maps were made. Nothing existing is ever overwritten.

  infer    50 models (10 families x 5 folds) on out/<cmp>/3/rgb/imgRGB_*.nii.gz  -> models/<family>/<model>/img_<X>
           (published: ISH_reg_pipeline/segs2024/<family>/<model>/<MID>[-_]<cmp>_state{2,3}/)
  average  plain mean of the 50 model outputs                                   -> prob/imgRGB_<X>
           (published: segs2024/0probabilities/<MID>/<cmp>_state3/)
  stack    3D/img_unmasked.nii.gz  (registration/3D/ISH_3D_recon_adult-3D.ipynb, make_sagittal_stacks_seg)
           3D/img.nii.gz           (2D tissue mask, segmentation/postprocessing/mask_segs_using_tissue_from_genestack.ipynb,
                                    the cells that apply 01_backlit_state10.npy)
           3D/subject_map.nii.gz   (= PROCESSED/by_gene_all*/<GENE>/subject_map.nii.gz = out/stacks/<cmp>_state3_map-20250128)
  bmcr     3D/zimg3D_BMCR.nii.gz            (registration/3D/map2BMCR_4segs.py, warp INR/stack; without an INR warp
                                             the backlit's ANTs composite, ants_bl3d.py, e.g. R08_0457)
           3D/zimg3D_BMCR_unmasked.nii.gz   (rescaled to max 255)
           3D/zimg3D_BMCR_beforeclean.nii.gz (template mask, < 0.15 -> 0)
           3D/img3D_BMCR.nii.gz             (= PROCESSED/by_gene_all*/<GENE>/bmcr_map.nii.gz; mask notebook, the cell
                                             that sets values < 0.38 to 0)
  run      infer + average + stack + bmcr
  compare  every stage that exists vs the published file, plus a check of the published 0probabilities against the
           mean of the published model outputs (finds slices that were edited by hand, manual_threshold_segs.ipynb)

Folder layout under --root (default ~/projects_mnt/ISH_reg_pipeline_rerun_noslurm/, the same root as rerun_2d.py):
  <root>/<MID>/out/<cmp>/3/rgb/                 input (written by: rerun_2d.py register --states 3 --channels)
  <root>/<MID>/out_seg/<cmp>/models|prob|3D/    outputs for that input
  With --input published the input is the published ISH_reg_pipeline_data/<MID>/out/<cmp>/3/rgb/ and the outputs go to
  <root>/<MID>/out_seg_frompublished/<cmp>/ (used to validate this script against the published maps).

Usage:  python rerun_seg.py <command> --mid <MID> --cmp <cmp> [--root <root>] [--input rerun|published]
          infer, run:   [--families all|<family>,<family>] [--seed 0] [--device cuda] [--resume]
          average:      [--resume]
          bmcr, run:    [--warp INR/stack/warp_g.tar.gz] [--mid-backlit auto|<MID>]

Needs torch, monai (1.3.2 tested), torchvision (0.21.0 with torch 2.6), einops (for SwinUNETR), nibabel, scikit-image.
Paths can be changed with SHIMO_DATA, SHIMO_SEGS, SHIMO_INR, SHIMO_REPO, SHIMO_RERUN_ROOT (see the constants below).
"""
import argparse, csv, glob, json, math, os, sys, time
from datetime import datetime

MNT = os.environ.get("SHIMO_MNT", os.path.expanduser("~/projects_mnt/"))   # folder that holds the data folders (ends with "/")
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("SHIMO_DATA", MNT + "ISH_reg_pipeline_data/")
SEGS = os.environ.get("SHIMO_SEGS", MNT + "ISH_reg_pipeline_segs2024/")           # published per-model outputs
INR = os.environ.get("SHIMO_INR", MNT + "skibbe_database/ISH/")                    # <MID>/INR/stack/warp_g.tar.gz
TEMPLATE = os.environ.get("SHIMO_TEMPLATE", MNT + "skibbe_database/template/STPT/new_ref_bl.nii")
REPO = os.environ.get("SHIMO_REPO", os.path.normpath(os.path.join(HERE, "..", "..")) + "/")
ROOT = os.environ.get("SHIMO_RERUN_ROOT", MNT + "ISH_reg_pipeline_rerun_noslurm/")
REF_AVG = os.environ.get("SHIMO_REF_AVG", REPO + "gene_avg_sym_2024_resliced.nii.gz")  # a copy of the file in ref/ of the pipeline folder
# <MID>/01_backlit_state10.npy: boolean volume on the grid of img_unmasked; its True voxels are set to 0 in img.nii.gz
TISSUE_MASKS = DATA + "2d_reg_tissue_masks/"
# folders that --root must not overlap
PROTECTED = [DATA, SEGS, MNT + "PROCESSED/", MNT + "ISH_reg_pipeline_raw/", MNT + "shimogori_adult_pngs/"]
NO_OWN_BACKLIT = ("R00_0329", "R08_0383", "R08_0384", "R08_0390")   # use R08_0451's warp and tissue mask
# folders of the trained model files (checkpoints)
CL = REPO + "segmentation/contrastive_learning/OUTPUTS/models/"
RUNS = REPO + "segmentation/runs/"

# family -> (kind, folder holding the checkpoints, checkpoint filename pattern, the 5 model ids, sigmoids applied)
# The model ids are the published folder names in segs2024/<family>/.
FAMILIES = {
    "contrastive_nopretrain": ("contrastive", CL + "202406_nopretrain/", "{id}_maxepochs*_best_statedict.pt",
        ["20240612_nopretrain_index2", "20240613_nopretrain_index4", "20240614_nopretrain_index3",
         "20240618_nopretrain_index0", "20240618_nopretrain_index1"], 1),
    "contrastive_nopretrain_reweighted": ("contrastive", CL + "20240617_nopretrain_reweighted1/", "{id}_maxepochs*_best_statedict.pt",
        ["20240617_nopretrain_index0", "20240617_nopretrain_index1", "20240617_nopretrain_index2",
         "20240618_nopretrain_index3", "20240618_nopretrain_index4"], 1),
    "contrastive_nopretrain_reweighted2": ("contrastive", CL + "20240617_nopretrain_reweighted2/", "{id}_maxepochs*_best_statedict.pt",
        [f"20240617_nopretrain_index{i}" for i in range(5)], 2),      # this family was saved with a second sigmoid
    "contrastive_wpretrain": ("contrastive", CL + "202406_wpretrain/", "{id}_maxepochs*_best_statedict.pt",
        ["20240612_wpretrain_index2", "20240613_wpretrain_index3", "20240613_wpretrain_index4",
         "20240614_wpretrain_index0", "20240614_wpretrain_index1"], 1),
    "contrastive_wpretrain_reweighted": ("contrastive", CL + "20240617_wpretrain_reweighted1/", "{id}_maxepochs*_best_statedict.pt",
        [f"20240617_wpretrain_index{i}" for i in range(5)], 1),
    "contrastive_wpretrain_reweighted2": ("contrastive", CL + "20240617_wpretrain_reweighted2/", "{id}_maxepochs*_best_statedict.pt",
        [f"20240617_wpretrain_index{i}" for i in range(5)], 1),
    "unet2d": ("unet2d", RUNS + "20231110_unet2d_wtransforms_300epochs_slurmed_5fold/", "*/{id}_slurmed_bestmodel.pth",
        [f"20231110_unet2d_diceloss_epochs_300_fold_{i}" for i in range(5)], 1),
    "unet3d": ("unet3d", RUNS + "20231116_unet3d_wtransforms_slurmed_onministack_5fold/", "*/{id}_slurmed_bestmodel.pth",
        ["20231115_unet3d_diceloss_epochs_300_fold_0", "20231115_unet3d_diceloss_epochs_300_fold_1",
         "20231116_unet3d_diceloss_epochs_300_fold_2", "20231116_unet3d_diceloss_epochs_300_fold_3",
         "20231117_unet3d_diceloss_epochs_300_fold_4"], 1),
    "202311_swinunetr2d": ("swin2d", RUNS + "20231113_swinunetr2d_nohm_slurmed_5fold/", "*/{id}_slurmed_bestmodel.pth",
        ["20231113_swinunetr_2d_diceloss_epochs_300_fold_0", "20231113_swinunetr_2d_diceloss_epochs_300_fold_1",
         "20231113_swinunetr_2d_diceloss_epochs_300_fold_2", "20231114_swinunetr_2d_diceloss_epochs_300_fold_3",
         "20231114_swinunetr_2d_diceloss_epochs_300_fold_4"], 1),
    "charunet": ("charunet", RUNS + "20230816_charunet_3ch_epochs_1000/", "*/{id}_bestmodel.pth",
        ["20230816_charunet_3d_diceloss_epochs_800_fold_0", "20230816_charunet_3d_diceloss_epochs_800_fold_1",
         "20230817_charunet_3d_diceloss_epochs_800_fold_2", "20230817_charunet_3d_diceloss_epochs_800_fold_3",
         "20230817_charunet_3d_diceloss_epochs_800_fold_4"], 1),
}
RANDOM_FAMILIES = ("unet2d", "unet3d", "charunet")   # random ColorJitter/GaussianBlur at inference


# ----------------------------------------------------------------------------------------------- safety, paths
def _real(p):
    """Path with symbolic links resolved, ending with '/'."""
    return os.path.realpath(p).rstrip("/") + "/"


def check_root(root):
    """Exit if --root lies inside, or contains, one of the PROTECTED folders. Returns the resolved root."""
    r = _real(root)
    for p in PROTECTED:
        if os.path.exists(p) and (r.startswith(_real(p)) or _real(p).startswith(r)):
            sys.exit(f"refused: --root {root} overlaps {p}. Use a separate folder.")
    return r


def new_file(path):
    """Refuse to write over an existing file."""
    if os.path.lexists(path):
        raise FileExistsError(f"refused to overwrite {path}")
    return path


def dirs(a):
    """(folder of the input RGB slices, output folder) for the chosen --input:
    rerun      <root>/<MID>/out/<cmp>/3/rgb/         -> <root>/<MID>/out_seg/<cmp>/
    published  DATA/<MID>/out/<cmp>/3/rgb/           -> <root>/<MID>/out_seg_frompublished/<cmp>/"""
    root = check_root(a.root)
    if a.input == "published":
        rgb, tag = f"{DATA}{a.mid}/out/{a.cmp}/3/rgb/", "out_seg_frompublished"
    else:
        rgb, tag = f"{root}{a.mid}/out/{a.cmp}/3/rgb/", "out_seg"
    out = f"{root}{a.mid}/{tag}/{a.cmp}/"
    return rgb, out


def input_files(rgb):
    """Sorted imgRGB_*.nii.gz files of the input folder; exits if there are none."""
    fs = sorted(glob.glob(rgb + "imgRGB_*.nii.gz"))
    if not fs:
        sys.exit(f"no input: {rgb}imgRGB_*.nii.gz (run rerun_2d.py register --states 3 --channels first)")
    return fs


def sid(f):
    """Slice id of a file name: 'imgRGB_10004.nii.gz' -> '10004'."""
    return os.path.basename(f).split("_")[-1][:-7]


def trafo_mid(mid):
    """Marmoset whose warp is used: R08_0451 for the marmosets in NO_OWN_BACKLIT, else mid itself."""
    return "R08_0451" if mid in NO_OWN_BACKLIT else mid


def write_run_json(od, **kw):
    """Write RUN_<time>.json in od: time, command line, library versions and the keyword arguments."""
    import torch, numpy, nibabel
    v = dict(torch=torch.__version__, numpy=numpy.__version__, nibabel=nibabel.__version__)
    for m in ("monai", "torchvision", "skimage"):
        try:
            v[m] = __import__(m).__version__
        except Exception:
            v[m] = None
    json.dump(dict(time=datetime.now().isoformat(timespec="seconds"), argv=sys.argv, versions=v, **kw),
              open(new_file(f"{od}RUN_{datetime.now():%Y%m%d_%H%M%S}.json"), "w"), indent=1)


# ----------------------------------------------------------------------------------------------- models
def build_model(kind):
    """Network of one model kind, built as in the training code:
    contrastive  2D encoder-decoder; returns (bottleneck features, sigmoid output)
    charunet     custom 3D U-Net
    unet2d, unet3d  MONAI UNet;  swin2d  MONAI SwinUNETR"""
    import torch.nn as nn, torch
    if kind == "contrastive":   # segmentation/contrastive_learning/INFERENCE/inference_contrastive.py
        def cbr(i, o):
            """Conv 3x3 + BatchNorm + LeakyReLU."""
            return nn.Sequential(nn.Conv2d(i, o, 3, 1, padding="same", bias=True), nn.BatchNorm2d(o), nn.LeakyReLU())

        def cbr_t(i, o):
            """Transposed conv 2x2 with stride 2 + BatchNorm + LeakyReLU."""
            return nn.Sequential(nn.ConvTranspose2d(i, o, 2, 2, bias=True), nn.BatchNorm2d(o), nn.LeakyReLU())

        class Enc(nn.Module):
            """Encoder: two conv blocks, each followed by 2x2 max pooling, then the bottleneck block."""
            def __init__(s, f=16):
                super().__init__()
                s.conv_down1, s.maxpool1 = cbr(3, f), nn.MaxPool2d(2, 2)
                s.conv_down2, s.maxpool2 = cbr(f, f * 2), nn.MaxPool2d(2, 2)
                s.bottleneck = cbr(f * 2, f * 4)

            def forward(s, x):
                return s.bottleneck(s.maxpool2(s.conv_down2(s.maxpool1(s.conv_down1(x)))))

        class Dec(nn.Module):
            """Decoder: two upsampling stages (no skip connections), a 1x1 conv and a sigmoid."""
            def __init__(s, f=16):
                super().__init__()
                s.convT2, s.conv_up2 = cbr_t(f * 4, f * 2), cbr(f * 2, f * 2)
                s.convT1, s.conv_up1 = cbr_t(f * 2, f), cbr(f, f)
                s.final_layer = nn.Conv2d(f, 1, kernel_size=1)

            def forward(s, b):
                return torch.sigmoid(s.final_layer(s.conv_up1(s.convT1(s.conv_up2(s.convT2(b))))))

        class SegModel(nn.Module):
            """Encoder + decoder; forward returns (bottleneck features, segmentation probability)."""
            def __init__(s):
                super().__init__()
                s.encoder, s.decoder = Enc(), Dec()

            def forward(s, x):
                b = s.encoder(x)
                return b, s.decoder(b)
        return SegModel()
    if kind == "charunet":     # segmentation/flexunet2_akacharunet_inference_dict.ipynb (convbnrelu_im_333, convbnrelu_im_133, charUNet)
        def c333(i, o):
            """Conv3d 3x3x3 without padding along z + BatchNorm + ReLU."""
            return nn.Sequential(nn.Conv3d(i, o, (3, 3, 3), (1, 1, 1), padding=(0, 1, 1)), nn.BatchNorm3d(o), nn.ReLU(inplace=True))

        def c133(i, o):
            """Conv3d 1x3x3 + BatchNorm + ReLU."""
            return nn.Sequential(nn.Conv3d(i, o, (1, 3, 3), (1, 1, 1), padding="same"), nn.BatchNorm3d(o), nn.ReLU(inplace=True))

        class charUNet(nn.Module):
            """3D U-Net with skip connections. The first block is 3x3x3 without padding along z (3 slices -> 1), all other
            blocks are 1x3x3. Input (N, i, 3, H, W), output (N, o, 1, H, W)."""
            def __init__(s, i=3, o=3, f=16):
                super().__init__()
                s.maxpool = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=2)
                s.conv_down1, s.conv_down2 = c333(i, f), c133(f, f * 2)
                s.conv_down3, s.conv_down4 = c133(f * 2, f * 4), c133(f * 4, f * 8)
                s.bottleneck = c133(f * 8, f * 16)
                T = lambda a, b: nn.ConvTranspose3d(a, b, kernel_size=(1, 2, 2), stride=(1, 2, 2))
                s.convT4, s.conv_up4 = T(f * 16, f * 8), c133(f * 16, f * 8)
                s.convT3, s.conv_up3 = T(f * 8, f * 4), c133(f * 8, f * 4)
                s.convT2, s.conv_up2 = T(f * 4, f * 2), c133(f * 4, f * 2)
                s.convT1, s.conv_up1 = T(f * 2, f), c133(f * 2, f)
                s.final_layer = c133(f, o)

            def forward(s, x):
                e1 = s.conv_down1(x); e2 = s.conv_down2(s.maxpool(e1)); e3 = s.conv_down3(s.maxpool(e2))
                e4 = s.conv_down4(s.maxpool(e3)); b = s.bottleneck(s.maxpool(e4))
                d4 = s.conv_up4(torch.cat([s.convT4(b), e4], 1)); d3 = s.conv_up3(torch.cat([s.convT3(d4), e3], 1))
                d2 = s.conv_up2(torch.cat([s.convT2(d3), e2], 1)); d1 = s.conv_up1(torch.cat([s.convT1(d2), e1], 1))
                return s.final_layer(d1)
        return charUNet()
    import monai
    if kind == "unet2d":
        return monai.networks.nets.UNet(spatial_dims=2, in_channels=3, out_channels=1, kernel_size=3, up_kernel_size=3,
                                        channels=(16, 32, 64), strides=(2, 2), num_res_units=2)
    if kind == "unet3d":
        return monai.networks.nets.UNet(spatial_dims=3, in_channels=3, out_channels=1, kernel_size=3, up_kernel_size=3,
                                        channels=(16, 32, 64), strides=(2, 2), num_res_units=2)
    if kind == "swin2d":
        return monai.networks.nets.SwinUNETR(img_size=(512, 512), in_channels=3, out_channels=1, spatial_dims=2)
    raise ValueError(kind)


def load_models(family, device):
    """Load the five checkpoints of a family -> {model id: (model on device, checkpoint path)}.
    Exits unless exactly one file matches each model id."""
    import torch
    kind, d, pat, ids, _ = FAMILIES[family]
    models = {}
    for mid_ in ids:
        f = glob.glob(d + pat.format(id=mid_))
        if len(f) != 1:
            sys.exit(f"{family}/{mid_}: expected 1 checkpoint for {d}{pat.format(id=mid_)}, found {len(f)}")
        ck = torch.load(f[0], map_location="cpu")
        m = build_model(kind)
        m.load_state_dict(ck["model_state_dict"] if kind == "contrastive" else ck)
        # NO m.eval(): the published runs did not call it, so BatchNorm uses the statistics of each input (this matters
        # for the contrastive models and charUNet; MONAI UNet/SwinUNETR use instance/layer norm and are unaffected).
        models[mid_] = (m.to(device), f[0])
    return models


# ----------------------------------------------------------------------------------------------- preprocessing
def load_stack_float(fs):
    """load_stack_nolabels(): (n, H, W, 3) float32 in [0, 1]."""
    import numpy as np, nibabel as nib
    from numpy.lib import recfunctions as rfn
    out = None
    for i, f in enumerate(fs):
        im = rfn.structured_to_unstructured(np.asanyarray(nib.load(f).dataobj)).astype("float32") / 255.
        if out is None:
            out = np.zeros((len(fs),) + im.shape, dtype="float32")
        out[i] = im
    return out


def histogram_matching(st, ministack_size=7):
    """histogram_matching() of the inference notebooks. For the first 3 slices `this` stays 3, so slices 0, 1 and 2
    all receive the matched image of slice 3 (as in the published outputs)."""
    import numpy as np, torch
    from skimage.exposure import match_histograms
    import torchvision.transforms as T
    tt = T.ToTensor()
    buf, counter, matched = math.floor(ministack_size / 2), 0, np.copy(st)
    for idx in range(st.shape[0]):
        start = 0 if idx - buf < 0 else idx - buf
        if start + ministack_size > st.shape[0]:
            counter += 1; this = buf + counter; start = st.shape[0] - ministack_size
        else:
            this = buf
        ms = st[start:start + ministack_size]
        matched[idx] = match_histograms(ms[this], np.median(ms, axis=0), channel_axis=-1)
    out = torch.zeros((matched.shape[0], matched.shape[-1], matched.shape[1], matched.shape[2]))
    for i in range(matched.shape[0]):
        out[i] = tt(matched[i])
    return out


def augm():
    """Random augmentation applied at inference to unet2d, unet3d and charunet: ColorJitter (p = 0.8), then
    GaussianBlur."""
    import torchvision.transforms as T
    return T.Compose([T.RandomApply([T.ColorJitter(brightness=0.2, contrast=0.3, saturation=0.2, hue=0.1)], p=0.8),
                      T.GaussianBlur(kernel_size=3)])


def ministacks(kind, st):
    """make_ministacks_nolabels() of each notebook (st: (n, 3, H, W) torch). One random augmentation per slice,
    shared by the 5 folds, as in the published run."""
    import torch
    A, n, out = augm(), st.shape[0], []
    for i in range(n):
        if kind == "unet2d":                 # zin_size = 1 -> (3, H, W)
            sub = st[-1:] if i + 1 > n else st[i:i + 1]
            out.append(torch.squeeze(A(sub), dim=0))
        elif kind == "unet3d":               # zin_size = 8 -> (3, H, W, 8); the slice itself is at index 4
            if i + 8 > n:
                sub = st[-8:]
            elif i - 4 < 0:
                sub = st[:8]
            else:
                sub = st[i - 4:i + 4]
            out.append(torch.permute(A(sub), (1, 2, 3, 0)))
        elif kind == "charunet":             # zin_size = 3 -> (3, 3, H, W) [C, Z, H, W]
            if i + 3 > n:
                sub = torch.stack([st[min(i + j, n - 1)] for j in range(3)])
            else:
                sub = st[i:i + 3]
            out.append(torch.permute(A(sub), (1, 0, 2, 3)))
    return out


def seed_for(seed, family, mid, cmp):
    """Seed (below 2**31) derived from --seed and from the family, marmoset and compartment names."""
    import zlib
    return (seed * 1000003 + zlib.crc32(f"{family}|{mid}|{cmp}".encode())) % (2 ** 31)


# ----------------------------------------------------------------------------------------------- infer
def cmd_infer(a):
    """infer: run the five models of each chosen family on every RGB slice. Writes one image per model and slice
    (float32, values 0..1) to models/<family>/<model>/img_<X>.nii.gz and a RUN_<time>.json per family."""
    import numpy as np, nibabel as nib, torch
    from numpy.lib import recfunctions as rfn
    from monai.inferers import sliding_window_inference
    from monai.utils import set_determinism
    import torchvision.transforms as T
    rgb, out = dirs(a)
    fs = input_files(rgb)
    fams = list(FAMILIES) if a.families == "all" else a.families.split(",")
    bad = [f for f in fams if f not in FAMILIES]
    if bad:
        sys.exit(f"unknown families {bad}; choose from {list(FAMILIES)}")
    dev = torch.device(a.device)
    print(f"{a.mid}/{a.cmp}: {len(fs)} slices from {rgb} -> {out}models/  ({len(fams)} families, device {dev})")
    tt = T.ToTensor()
    for fam in fams:
        kind, _, _, ids, nsig = FAMILIES[fam]
        fd = f"{out}models/{fam}/"
        if os.path.exists(fd) and not a.resume:
            sys.exit(f"refused: {fd} exists. Use --resume to fill in missing slices only.")
        todo = [f for f in fs if any(not os.path.exists(f"{fd}{m}/img_{sid(f)}.nii.gz") for m in ids)]
        if not todo:
            print(f"  {fam}: complete"); continue
        for m in ids:
            os.makedirs(fd + m, exist_ok=True)
        s = seed_for(a.seed, fam, a.mid, a.cmp)
        set_determinism(seed=s); torch.manual_seed(s)
        models = load_models(fam, dev)
        write_run_json(fd, family=fam, input=rgb, n_slices=len(fs), seed=s, device=str(dev),
                       checkpoints={k: v[1] for k, v in models.items()})
        t0 = time.time()
        if kind in ("unet2d", "unet3d", "charunet"):
            # whole stack: histogram matching + one random augmentation per slice (same RNG order every run)
            stack_in = ministacks(kind, histogram_matching(load_stack_float(fs)))
        with torch.no_grad():
            for t, f in enumerate(fs):
                need = [m for m in ids if not os.path.exists(f"{fd}{m}/img_{sid(f)}.nii.gz")]
                if not need:
                    continue
                nibo = nib.load(f)
                # input of the models: the RGB slice itself, or its ministack (see ministacks)
                if kind in ("contrastive", "swin2d"):
                    im = tt(rfn.structured_to_unstructured(np.asanyarray(nibo.dataobj)))[None].to(dev)
                elif kind == "charunet":
                    im = stack_in[0 if t == 0 else t - 1][None].to(dev)   # ministack t-1 (= slices t-1, t, t+1), as in the published run
                else:
                    im = stack_in[t][None].to(dev)
                # output of each model -> probability image (H, W) of this slice
                for m in need:
                    model = models[m][0]
                    if kind == "contrastive":   # whole image, no sliding window; output is 4 px smaller when H, W are not multiples of 4
                        p = model(im)[1]
                        for _ in range(nsig - 1):
                            p = torch.sigmoid(p)
                        p = p[0, 0]
                    elif kind == "unet2d" or kind == "swin2d":
                        p = torch.sigmoid(sliding_window_inference(im, roi_size=(128, 128), sw_batch_size=1, predictor=model))[0, 0]
                    elif kind == "unet3d":
                        p = torch.sigmoid(sliding_window_inference(im, roi_size=(128, 128, 8), sw_batch_size=1, predictor=model))[0, 0, :, :, 4]
                    elif kind == "charunet":
                        p = 1. - torch.sigmoid(sliding_window_inference(im, roi_size=(3, 128, 128), sw_batch_size=1, predictor=model))[0, 0, 0]
                    nib.save(nib.Nifti1Image(p.cpu().numpy().astype(np.float32), nibo.affine),
                             new_file(f"{fd}{m}/img_{sid(f)}.nii.gz"))
        print(f"  {fam}: {len(todo)} slices x {len(ids)} models in {time.time() - t0:.0f} s")
        del models
        torch.cuda.empty_cache()


# ----------------------------------------------------------------------------------------------- average
def pad_to(a, shape):
    """Contrastive outputs are smaller (pooling floors H, W to multiples of 4). The published mean has them zero-padded
    with the larger part of the gap at the top/left (verified for a gap of 3 px: offset 2)."""
    import numpy as np
    if a.shape == tuple(shape):
        return a
    dh, dw = shape[0] - a.shape[0], shape[1] - a.shape[1]
    o = np.zeros(shape, np.float32)
    oh, ow = dh - dh // 2, dw - dw // 2
    o[oh:oh + a.shape[0], ow:ow + a.shape[1]] = a
    return o


def cmd_average(a):
    """average: mean of the 50 model outputs of each slice (smaller contrastive outputs are zero-padded, see pad_to)
    -> prob/imgRGB_<X>.nii.gz (float32)."""
    import numpy as np, nibabel as nib
    rgb, out = dirs(a)
    fs = input_files(rgb)
    od = f"{out}prob/"
    if os.path.exists(od) and not a.resume:
        sys.exit(f"refused: {od} exists. Use --resume to fill in missing slices only.")
    os.makedirs(od, exist_ok=True)
    mp = [f"{out}models/{fam}/{m}/" for fam, v in FAMILIES.items() for m in v[3]]
    missing = [p for p in mp if not os.path.isdir(p)]
    if missing:
        sys.exit(f"average needs all 50 model outputs; missing {len(missing)}, e.g. {missing[0]} (run infer)")
    n = 0
    for f in fs:
        o = f"{od}imgRGB_{sid(f)}.nii.gz"
        if os.path.exists(o):
            continue
        ref = nib.load(f)
        parts = [nib.load(f"{p}img_{sid(f)}.nii.gz").get_fdata(dtype=np.float32) for p in mp]
        mean = np.mean([pad_to(x, ref.shape) for x in parts], axis=0).astype(np.float32)
        nib.save(nib.Nifti1Image(mean, ref.affine), new_file(o)); n += 1
    print(f"average: {n} slices -> {od}")


# ----------------------------------------------------------------------------------------------- stack
def save_uint8_like(arr, path, affine, header=None):
    """Save a float volume the way the notebooks do (nibabel picks the uint8 scaling)."""
    import numpy as np, nibabel as nib
    ni = nib.Nifti1Image(arr, affine, header)
    ni.set_data_dtype(np.uint8)
    nib.save(ni, new_file(path))


def cmd_stack(a):
    """stack: build the subject-space volumes from prob/ and write them to 3D/: img_unmasked.nii.gz, img.nii.gz
    (tissue-masked; only if a 2D tissue mask with the shape of the stack exists) and subject_map.nii.gz."""
    import numpy as np, nibabel as nib
    rgb, out = dirs(a)
    fs = sorted(glob.glob(f"{out}prob/imgRGB_*.nii.gz"))
    if len(fs) != len(input_files(rgb)):
        sys.exit(f"stack needs a complete {out}prob/ ({len(fs)} of {len(input_files(rgb))} slices; run average)")
    od = f"{out}3D/"; os.makedirs(od, exist_ok=True)
    P = [nib.load(f).get_fdata(dtype=np.float32) for f in fs]
    n, zm = len(P), 20
    # 1. img_unmasked: ISH_3D_recon_adult-3D.ipynb, make_sagittal_stacks_seg (reversed order, rot90 k=3, 20 copied
    # slices each end). Shape (W, n + 40, H), axis 1 = section axis; uint8 with scl_slope 1/255 (reads as 0..1).
    v = np.zeros([P[0].shape[1], n + 2 * zm, P[0].shape[0]], dtype=np.uint8)
    for fi, t in enumerate(P):
        t = np.clip(t, 0, 1)
        v[:, n - fi - 1 + zm, :] = np.rot90(t * 255, k=3)
    v[:, :zm, :] = v[:, zm, None, :]
    v[:, zm + n:, :] = v[:, zm + n - 1, None, :]
    mat = np.identity(4); mat[1, 1] = 0.216; mat[0, 0] = mat[2, 2] = 1 / 24.092
    ni = nib.Nifti1Image(v, affine=mat)
    ni.header["cal_min"], ni.header["cal_max"], ni.header["scl_slope"], ni.header["scl_inter"] = 0, 1, 1 / 255.0, 0
    nib.save(ni, new_file(od + "img_unmasked.nii.gz"))
    # 2. img: 2D tissue mask (mask_segs_using_tissue_from_genestack.ipynb, the cells that apply 01_backlit_state10.npy)
    # R08_0451's mask only for the marmosets that use R08_0451's backlit; a marmoset with its own backlit but no mask
    # (R08_0457) gets no img.nii.gz rather than another animal's mask. img.nii.gz is not used by bmcr.
    mk_mid = a.mid if os.path.exists(f"{TISSUE_MASKS}{a.mid}/01_backlit_state10.npy") else (
        "R08_0451" if a.mid in NO_OWN_BACKLIT else None)
    mk = np.load(f"{TISSUE_MASKS}{mk_mid}/01_backlit_state10.npy") if mk_mid else np.zeros(0)
    un = nib.load(od + "img_unmasked.nii.gz")
    seg = np.asanyarray(un.dataobj)
    if mk_mid is None:
        print(f"  img.nii.gz NOT made: no 2D tissue mask {TISSUE_MASKS}{a.mid}/ for this marmoset.")
    elif mk.shape != seg.shape:
        print(f"  img.nii.gz NOT made: tissue mask {mk_mid} has shape {mk.shape}, stack {seg.shape} (the mask notebook "
              f"skips the mask for R00_0329). Decide by hand.")
    else:
        sm = np.copy(seg); sm[mk == True] = 0; sm[sm < 0.15] = 0; sm = sm / sm.max()
        nib.save(nib.Nifti1Image(sm, un.affine, un.header), new_file(od + "img.nii.gz"))
    # 3. subject_map: rot90 k=1 per slice, (W, n, H), affine diag(-25, -100, -25), float saved as auto-scaled uint8
    sv = np.stack([np.rot90(t, 1) for t in P], axis=1).astype(np.float32)
    aff = np.diag([-25., -100., -25., 1.])
    save_uint8_like(sv, od + "subject_map.nii.gz", aff)
    print(f"stack: img_unmasked, {'img, ' if mk.shape == seg.shape else ''}subject_map -> {od}  (tissue mask {mk_mid})")


# ----------------------------------------------------------------------------------------------- bmcr
def cmd_bmcr(a):
    """bmcr: map the probability slices to the BMCR template with the INR warp (or, without one, with the ANTs
    composite of the backlit) and write to 3D/: zimg3D_BMCR.nii.gz, zimg3D_BMCR_unmasked.nii.gz,
    zimg3D_BMCR_beforeclean.nii.gz and img3D_BMCR.nii.gz (the BMCR expression map)."""
    import numpy as np, nibabel as nib, torch
    from skimage.morphology import binary_dilation
    rgb, out = dirs(a)
    fs = sorted(glob.glob(f"{out}prob/imgRGB_*.nii.gz"), reverse=True)
    if len(fs) != len(input_files(rgb)):
        sys.exit(f"bmcr needs a complete {out}prob/ (run average)")
    od = f"{out}3D/"; os.makedirs(od, exist_ok=True)
    tm = trafo_mid(a.mid) if a.mid_backlit == "auto" else a.mid_backlit
    ref = nib.load(TEMPLATE); SH, AFF = ref.shape, ref.affine
    import ants_bl3d
    if not ants_bl3d.has_inr(tm, a.warp) and ants_bl3d.has_ants(tm):
        # no INR warp: the backlit was registered to the template with ANTs (R08_0457); see ants_bl3d.py
        warp_f = ants_bl3d.bl3d_dir(tm) + "trafo_01_Composite.h5"
        P = [nib.load(s).get_fdata(dtype=np.float32) for s in sorted(fs)]
        z = (255 * ants_bl3d.ants_to_template(P, tm, TEMPLATE)).astype(np.uint8)
    else:
        warp_f = f"{INR}{tm}/{a.warp}"
        warp = torch.load(warp_f)
        # 1. map2BMCR_4segs.py (the published run used RGB mode and wrote 3 identical channels; this writes one)
        for i, s in enumerate(fs):
            t = torch.tensor(nib.load(s).get_fdata(dtype=np.float32))
            if i == 0:
                v = torch.zeros([t.shape[1], len(fs), t.shape[0]])
            v[:, i, :] = t.rot90(-1)
        w = torch.nn.functional.grid_sample(v[None, None], warp, mode="bilinear", padding_mode="border", align_corners=True)[0, 0]
        # the warp covers the template y slices 93..317; the rest of the template grid stays 0
        pad = torch.zeros(SH); pad[:, 93:318, :] = w
        z = (255 * pad).numpy().astype(np.uint8)
    ni = nib.Nifti1Image(z, affine=AFF); ni.header["cal_min"], ni.header["cal_max"] = 100, 255
    nib.save(ni, new_file(od + "zimg3D_BMCR.nii.gz"))
    def save_u8_slope(arr, path):   # uint8 with scl_slope 1/255 (reads as 0..1), like the published files
        o = nib.Nifti1Image(arr, AFF, ni.header)
        o.header["scl_slope"], o.header["scl_inter"] = 1 / 255.0, 0
        nib.save(o, new_file(path))
    # 2. rescale to max 255
    u = np.round(z.astype(np.float64) * 255 / z.max()).astype(np.uint8)
    save_u8_slope(u, od + "zimg3D_BMCR_unmasked.nii.gz")
    # 3. template mask (binary_dilation(gene_avg_sym_2024_resliced < 200)) and < 0.15 -> 0
    ref2 = binary_dilation(np.asanyarray(nib.load(REF_AVG).dataobj) < 200)
    b = u.astype(np.float64); b[~ref2] = 0; b[b < 0.15 * 255] = 0; b = np.round(b / b.max() * 255).astype(np.uint8)
    save_u8_slope(b, od + "zimg3D_BMCR_beforeclean.nii.gz")
    # 4. clean (mask notebook, the cell that sets values < 0.38 to 0) on the 0..1 values: mask again, < 0.38 -> 0, / max
    bc = nib.load(od + "zimg3D_BMCR_beforeclean.nii.gz")
    x = np.copy(np.asanyarray(bc.dataobj)).astype(np.float64); x[~ref2] = 0; x[x < 0.38] = 0; x = x / x.max()
    nib.save(nib.Nifti1Image(x, bc.affine, bc.header), new_file(od + "img3D_BMCR.nii.gz"))
    print(f"bmcr: warp {warp_f} -> {od}img3D_BMCR.nii.gz (+ zimg3D_BMCR, _unmasked, _beforeclean)")


def cmd_run(a):
    """run: infer, average, stack and bmcr, in this order."""
    a.resume = getattr(a, "resume", False)
    cmd_infer(a); cmd_average(a); cmd_stack(a); cmd_bmcr(a)


# ----------------------------------------------------------------------------------------------- compare
def _load(p):
    """Image as a float64 array; of an RGB image the first channel."""
    import numpy as np, nibabel as nib
    from numpy.lib import recfunctions as rfn
    x = np.asanyarray(nib.load(p).dataobj)
    if x.dtype.names:
        x = rfn.structured_to_unstructured(x)[..., 0]
    return x.astype(np.float64)


def _diff(rerun, pub, y=None):
    """Compare the rerun file with the published file pub (or with the array y): maximum and mean absolute
    difference and % of voxels that differ by > 0.01. Returns a note instead if pub is missing or the shapes differ."""
    import numpy as np
    if y is None:
        if not os.path.exists(pub):
            return dict(published="missing")
        y = _load(pub)
    x = _load(rerun)
    if x.shape != y.shape:
        return dict(shape_rerun="x".join(map(str, x.shape)), shape_published="x".join(map(str, y.shape)))
    d = np.abs(x - y)
    return dict(max_absdiff=float(d.max()), mean_absdiff=float(d.mean()), pct_gt_0p01=float((d > 0.01).mean() * 100))


def cmd_compare(a):
    """compare: compare every stage that exists (model outputs, prob, 3D volumes) with the published files. Writes
    compare_with_published_<time>.csv in the output folder and prints a summary per family and stage."""
    import numpy as np, nibabel as nib
    rgb, out = dirs(a)
    rows = []
    # the published folder of each model for this compartment (one directory listing per model, not per file)
    pubdir = {}
    for fam, v in FAMILIES.items():
        for m in v[3]:
            # contrastive: <MID>-<cmp>/ ; the others: <MID>_<cmp>_state2/ or _state3/
            g = [d for d in (f"{SEGS}{fam}/{m}/{a.mid}{s}{a.cmp}{k}/" for s in "-_" for k in ("", "_state2", "_state3"))
                 if os.path.isdir(d)]
            pubdir[(fam, m)] = g[0] if g else None
    pp = f"{SEGS}0probabilities/{a.mid}/{a.cmp}_state3/"
    # per slice: the model outputs and the mean (prob)
    slices = sorted({sid(f) for f in glob.glob(f"{out}models/*/*/img_*.nii.gz")} |
                    {sid(f) for f in glob.glob(f"{out}prob/imgRGB_*.nii.gz")})
    edits = {}
    for x in slices:
        pub_models = {}
        for (fam, m), d in pubdir.items():
            if d and os.path.exists(f"{d}img_{x}.nii.gz"):
                pub_models[(fam, m)] = _load(f"{d}img_{x}.nii.gz")
            rerun = f"{out}models/{fam}/{m}/img_{x}.nii.gz"
            if os.path.exists(rerun):
                r = dict(stage="model", family=fam, model=m, file=os.path.basename(rerun))
                r.update(_diff(rerun, "", pub_models[(fam, m)]) if (fam, m) in pub_models else dict(published="missing"))
                rows.append(r)
        # published 0probabilities minus the mean of the published model outputs (not 0: edited by hand)
        if os.path.exists(f"{pp}imgRGB_{x}.nii.gz"):
            ref = _load(f"{pp}imgRGB_{x}.nii.gz")
            if len(pub_models) == 50:
                edits[x] = float(np.abs(np.mean([pad_to(p.astype(np.float32), ref.shape) for p in pub_models.values()], 0) - ref).max())
            rerun = f"{out}prob/imgRGB_{x}.nii.gz"
            if os.path.exists(rerun):
                r = dict(stage="prob", file=os.path.basename(rerun)); r.update(_diff(rerun, "", ref))
                r["published_prob_minus_published_model_mean"] = edits.get(x, "n/a")
                rows.append(r)
    # 3D volumes
    pub3 = f"{DATA}{a.mid}/out_seg/{a.cmp}/3D/"
    sm = glob.glob(f"{DATA}{a.mid}/out/stacks/{a.cmp}_state3_map-2025*.nii.gz")
    for n in ("img_unmasked.nii.gz", "img.nii.gz", "zimg3D_BMCR.nii.gz", "zimg3D_BMCR_unmasked.nii.gz",
              "zimg3D_BMCR_beforeclean.nii.gz", "img3D_BMCR.nii.gz", "subject_map.nii.gz"):
        if os.path.exists(f"{out}3D/{n}"):
            p = (sm[0] if sm else "") if n == "subject_map.nii.gz" else pub3 + n
            r = dict(stage="3D", file=n, published_file=p); r.update(_diff(f"{out}3D/{n}", p)); rows.append(r)
    if not rows:
        print(f"nothing to compare in {out}"); return
    o = f"{out}compare_with_published_{datetime.now():%Y%m%d_%H%M%S}.csv"
    with open(new_file(o), "w", newline="") as fh:
        w = csv.DictWriter(fh, list(dict.fromkeys(k for r in rows for k in r)), restval=""); w.writeheader(); w.writerows(rows)
    # summary
    print(f"-> {o}")
    for fam in FAMILIES:
        rr = [r for r in rows if r.get("family") == fam and "max_absdiff" in r]
        if rr:
            print(f"  {fam:36s} {len(rr):4d} files  max|d| {max(r['max_absdiff'] for r in rr):.2e}  "
                  f"mean|d| {np.mean([r['mean_absdiff'] for r in rr]):.2e}" + ("   (random augmentation at inference)" if fam in RANDOM_FAMILIES else ""))
    rr = [r for r in rows if r["stage"] == "prob" and "max_absdiff" in r]
    if rr:
        print(f"  {'prob (mean of 50)':36s} {len(rr):4d} files  max|d| {max(r['max_absdiff'] for r in rr):.2e}  "
              f"mean|d| {np.mean([r['mean_absdiff'] for r in rr]):.2e}")
        edited = [r["file"] for r in rr if isinstance(r.get("published_prob_minus_published_model_mean"), float)
                  and r["published_prob_minus_published_model_mean"] > 1e-5]
        print(f"  published 0probabilities edited by hand (not the mean of the published models): "
              f"{len(edited)} slices {edited[:10]}{' ...' if len(edited) > 10 else ''}")
    for r in rows:
        if r["stage"] == "3D":
            print(f"  3D {r['file']:32s} " + (f"max|d| {r['max_absdiff']:.2e} mean|d| {r['mean_absdiff']:.2e}"
                                              if "max_absdiff" in r else str({k: v for k, v in r.items() if k not in ('stage', 'file')})))


def _retrying_nib_load():
    """sshfs occasionally fails a read ('Could not read file') that succeeds a moment later: retry nibabel.load."""
    import nibabel
    orig = nibabel.load

    def load(path, *args, **kw):
        for k in range(5):
            try:
                return orig(path, *args, **kw)
            except Exception as e:
                if k == 4 or not os.path.exists(path):
                    raise
                print(f"  read failed ({type(e).__name__}), retrying in {2 ** k} s: {path}", flush=True)
                time.sleep(2 ** k)
    nibabel.load = load


def main():
    """Parse the command line and run the chosen command."""
    _retrying_nib_load()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("infer", "average", "stack", "bmcr", "run", "compare"):
        s = sub.add_parser(name)
        s.add_argument("--mid", required=True); s.add_argument("--cmp", required=True)
        s.add_argument("--root", default=ROOT)
        s.add_argument("--input", choices=("rerun", "published"), default="rerun",
                       help="rerun: <root>/<MID>/out/<cmp>/3/rgb/ (default); published: ISH_reg_pipeline_data (validation)")
        if name in ("infer", "average", "run"):
            s.add_argument("--resume", action="store_true")
        if name in ("infer", "run"):
            s.add_argument("--families", default="all", help="all, or comma-separated: " + ",".join(FAMILIES))
            s.add_argument("--seed", type=int, default=0, help="for the random augmentation of unet2d/unet3d/charunet")
            s.add_argument("--device", default="cuda")
        if name in ("bmcr", "run"):
            s.add_argument("--warp", default="INR/stack/warp_g.tar.gz")
            s.add_argument("--mid-backlit", default="auto", help="auto: R08_0451 for " + ", ".join(NO_OWN_BACKLIT))
    a = p.parse_args()
    {"infer": cmd_infer, "average": cmd_average, "stack": cmd_stack, "bmcr": cmd_bmcr, "run": cmd_run,
     "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
