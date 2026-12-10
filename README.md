# A spatial gene expression atlas of the 1-year-old marmoset brain

Code for **A brain-wide transcriptomic atlas of the 1-year-old marmoset brain**, by Charissa Poon, Michal Byra, Muhammad Febrian Rachmadi, Matthias Schlachter, Méghane Decroocq, Kohei Onishi, Itsuko Ishii, Mami U, Hirozumi Nishibe, Binbin Xu, Hiromichi Tsukada, Ken Nakae, Akiya Watakabe, Marcello G. P. Rosa, Ben D. Fulcher, Tomomi Shimogori, and Henrik Skibbe.

## Summary
The atlas consists of 237 gene image volumes and expression maps (228 distinct genes, 27 marmosets), built from over 21,000 *in situ* hybridization (ISH) images and registered to the [Brain/MINDS Marmoset Connectivity Resource](https://doi.org/10.1371/journal.pbio.3002158) (BMCR) template. This repository holds the code that
- registers the ISH sections of each marmoset in 2D, reconstructs them in 3D and maps them to the BMCR template,
- segments gene expression with 50 trained models and averages their outputs into one expression map per gene,
- evaluates registration and segmentation, and
- analyses the atlas: correlated gene expression against distance, comparison with regional bulk RNA-seq, non-negative matrix factorization, striatal expression gradients, comparison with neural tracer data, and comparison with Visium spatial transcriptomics.

## Data
- ISH images of the neonate and 1-year-old marmoset were collected by the Shimogori Lab at RIKEN CBS as part of the [Brain Mapping by Integrated Neurotechnologies for Disease Studies](https://brainminds.jp/en/) project. They can be accessed in the [Marmoset Gene Atlas](https://gene-atlas.brainminds.jp/).
- The registered gene image volumes and expression maps (subject space and BMCR space), the deformation fields, the weights of the 50 segmentation models, the regional bulk RNA-seq tables and the Visium data are in the [RIKEN Center for Brain Science Repository](https://neurodata.riken.jp/r/Skibbe/MarmosetGeneAtlas_1Y/).
- The atlas can be viewed in the [BMCR Explorer](https://bmcr.brainminds.jp/explorer).

Data collection and ISH processing are described in:
- [Shimogori, T., *et al.*, Digital gene atlas of neonate common marmoset brain, Neurosci Res. 2018 128:1-13. doi: 10.1016/j.neures.2017.10.009.](https://doi.org/10.1016/j.neures.2017.10.009)
- [Kita, Y., *et al.*, Cellular-resolution gene expression profiling in the neonatal marmoset brain reveals dynamic species- and region-specific differences, PNAS 2021 118(18):e2020125118. doi: 10.1073/pnas.2020125118.](https://doi.org/10.1073/pnas.2020125118)

The template space is described in:
- [Skibbe, H., *et al.*, The Brain/MINDS Marmoset Connectivity Resource: An open-access platform for cellular-level tracing and tractography in the primate brain, PLoS Biol. 2023 21(6):e3002158. doi: 10.1371/journal.pbio.3002158.](https://doi.org/10.1371/journal.pbio.3002158)

## Pipeline
The sections of each marmoset are divided into compartments: gene compartments (one gene each) and a backlit compartment (`01_backlit`). Marmosets without backlit images are mapped to the template with the backlit stack of another marmoset (`--mid_backlit` in `run_map2BMCR_nobl.sh`).

| Step | Code |
|---|---|
| 1. Section images to NIfTI | `registration/preprocessing/create_bl_gene_niftis_byslice.ipynb` downscales the backlit and gene section images, removes debris at the sides of the section and writes one NIfTI per section. |
| 2. 2D registration | `registration/2D/ISH_2Dreg_slurm_state12_affineinit.ipynb` runs one job per section (with or without SLURM, see "Running the code"). `align_bl` registers the backlit sections to the blockface images (scripts `call_regme_bl_avg*_antspy2.sh`). `align_ish` registers the gene sections to the backlit sections in three states: affine initialisation, affine, and SyN (scripts `call_regme_gene01_antspy2.sh`, `call_regme_gene02_antspy2.sh`, `call_regme_gene03_antspy2.sh`). The same notebook covers marmosets without blockface or backlit images of their own: `align_bl_tsure` registers their backlit sections to the blockface images of another marmoset, and `align_ish_tsure` registers their gene sections to the backlit sections of another marmoset, with the same scripts. `align_ish_slice` and `align_ish_tsure_slice` register chosen sections only (script `call_regme_gene03_antspy2_slice.sh`). The case is chosen in the settings cell under "Run the pipeline" (`BFMID`, `BLMID`, `CMP_TO_CHANGE_LS`). `concatenate_state2_genes_2_rgb.ipynb` joins the registered R, G and B images of each section into an RGB image and stacks them. |
| 3. 3D reconstruction and mapping to the template | `registration/3D/ISH_3D_recon_adult-3D.ipynb` builds the 3D stacks of each marmoset and registers a backlit stack to the template with ANTs (scripts `call_regme_avg3D_01_antspy.sh` and `call_apply_*_antspy.sh`). `map2BMCR.py`, `map2BMCR_4bl.py` and `map2BMCR_4segs.py` map the gene, backlit and segmentation stacks to the BMCR template with the implicit neural representation in `registration/skibbe_INR_3D_stack_align/`. The `run_map2BMCR*.sh` scripts loop over marmosets and compartments. |
| 4. Segmentation | Training: `segmentation/unet2d/`, `unet3d/` and `swinunetr2d_nohistogrammatching/` (supervised, five folds each); `unet_geps_fold_3d_winference_flexunet2.ipynb` (a custom 3D U-Net, `charUNet`, defined in the notebook; five folds); `contrastive_learning/CODE/` (six settings of the contrastive model, five models each). Inference: `segmentation/inference/`, `flexunet2_akacharunet_inference_dict.ipynb` and `contrastive_learning/INFERENCE/inference_contrastive.py` (all six settings of the contrastive model). Each writes one map per section and model to `<pipeline_root>/segs2024/<model family>/`. `meta_net/average_segs.ipynb` averages the outputs of the 50 models section by section. `postprocessing/mask_segs_using_tissue_from_genestack.ipynb` masks the averaged maps with the tissue of the gene image and scales them between 0 and 1. |
| 5. Evaluation | `evaluation/` (see the layout below). |
| 6. Analyses | `postprocessing/downstream/` (see the layout below). |

`checkpoints.tsv` lists the 50 model files. `supervised_training_splits.tsv` lists the image stacks used for training and testing in a supervised training run.

## How to run
Each notebook starts with a header that lists what it reads, what it writes and which cells to run. Set the folders first (see "Running the code"). `<data>` is `<pipeline_root>/data/`.

### Registration
Run in this order, once per marmoset unless stated otherwise.

| Order | Run | Result |
|---|---|---|
| 1 | `registration/preprocessing/create_bl_gene_niftis_byslice.ipynb` | One NIfTI per section in `<data>/<marmoset>/<compartment>/`. |
| 2 | `registration/2D/ISH_2Dreg_slurm_state12_affineinit.ipynb`: set `BFMID`, `BLMID` and `CMP_TO_CHANGE_LS` in the settings cell under "Run the pipeline", then run `align_bl` (backlit to blockface) and `align_ish` (gene to backlit). For a marmoset without blockface or backlit images of its own, run `align_bl_tsure` and `align_ish_tsure`. To register chosen sections again, run `align_ish_slice` or `align_ish_tsure_slice`. | Registered sections and transforms in `<data>/<marmoset>/out/<compartment>/<state>/` (backlit: state 10; gene: `3/`). |
| 3 | `registration/3D/ISH_3D_recon_adult-3D.ipynb`, step 1 (`align_save_gene_rgbs`) | Registered R, G and B images of each gene section. |
| 4 | `registration/2D/concatenate_state2_genes_2_rgb.ipynb` | RGB image of each gene section (`out/<compartment>/3/rgb/`), the input of the segmentation models. |
| 5 | `registration/3D/ISH_3D_recon_adult-3D.ipynb`, step 2 (`make_sagittal_stacks`) | 3D stack of each compartment in subject space (`out/<compartment>/3D/`). |
| 6 | From `registration/3D/`: `bash run_map2BMCR.sh` (marmosets with backlit images, listed in `<data>/0mids_w_bls.txt`) and `bash run_map2BMCR_nobl.sh` (marmosets without, listed in `<data>/0mids_wo_bls.txt`). Compartments are listed in `<data>/0cmps.txt`. `map2BMCR_4bl.py` maps a backlit stack. | Gene image volumes in template space: `out/<compartment>/3D/img3D_BMCR.nii.gz`. |

Step 6 uses the deformation field of each marmoset (`warp_g.tar.gz`, in the data release), made with `registration/skibbe_INR_3D_stack_align/`. Steps 3 to 5 of the 3D notebook (`align_bl_2_bmcabl`, `align_gene_2_bmcabl`, `save_bl_gene_niis`) register a backlit stack to the template with ANTs instead; this was used for the marmoset R08_0457.

**SyN gradient step of the gene sections.** `align_ish` runs its SyN state with a gradient step of 0.05. In the atlas, 127 of the 217 gene compartments were registered with 0.05, 52 with 0.03, 36 with 0.04 and 2 with 0.01 (the value of most sections of the compartment); in 94 compartments some sections have another value (mostly 0.02). `registration/2D/syn_gradient_steps.tsv` lists the values of every compartment, with the number of sections for each. To register with another value, set the environment variable `ISH_SYN_STEP` before starting the notebook (e.g. `export ISH_SYN_STEP=0.03`). `align_ish_slice` uses 0.02.

### Segmentation
Training needs the labelled neonatal sections (`P0_STACK_LIST`, `P0_IMAGE_ROOT`). To segment with the 50 trained models, place the model files of the data release as listed in `checkpoints.tsv` and start at step 2.

| Order | Run | Result |
|---|---|---|
| 1, training | From their folders: `sbatch` or `bash` `segmentation/unet2d/push_unet2d_to_slurm.sh`, `unet3d/push_unet3d_to_slurm.sh` and `swinunetr2d_nohistogrammatching/push_swinunetr2d_nohm_to_slurm.sh`; `segmentation/unet_geps_fold_3d_winference_flexunet2.ipynb`; the six notebooks of `segmentation/contrastive_learning/CODE/`. | Five models per script or notebook (50 in total). |
| 2, inference | `segmentation/inference/inference_slidingwindow_single_unet2d.ipynb`, `inference_slidingwindow_single_swinunetr2d.ipynb`, `inference_monai3d_unet.ipynb`; `segmentation/flexunet2_akacharunet_inference_dict.ipynb`; `python segmentation/contrastive_learning/INFERENCE/inference_contrastive.py`. | One map per section and model in `<pipeline_root>/segs2024/<model family>/`. |
| 3 | `segmentation/meta_net/average_segs.ipynb` | Mean of the 50 maps of each section: `segs2024/0probabilities/`. |
| 4 | `registration/3D/ISH_3D_recon_adult-3D.ipynb`, `make_sagittal_stacks_seg` | Expression map of each compartment in subject space: `out_seg/<compartment>/3D/img.nii.gz`. |
| 5 | From `registration/3D/`: `bash run_map2BMCR_4segs_wbl.sh` (marmosets with backlit images) and `bash run_map2BMCR_4segs.sh` (marmosets without). | Expression maps in template space: `out_seg/<compartment>/3D/img3D_BMCR.nii.gz`. |
| 6 | `segmentation/postprocessing/mask_segs_using_tissue_from_genestack.ipynb` | Maps masked with the tissue and scaled between 0 and 1. |

`segmentation/postprocessing/manual_threshold_segs.ipynb` makes the map of a compartment from an intensity threshold; it is run by hand where the models fail.

### Evaluation
| Evaluation | Run |
|---|---|
| Landmark-based registration error | `python evaluation/registration/landmarks/code/landmark_displacement.py` |
| Dice of the models and of a human annotator (neonatal sections) | `python evaluation/segmentation/P0_models_vs_human/code/evaluate_seg5_mydice.py` |
| Genes imaged in two marmosets | In `evaluation/interindividual_consistency/code/`: `duplicate_gene_consistency.py`, `volume_matched_metrics.py`, `lr_quality_filter.py`, `qc_flag_summary.py`, then `make_figures.py`, `make_coronal_figures.py` and `qc_mip_pairs.py`. |
| Sections corrected by hand | `python evaluation/preprocessed_slice_comparison/code/build_slice_changes.py`, then `count_slice_changes.py`. |
| Effect of the manual corrections | In `evaluation/manual_corrections/`: `rerun_2d.py prepare`, `bash run_manualcorrs.sh nomanualcorrs`, `bash run_manualcorrs.sh withmanualcorrs`, `compare_manualcorrs.py`, then `make_manualcorrs_figure.py`. |

### Analyses
All analyses read the maps in template space (`ATLAS_DATA` or `ISH_DATA`).

| Analysis | Run |
|---|---|
| Correlated gene expression against distance (`1_CGE/CODE/`) | `bash env/setup_env.sh` once, then `bash run_all.sh`, or open `CGE_vs_distance_summary.ipynb` and run all cells. Both run `make_anat_parcellations`, `CGE_vs_distance.ipynb` for every parcellation and the figure scripts. `CGE_connectivity_sensitivity.ipynb` and `lau_replication_voxels.ipynb` are sensitivity analyses. |
| Comparison with regional bulk RNA-seq (`2_NGS_comparison/CODE/`) | `NGS_vs_ISH_bestQC.ipynb` and `neonate_P0/NGS_vs_ISH_neonate_P0.ipynb`, in the order given under "Order of the RNA-seq comparison" below. |
| Non-negative matrix factorization (`3_clustering_NMF/CODE/`) | `python step1_verify_and_full_sweep.py <cache.npy>`, then `cluster_genes_nmf_brainmask_select_k.ipynb`. |
| Striatal expression gradients (`5_CRYM/CODE/`) | `02_CRYM_gradients.ipynb` |
| Comparison with tracer data (`6_TRACER/CODE/`) | `03_Tracer_ISH.ipynb` (`RUN_ANALYSIS=True` recomputes; the default reads saved results). |
| Comparison with Visium (`7_VISIUM/CODE/`) | `visium_aua1_pipeline.ipynb`; it runs the numbered scripts of the folder in order. `python check_landmarks.py <registration folder>` gives the leave-one-out error of the landmarks. |

The analysis folders are below `postprocessing/downstream/`. The CGE, NMF, CRYM and tracer code runs in the environment of `shimogori-cge-requirements.txt`, the Visium code in that of `shimogori-visium-requirements.txt`.

## Repository layout
Folders are named after what the code does.

| Folder | Contents |
|---|---|
| `registration/` | `preprocessing/`: section images to NIfTI. `2D/`: registration of ISH sections to the backlit and blockface images of the same marmoset. `3D/`: 3D reconstruction and mapping to the template space. `skibbe_INR_3D_stack_align/` and `skibbe_dpw/`: stack alignment to the template with an implicit neural representation, and the library it uses (H. Skibbe). `myregfun3.py`, `myregfun4.py` and `myapply3.py`: the ANTsPy registration and transform functions as used by the 2D and 3D scripts. |
| `segmentation/` | Training (`unet2d/`, `unet3d/`, `swinunetr2d_nohistogrammatching/`, `ishDataset_flex.py`, `unet_geps_fold_3d_winference_flexunet2.ipynb`, `contrastive_learning/CODE/`), inference (`inference/`, `flexunet2_akacharunet_inference_dict.ipynb`, `contrastive_learning/INFERENCE/`), averaging of the model outputs (`meta_net/average_segs.ipynb`) and post-processing (`postprocessing/`). |
| `evaluation/` | `registration/landmarks/`: landmark-based registration error. `segmentation/`: Dice of the segmentation models and of a human annotator on neonatal sections. `interindividual_consistency/`: genes imaged in two marmosets. `preprocessed_slice_comparison/`: which sections were corrected by hand. `manual_corrections/`: runs 2D registration, segmentation and template mapping on a workstation (no SLURM) with and without the manual corrections, and compares the maps. |
| `postprocessing/downstream/` | Analyses of the atlas. `1_CGE/`: correlated gene expression against distance. `2_NGS_comparison/`: comparison with regional bulk RNA-seq. `3_clustering_NMF/`: non-negative matrix factorization. `5_CRYM/`: striatal expression gradients. `6_TRACER/`: comparison with tracer data. `7_VISIUM/`: mapping of Visium spots to the template and comparison with ISH. |
| `postprocessing/vis/` | Volume rendering. |
| `checkpoints.tsv`, `supervised_training_splits.tsv` | List of the 50 trained segmentation models, and the image stacks used for training and testing in a supervised run. |
| `shimogori-cge-requirements.txt`, `shimogori-visium-requirements.txt` | Python environments of the CGE and Visium analyses. |

## Running the code

**Folders.** The folders of the registration data and of the section images are set once per file: in the cell under "Folders" at the top of a notebook, or in the first lines of a script (`pipeline_root`, `raw_root`, `align_db`). Set them to your own folders. The evaluation and analysis code finds its folders from the location of the code in the repository and from these environment variables:

| Variable | Folder or file |
|---|---|
| `ATLAS_DATA` | Folder of the data release (`by_gene_all/`, `0QC_map_notes.tsv`, `rnaseq/`). |
| `ISH_DATA` | Data folder of the registration pipeline (`<marmoset>/out_seg/<compartment>/3D/img3D_BMCR.nii.gz`). |
| `SHIMO_TEMPLATE` | Backlit template of the BMCR, `new_ref_bl.nii`. |
| `VISIUM_PROJ` | Visium data, placed as described in `visium/0README.md` of the data release. |
| `SHIMO_MNT` | Folder that holds the data folders read by `evaluation/manual_corrections/`. |
| `P0_STACK_LIST`, `P0_IMAGE_ROOT`, `P0_EVAL_ROOT` | Neonatal training data: list file of the labelled image stacks, folder of the image stacks, and folder of the evaluation set (`image/`, `label/`, `model_outputs/`). |
| `ISH_SYN_STEP` | SyN gradient step of the gene sections in the 2D registration (default 0.05; see "How to run"). |
| `CGE_PARCDIR`, `CGE_RESDIR`, `CGE_FIGDIR` | Parcellations, results and figures of the CGE analysis (defaults inside `postprocessing/downstream/1_CGE/`). |

The header of each notebook and script lists the files it reads and writes. The SLURM log folder is set in the `#SBATCH -o` and `-e` lines of the `call_*.sh` scripts.

**With or without SLURM.** The registration notebooks submit their jobs with [`slurm_tools`](https://github.com/BrainImageAnalysis/slurm_tools) on a computer that has the command `sbatch`. On a computer without it they run the same jobs as local processes with `registration/local_jobs.py` (`ISH_LOCAL_JOBS` sets the number of jobs that run at the same time, `ISH_LOCAL_THREADS` the threads per job). The `call_*.sh` scripts and the training scripts `segmentation/*/push_*_to_slurm.sh` use `srun` inside a SLURM job and run directly otherwise, so the training scripts can be started with `sbatch` or with `bash`. Start the 2D and 3D notebooks from their own folders.

**Software.** Registration: ANTsPy (`antspyx`) below version 0.5. Segmentation: PyTorch, MONAI below version 1.5, and TensorBoard (training). CGE analysis: `shimogori-cge-requirements.txt` (Python 3.12; `postprocessing/downstream/1_CGE/CODE/env/setup_env.sh` builds the environment; `run_all.sh` runs every step). Visium analysis: `shimogori-visium-requirements.txt` (Python 3.12 or newer).

**Order of the RNA-seq comparison** (`postprocessing/downstream/2_NGS_comparison/CODE/`):
1. `evaluation/interindividual_consistency/code/`: `duplicate_gene_consistency.py`, `volume_matched_metrics.py`, `lr_quality_filter.py` (writes `outputs/lr_all_maps.csv`, which chooses the map of each gene imaged in two marmosets).
2. `NGS_vs_ISH_bestQC.ipynb` (1-year-old RNA-seq against ISH).
3. `neonate_P0/NGS_vs_ISH_neonate_P0.ipynb` and `neonate_P0/compare_P0_vs_1Y_RNAseq.py`.
4. The last figure cell of `NGS_vs_ISH_bestQC.ipynb` draws the combined figure from the outputs of steps 2 and 3.

## Code of the ISBI 2023 paper
The pipeline was first presented in: Poon, C., Rachmadi, M. F., Byra, M., Schlachter, M., Xu, B., Shimogori, T., and Skibbe, H., An automated pipeline to create an atlas of *in situ* hybridization gene expression data in the adult marmoset brain, IEEE 20th International Symposium on Biomedical Imaging (ISBI), 2023.

The code of that paper is in `registration/ISH_2Dreg_slurm_isbi.ipynb`, `registration/ISH_3Dreg_slurm_isbi.ipynb`, the scripts `registration/2D/regme_*.sh`, `segmentation/unet_contrastiveloss.ipynb` and `segmentation/unet_pretraining.ipynb`. Its segmentation model has a U-Net architecture and uses the contrastive loss and augmentations of the [SimCLR paper](https://arxiv.org/abs/2002.05709).

## License
Apache License 2.0 (see `LICENSE`).
