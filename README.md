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
| 2. 2D registration | `registration/2D/ISH_2Dreg_slurm_state12_affineinit.ipynb` submits one SLURM job per section. `align_bl` registers the backlit sections to the blockface images (scripts `call_regme_bl_avg*_antspy2.sh`). `align_ish` registers the gene sections to the backlit sections in three states: affine initialisation, affine, and SyN (scripts `call_regme_gene01_antspy2.sh`, `call_regme_gene02_antspy2.sh`, `call_regme_gene03_antspy2.sh`). `ISH_2Dreg_slurm_state12_affineinit_nobf_slice.ipynb` is the notebook for marmosets without their own backlit images: its `align_ish_tsure` registers their gene sections to the backlit sections of another marmoset with the same scripts. It also has `align_ish_slice` and `align_ish_tsure_slice`, which register chosen sections only (script `call_regme_gene03_antspy2_slice.sh`). `concatenate_state2_genes_2_rgb.ipynb` joins the registered R, G and B images of each section into an RGB image and stacks them. |
| 3. 3D reconstruction and mapping to the template | `registration/3D/ISH_3D_recon_adult-3D.ipynb` builds the 3D stacks of each marmoset and registers a backlit stack to the template with ANTs (scripts `call_regme_avg3D_01_antspy.sh` and `call_apply_*_antspy.sh`). `map2BMCR.py`, `map2BMCR_4bl.py` and `map2BMCR_4segs.py` map the gene, backlit and segmentation stacks to the BMCR template with the implicit neural representation in `registration/skibbe_INR_3D_stack_align/`. The `run_map2BMCR*.sh` scripts loop over marmosets and compartments. |
| 4. Segmentation | Training: `segmentation/unet2d/`, `unet3d/` and `swinunetr2d_nohistogrammatching/` (supervised, five folds each); `unet_geps_fold_3d_winference_flexunet2.ipynb` (a custom 3D U-Net, `charUNet`, defined in the notebook; five folds); `contrastive_learning/CODE/` (six settings of the contrastive model, five models each). Inference: `segmentation/inference/`, `flexunet2_akacharunet_inference_dict.ipynb` and `contrastive_learning/INFERENCE/`. `meta_net/average_segs.ipynb` averages the outputs of the 50 models section by section. `postprocessing/mask_segs_using_tissue_from_genestack.ipynb` masks the averaged maps with the tissue of the gene image and scales them between 0 and 1. |
| 5. Evaluation | `evaluation/` (see the layout below). |
| 6. Analyses | `postprocessing/downstream/` (see the layout below). |

`checkpoints.tsv` lists the 50 model files. `supervised_training_splits.tsv` lists the image stacks used for training and testing in a supervised training run.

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

The folders of the registration data and of the section images are set once per file: in the cell under "Folders" at the top of a notebook, or in the first lines of a script (`pipeline_root`, `raw_root`, `align_db`). Set them to your own folders. Other paths in the code point to folders of the computing server on which the pipeline ran (`/home/username/...`, `/disk/...`); change them to your own folders.

## Code of the ISBI 2023 paper
The pipeline was first presented in: Poon, C., Rachmadi, M. F., Byra, M., Schlachter, M., Xu, B., Shimogori, T., and Skibbe, H., An automated pipeline to create an atlas of *in situ* hybridization gene expression data in the adult marmoset brain, IEEE 20th International Symposium on Biomedical Imaging (ISBI), 2023.

The code of that paper is in `registration/ISH_2Dreg_slurm_isbi.ipynb`, `registration/ISH_3Dreg_slurm_isbi.ipynb`, the scripts `registration/2D/regme_*.sh`, `segmentation/unet_contrastiveloss.ipynb` and `segmentation/unet_pretraining.ipynb`. Its segmentation model has a U-Net architecture and uses the contrastive loss and augmentations of the [SimCLR paper](https://arxiv.org/abs/2002.05709).

## License
Apache License 2.0 (see `LICENSE`).
