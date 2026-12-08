# Map the section stacks of the marmosets without backlit images to the BMCR template.
#
# Loops over the marmosets listed in 0mids_wo_bls.txt and over the compartments listed in 0cmps.txt (one name per
# line) and calls map2BMCR.py with --RGB, once without and once with --no_padding. The sampling grid of marmoset
# R08_0451 is used (--mid_backlit). A compartment is mapped only if the marmoset has a folder for it; the output
# folder is created.
# Output in the data folder (ODIR): <MID>/out/<CMP>/3D/img3D_BMCR.nii.gz (shape of the template; read by
# segmentation/postprocessing/mask_segs_using_tissue_from_genestack.ipynb) and img3D_BMCR_nopad.nii.gz.
# Run from this folder: bash run_map2BMCR_nobl.sh
# Siblings: run_map2BMCR.sh (marmosets with their own backlit images), run_map2BMCR_4segs_wbl.sh and
# run_map2BMCR_4segs.sh (segmentation maps).

# Folder of the registration pipeline (set this to your own path). Its subfolder data/ holds the marmoset folders
# and the two list files.
PIPELINE_ROOT="/path/to/ISH_reg_pipeline"

while read MID; do
    while read CMP; do
        ODIR="$PIPELINE_ROOT/data/$MID/out/$CMP/3D/"
        if [ -d "$PIPELINE_ROOT/data/$MID/$CMP/" ]; then
            mkdir -p "$ODIR"
            python map2BMCR.py --mid "$MID" --gene "$CMP" --RGB --mid_backlit "R08_0451" --output_file "$ODIR/img3D_BMCR.nii.gz"
            python map2BMCR.py --mid "$MID" --gene "$CMP" --RGB --mid_backlit "R08_0451" --output_file "$ODIR/img3D_BMCR_nopad.nii.gz" --no_padding
        fi
    done < "$PIPELINE_ROOT/data/0cmps.txt"
done < "$PIPELINE_ROOT/data/0mids_wo_bls.txt"
