# Map the segmentation maps of the marmosets without backlit images to the BMCR template.
#
# Loops over the marmosets listed in 0mids_wo_bls.txt and over the compartments listed in 0cmps.txt (one name per
# line) and calls map2BMCR_4segs.py. The sampling grid of marmoset R08_0451 is used (--mid_backlit). The output has
# the shape of the template (no --no_padding).
# Output: <MID>/out_seg/<CMP>/3D/img3D_BMCR.nii.gz in the data folder (ODIR; the folder has to exist).
# Run from this folder: bash run_map2BMCR_4segs.sh
# Siblings: run_map2BMCR_4segs_wbl.sh (marmosets with their own backlit images), run_map2BMCR.sh and
# run_map2BMCR_nobl.sh (section images).

while read MID; do
    while read CMP; do
        ODIR="/disk/charissa/ISH_reg_pipeline/data/$MID/out_seg/$CMP/3D/"
        python map2BMCR_4segs.py --mid "$MID" --gene "$CMP" --output_file "$ODIR/img3D_BMCR.nii.gz" --mid_backlit "R08_0451"
    done < /disk/charissa/ISH_reg_pipeline/data/0cmps.txt
done < /disk/charissa/ISH_reg_pipeline/data/0mids_wo_bls.txt
