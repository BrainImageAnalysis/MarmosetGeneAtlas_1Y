# Map the section stacks of the marmosets with their own backlit images to the BMCR template.
#
# Loops over the marmosets listed in 0mids_w_bls.txt and over the compartments listed in 0cmps.txt (one name per
# line) and calls map2BMCR.py with --RGB and --no_padding. Each marmoset is mapped with its own sampling grid.
# Output: <MID>/out/<CMP>/3D/img3D_BMCR_nopad.nii.gz in the data folder (ODIR; the folder has to exist).
# Run from this folder: bash run_map2BMCR.sh
# Siblings: run_map2BMCR_nobl.sh (marmosets without backlit images), run_map2BMCR_4segs_wbl.sh and
# run_map2BMCR_4segs.sh (segmentation maps).

while read MID; do
    while read CMP; do
        ODIR="/disk/charissa/ISH_reg_pipeline/data/$MID/out/$CMP/3D/"
        python map2BMCR.py --mid "$MID" --gene "$CMP" --RGB --output_file "$ODIR/img3D_BMCR_nopad.nii.gz" --no_padding
    done < /disk/charissa/ISH_reg_pipeline/data/0cmps.txt
done < /disk/charissa/ISH_reg_pipeline/data/0mids_w_bls.txt
