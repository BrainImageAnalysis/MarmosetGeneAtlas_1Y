# Map the section stacks of the marmosets without backlit images to the BMCR template.
#
# Loops over the marmosets listed in 0mids_wo_bls.txt and over the compartments listed in 0cmps.txt (one name per
# line) and calls map2BMCR.py with --RGB and --no_padding. The sampling grid of marmoset R08_0451 is used
# (--mid_backlit). A compartment is mapped only if the marmoset has a folder for it; the output folder is created.
# Output: <MID>/out/<CMP>/3D/img3D_BMCR_nopad.nii.gz in the data folder (ODIR).
# Run from this folder: bash run_map2BMCR_nobl.sh
# Siblings: run_map2BMCR.sh (marmosets with their own backlit images), run_map2BMCR_4segs_wbl.sh and
# run_map2BMCR_4segs.sh (segmentation maps).

while read MID; do
    while read CMP; do
        ODIR="/disk/charissa/ISH_reg_pipeline/data/$MID/out/$CMP/3D/"
        if [ -d "/disk/charissa/ISH_reg_pipeline/data/$MID/$CMP/" ]; then
            mkdir -p $ODIR
            python map2BMCR.py --mid "$MID" --gene "$CMP" --RGB --mid_backlit "R08_0451" --output_file "$ODIR/img3D_BMCR_nopad.nii.gz" --no_padding
        fi
    done < /disk/charissa/ISH_reg_pipeline/data/0cmps.txt
done < /disk/charissa/ISH_reg_pipeline/data/0mids_wo_bls.txt
