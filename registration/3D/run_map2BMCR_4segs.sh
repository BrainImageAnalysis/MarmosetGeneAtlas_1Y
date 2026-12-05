while read MID; do
    while read CMP; do
        ODIR="/disk/charissa/ISH_reg_pipeline/data/$MID/out_seg/$CMP/3D/"
        python map2BMCR_4segs.py --mid "$MID" --gene "$CMP" --output_file "$ODIR/img3D_BMCR.nii.gz" --mid_backlit "R08_0451"
    done < /disk/charissa/ISH_reg_pipeline/data/0cmps.txt
done < /disk/charissa/ISH_reg_pipeline/data/0mids_wo_bls.txt
