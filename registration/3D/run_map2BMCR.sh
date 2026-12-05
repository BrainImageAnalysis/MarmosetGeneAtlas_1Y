while read MID; do
    while read CMP; do
        ODIR="/disk/charissa/ISH_reg_pipeline/data/$MID/out/$CMP/3D/"
        python map2BMCR.py --mid "$MID" --gene "$CMP" --RGB --output_file "$ODIR/img3D_BMCR_nopad.nii.gz" --no_padding
    done < /disk/charissa/ISH_reg_pipeline/data/0cmps.txt
done < /disk/charissa/ISH_reg_pipeline/data/0mids_w_bls.txt
