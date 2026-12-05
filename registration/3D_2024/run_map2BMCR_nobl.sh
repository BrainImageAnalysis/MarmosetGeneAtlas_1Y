while read MID; do
    while read CMP; do
        ODIR="/disk/charissa/ISH_reg_pipeline/data/$MID/out/$CMP/3D/"
        if [ -d "/disk/charissa/ISH_reg_pipeline/data/$MID/$CMP/" ]; then
            mkdir -p $ODIR
            python map2BMCR.py --mid "$MID" --gene "$CMP" --RGB --mid_backlit "R08_0451" --output_file "$ODIR/img3D_BMCR_nopad.nii.gz" --no_padding
        fi
    done < /disk/charissa/ISH_reg_pipeline/data/0cmps.txt
done < /disk/charissa/ISH_reg_pipeline/data/0mids_wo_bls.txt
