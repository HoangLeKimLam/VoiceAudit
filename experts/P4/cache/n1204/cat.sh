#!/bin/bash
# 04/12 bang cat thanh phan (P0 tra loi 04/12 §2.5): ghep_thu MOI (bo VSS), ngan sach rang buoc, nen vft4v
cd /data/work/longvnm/local/VoiceAudit_longvnm
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
O=experts/P4/oof
chay() { .venv/bin/python -X utf8 -B -m v6.product.ghep_thu --name $1 --col ghep=$O/$2.pkl:0 --col xoa=$O/$3.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025 > experts/P4/cache/n1204/$1.log 2>&1; echo "$1 rc $?"; }
chay p4catnm1_bo_mep      fbge3_vft4v  h6w6b2m3_vft4v
chay p4catnm2_xoa_1seed   fbge3_vft4v  h6w6b2s0_vft4v
chay p4catnm3_bo_bg       h32tr3_vft4v h6w6b2s0_vft4v
chay p4catnm4_bo_lora_xoa h32tr3_vft4v h6i8f_vft4v
chay p4catnm5_bo_tr       h6i8f_vft4v  h6i8f_vft4v
