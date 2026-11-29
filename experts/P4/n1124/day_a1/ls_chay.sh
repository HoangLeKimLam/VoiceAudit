#!/bin/bash
# LS 24/11 (lanes/P4/moi_1116/BAO_LS.md): LS1 + DL -> ghep_thu 3 nen -> thuoc cuoi -> bootstrap
set -uo pipefail
cd /data/work/longvnm/local/VoiceAudit_longvnm
export HF_HOME=/data/work/longvnm/local/VoiceAudit_dl/.cache/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
RS="bash .tmp_v6/wf/run_serial.sh"; PY=".venv/bin/python -X utf8 -B -W ignore"; O=experts/P4/oof; MD=experts/P4/dem/N1124_LS_TC.md; D=experts/P4/n1124/day_a1; DM=experts/P4/n1122/day_tb/dm.py
$PY $D/ls_cot.py dm3 dm3ls || exit 1
for s in vft4v vft4vs1 vft4vs2; do
  $PY $D/ls_cot.py h6w6b2m3_$s h6w6b2m3ls_$s || exit 1
  $RS $PY -m v6.product.ghep_thu --name p4_ls1_${s}_ns005 --col ghep=$O/fbgme3_$s.pkl:0 --col xoa=$O/h6w6b2m3ls_$s.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025 > /dev/null || exit 1
  $RS $PY -m v6.product.ghep_thu --name p4_dl_${s}_ns005 --col ghep=$O/fbgme3_$s.pkl:0 --col xoa=$O/dm3ls.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025 > /dev/null || exit 1
done
$RS $PY experts/P4/n1112/thuoc_cuoi/tc.py --arms W6B2M3=gt_p4_w6b2m3_{s}_ns005 DM3=gt_p4_dm3_{s}_ns005 LS1=gt_p4_ls1_{s}_ns005 DL=gt_p4_dl_{s}_ns005 --thuoc cuoi --md $MD || exit 1
for m in p4_ls1 p4_dl; do for lg in vi en; do echo "**bootstrap $m $lg**" >> $MD; $PY $DM boot --moi $m --lg $lg >> $MD || exit 1; done; done
echo XONG
