#!/bin/bash
# 24/11: dung lai cot DM3 + 3 bound (da xoa 24/11 theo CONTEXT #407 vi nhanh DAY_TB dong) de chay gia dinh "cot day x loai tep that co vet" (CONTEXT #408). Y het 9c_10_dm3_nat.job, bo phan bootstrap / giai phau.
set -uo pipefail
cd /data/work/longvnm/local/VoiceAudit_longvnm
export HF_HOME=/data/work/longvnm/local/VoiceAudit_dl/.cache/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
RS="bash .tmp_v6/wf/run_serial.sh"; PY=".venv/bin/python -X utf8 -B -W ignore"; O=experts/P4/oof; DM=experts/P4/n1122/day_tb/dm.py
$PY $DM cot --ra dm3 --tags _w6b2 _w6b2_s1 _w6b2_s2 > experts/P4/cache/n1124_day_a1/dm3_cot.md || exit 1
for s in vft4v vft4vs1 vft4vs2; do
  $RS $PY -m v6.product.ghep_thu --name p4_dm3_${s}_ns005 --col ghep=$O/fbgme3_$s.pkl:0 --col xoa=$O/dm3.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025 > /dev/null || exit 1
  echo "xong ghep_thu $s $(date +%H:%M)"
done
echo XONG
