#!/usr/bin/env bash
# P4 08/11: E3 buoc 2 — hoc_bien_v2 CE (v2c) vs CE + loss duoi (v2t), cung cau hinh v2k (--aug --them p4_hoc_khop); roi danh_gia_bien + E3_BUOC2.md.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; L=experts/P4/dem/log; LOG=$L/run_e3b2.log
source experts/P4/dem/gpu_chon.sh
st() { echo "[$(date '+%d/%m %H:%M:%S')] $*" | tee -a $LOG; }
echo $$ > $L/run_e3b2.pid
for tg in "v2c:0" "v2t:0.5"; do
  tag=${tg%%:*}; lam=${tg##*:}
  g=$(gpu_chon 3000); st "hoc $tag (duoi $lam) GPU='$g'"
  CUDA_VISIBLE_DEVICES=$g PYTHONPATH=. OMP_NUM_THREADS=8 $PY experts/P4/hoc_bien_v2.py --tag $tag --aug --them p4_hoc_khop --duoi $lam > $L/bien_$tag.log 2>&1 || { st "hoc $tag LOI"; exit 1; }
  tail -n 1 $L/bien_$tag.log | tee -a $LOG
done
$PY -X utf8 -m experts.P4.e3_buoc2 > $L/e3_buoc2.log 2>&1 || st "e3_buoc2 loi"
for tag in v2c v2t; do
  PYTHONPATH=. OMP_NUM_THREADS=6 bash .tmp_v6/wf/run_serial.sh $PY -X utf8 experts/P4/danh_gia_bien.py --tag $tag > $L/danh_gia_$tag.log 2>&1 || st "danh_gia $tag loi"
done
st "HET E3 buoc 2 -> experts/P4/dem/E3_BUOC2.md, BIEN_v2c.md, BIEN_v2t.md"
