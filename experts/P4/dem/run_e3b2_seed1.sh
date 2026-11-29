#!/usr/bin/env bash
# P4 08/11: E3 buoc 2 seed 1 (v2c_s1, v2t_s1) tren GPU 0 (nguoi dung: GPU 0 trong) — do phuong sai cua phep so CE vs loss duoi.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; L=experts/P4/dem/log; LOG=$L/run_e3b2.log
st() { echo "[$(date '+%d/%m %H:%M:%S')] $*" | tee -a $LOG; }
for tg in "v2c_s1:0" "v2t_s1:0.5"; do
  tag=${tg%%:*}; lam=${tg##*:}
  st "hoc $tag (duoi $lam, seed 1) GPU 0"
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. OMP_NUM_THREADS=8 $PY experts/P4/hoc_bien_v2.py --tag $tag --aug --them p4_hoc_khop --duoi $lam --seed 1 > $L/bien_$tag.log 2>&1 || { st "hoc $tag LOI"; exit 1; }
done
st "HET seed 1"
