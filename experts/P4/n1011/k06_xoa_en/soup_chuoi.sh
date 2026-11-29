#!/usr/bin/env bash
# k06_xoa_en: soup trong so (experts/P4/soup.py, KHONG hoc lai) -> ft3 eval 5 fold (natvi / naten, khong chambo bo phu) -> fuse1' (ft3_ghep)
# -> verify_v1 (cham.py = cham_bo_moi khong ghi LEDGER) -> ghep_thu 0,4 % -> bien.sh (S1-en, cot xoa en truoc verify) -> dai duoi. Chay lai duoc (fold da eval thi bo qua).
# Dung: soup_chuoi.sh <ten ngan> <tag1,tag2,...>   (trong job hang doi: CUDA_VISIBLE_DEVICES da dat)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT"
t=k06_xoa_en_$1; PY=.venv/bin/python; RS="bash .tmp_v6/wf/run_serial.sh"; K=experts/P4/n1011/k06_xoa_en; C=experts/P4/cache/n1011_k06_xoa_en
gt() { $RS $PY -m v6.product.ghep_thu --name p4_$1 --col ghep=experts/P4/oof/$1.pkl:0 --col xoa=experts/P4/oof/$1.pkl:1 --f03 0.004 --freg 0.005 --fh 0.0025 | tail -2; }
export FT_MEM_FRAC=0.30
for f in 0 1 2 3 4; do
  [ -f .tmp_v6/cache/boundary_oof_${t}_f$f.pkl ] && continue
  echo "[$(date +%H:%M:%S)] $t f$f soup + eval"
  $PY experts/P4/soup.py --tags $2 --out $t --fold $f
  $PY experts/P4/ft3.py eval --fold $f --tag $t | tail -3
done
echo "[$(date +%H:%M:%S)] ft3_ghep + verify"
$PY -m experts.P4.ft3_ghep --tag $t | tail -2
$PY -X utf8 $K/cham.py --ban $t --p6-tron $t --cham-nat --bo --jobs 1 | tail -3
gt $t
bash $K/bien.sh $t
touch $C/$1.xong; echo "[$(date +%H:%M:%S)] $t XONG"
