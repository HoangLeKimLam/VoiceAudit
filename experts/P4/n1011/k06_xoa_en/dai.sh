#!/usr/bin/env bash
# k06_xoa_en: dai duoi — bao_3_dong_en (b1) o f03 0,2–2 % + bao_3_dong (b) vi o 0,4 % cho cac bound da co (ghep_thu chi can chay MOT lan / OOF:
# nguong tinh lai trong Ctx9.records theo f03). Ghi them vao experts/P4/cache/n1011_k06_xoa_en/dai.tsv (bound da du thi bo qua). Dung: dai.sh <bound...>
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; RS="bash .tmp_v6/wf/run_serial.sh"; T=experts/P4/cache/n1011_k06_xoa_en/dai.tsv; mkdir -p "$(dirname $T)"; touch $T
for b in "$@"; do
  [ -f .tmp_v6/cache/boundary_oof_$b.pkl ] || { echo "dai: thieu bound $b"; continue; }
  grep -q "^$b"$'\t'"0.004"$'\t'"vi"$'\t'"|" $T && continue
  for f in 0.002 0.003 0.004 0.006 0.01 0.02; do
    r=$($RS $PY -X utf8 -B experts/P4/bao_3_dong_en.py --bound $b --f03 $f 2>/dev/null | grep -F "| (b1)")
    printf '%s\t%s\ten\t%s\n' "$b" "$f" "$r" >> $T
  done
  r=$($RS $PY -X utf8 -B experts/P4/bao_3_dong.py --bound $b --f03 0.004 2>/dev/null | grep -F "| (b) ")
  printf '%s\t0.004\tvi\t%s\n' "$b" "$r" >> $T
  echo "dai: $b xong"
done
