#!/usr/bin/env bash
# k06_xoa_en: bien the COT XOA en truoc verify (xf1p = fuse1' FT (+) TCN, xft = FT dung rieng) + S1-en cho moi ban OOF da co -> ghep_thu -> dai duoi.
# vi giu nguyen cua chinh ban do. Dung: bien.sh <oof...>   (vd vft4v vft4soup k06_xoa_en_sp2w)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT"
PY=.venv/bin/python; RS="bash .tmp_v6/wf/run_serial.sh"; K=experts/P4/n1011/k06_xoa_en
gt() { [ -f .tmp_v6/cache/boundary_oof_gt_p4_$1.pkl ] || $RS $PY -m v6.product.ghep_thu --name p4_$1 --col ghep=experts/P4/oof/$1.pkl:0 --col xoa=experts/P4/oof/$1.pkl:1 --f03 0.004 --freg 0.005 --fh 0.0025 | tail -1; }
for n in "$@"; do
  case $n in k06_xoa_en_*) m=$n; tg=$n ;; *) m=k06_xoa_en_$n; tg=${n#v} ;; esac
  [ -f experts/P4/oof/${m}_s1en.pkl ] || $PY -X utf8 $K/s1en.py --ban $n --w 1.0 --chi en | tail -1
  gt ${m}_s1en
  for k in f1p ft; do
    [ -f experts/P4/oof/${m}_x$k.pkl ] || $PY $K/tron.py --vi $n --en $n --xoa-en $k:$tg --out ${m}_x$k
    gt ${m}_x$k
  done
  b=gt_p4_$n; [ -f .tmp_v6/cache/boundary_oof_gt_p4_${n}_ns004.pkl ] && b=gt_p4_${n}_ns004
  bash $K/dai.sh $b gt_p4_${m}_s1en gt_p4_${m}_xf1p gt_p4_${m}_xft
done
