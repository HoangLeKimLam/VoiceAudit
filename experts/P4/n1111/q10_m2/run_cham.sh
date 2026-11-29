#!/usr/bin/env bash
# q10 M2 CHAM: $@ = thanh vien dau moi (wh / zf). AUC OOF 5 fold -> gop zipwh_m2 -> q10m2_zwx -> ghep_thu 3 seed (cot xoa q03x0) -> bao (cong nhan) -> RTF
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
export HF_HOME=/data/work/longvnm/local/VoiceAudit_dl/.cache/hf OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=".venv/bin/python -W ignore -X utf8 -B"; K=experts.P4.n1111.q10_m2.m2; RS="bash .tmp_v6/wf/run_serial.sh"; M2=experts/P4/cache/n1111_q10_m2; O=experts/P4/oof; OUT=experts/P4/dem/N1111_Q10_M2.md
S="vft4v vft4vs1 vft4vs2"
{ echo; echo "## Chạy đủ 5 fold ($(date '+%d/%m %H:%M')), đầu mới: $*"; for tv in "$@"; do for f in 1 2 3 4; do tail -1 $M2/hoc_${tv}_f$f.log; done; done; } >> $OUT
$PY -m $K cong --tv "$@" --folds 0 1 2 3 4 --nen $S > $M2/auc_oof.log 2>&1 || { echo "auc oof LOI" >> $OUT; exit 1; }
{ echo; echo "AUC OOF 5 fold (chỉ báo; cột ĐẠT/BẠI ở đây không phải cổng):"; echo; grep "^|" $M2/auc_oof.log; echo; } >> $OUT
$PY -m $K gop --moi "$@" --ten _m2 --nen $S > $M2/gop.log 2>&1 || { echo "gop LOI" >> $OUT; exit 1; }
$PY -m $K zwx --ten _m2 --ra q10m2_zwx --nen $S >> $M2/gop.log 2>&1 || { echo "zwx LOI" >> $OUT; exit 1; }
grep -E "^gop|^zwx" $M2/gop.log >> $OUT
for s in $S; do
  $RS $PY -m v6.product.ghep_thu --name p4_q10m2_zwxx0_${s}_ns005 --col ghep=$O/q10m2_zwx_$s.pkl:0 --col xoa=$O/q03x0_$s.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025 \
    > $M2/gt_$s.log 2>&1 || { echo "ghep_thu $s LOI" >> $OUT; exit 1; }
done
$RS $PY -m $K bao --out $OUT > $M2/bao.log 2>&1 || { echo "bao LOI" >> $OUT; tail -5 $M2/bao.log >> $OUT; exit 1; }
{ echo "## RTF đầu mới (CPU 1 luồng, taskset 33-39)"; echo; $PY -m $K rtf 2>&1 | grep "^RTF" | sed 's/^/- /'; } >> $OUT
echo HET
