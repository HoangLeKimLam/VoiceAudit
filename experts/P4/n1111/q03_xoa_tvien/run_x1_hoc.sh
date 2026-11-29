#!/usr/bin/env bash
# q03 X1 hoc 5 fold (GPU) -> cong (chi bao) -> gop -> experts/P4/oof/q03x1_<nen>.pkl
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT"
export HF_HOME=/data/work/longvnm/local/VoiceAudit_dl/.cache/hf OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=".venv/bin/python -W ignore"; K=experts.P4.n1111.q03_xoa_tvien.x1; CD=experts/P4/cache/n1111_q03_xoa_tvien/x1
for f in 0 1 2 3 4; do [ -f $CD/pred_f$f.npy ] || $PY -m $K hoc --fold $f > $CD/hoc_f$f.log 2>&1; tail -1 $CD/hoc_f$f.log; done
$PY -m $K cong > $CD/cong.log 2>&1; cat $CD/cong.log
$PY -m $K gop > $CD/gop.log 2>&1; cat $CD/gop.log
touch $CD/hoc.xong; echo HET
