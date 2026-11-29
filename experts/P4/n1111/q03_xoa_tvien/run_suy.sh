#!/usr/bin/env bash
# q03 X0 buoc 1 (GPU suy luan, khong hoc): smoke 20 tep -> ung vien cot xoa 3 nen STACK -> suy luan A1/A2Z OOF (gom fold 4 A2Z) -> gop -> oof/q03x0_<nen>.pkl
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT"
export HF_HOME=/data/work/longvnm/local/VoiceAudit_dl/.cache/hf OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=".venv/bin/python -W ignore"; K=experts.P4.n1111.q03_xoa_tvien.x0; CD=experts/P4/cache/n1111_q03_xoa_tvien; mkdir -p $CD/smoke
$PY -m $K selftest
Q03_CD=$CD/smoke $PY -m $K ung --lim 20 && Q03_CD=$CD/smoke $PY -m $K suy && echo "smoke dat"
$PY -m $K ung
$PY -m $K suy
$PY -m $K gop
touch $CD/gop.xong; echo HET
