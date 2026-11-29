#!/usr/bin/env bash
# q07 Y1 smoke: selftest -> sinh 30 tep -> hoc A1 / A2 5 buoc (GPU) -> tach -> cham_dk 3 tep / dk -> smoke.xong
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT"
export HF_HOME=/data/work/longvnm/local/VoiceAudit_dl/.cache/hf OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=".venv/bin/python -W ignore"; K=experts.P4.n1111.q07_dieukien.aug; Q7=experts/P4/cache/n1111_q07_dieukien; S=$Q7/smoke
mkdir -p $S
$PY -m $K selftest
$PY -m $K sinh --lim 30
M01_CD=$S/hoc $PY -m experts.P4.n1111.m01_nen_vi.a1 hoc --fold 0 --tag q07 --steps 5 --bs 16
M01_CD=$S/hoc M01Z_CD=$S/hocz $PY -m experts.P4.n1111.m01_nen_vi.a2z hoc --fold 0 --tag q07 --steps 5 --bs 8
$PY -m $K tach --smoke
$PY -m $K cham_dk --smoke --lim 3
ls $S/dk | head -4
touch $Q7/smoke.xong; echo SMOKE XANH
