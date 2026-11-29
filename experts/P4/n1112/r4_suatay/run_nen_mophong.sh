#!/usr/bin/env bash
# r4_suatay: NEN tren proxy p4_suatay_mophong (duoc chon) + kiem gopdev TAG "" trung q02_zwx / q03x0 tren MOI tep dev
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT"
export CUDA_VISIBLE_DEVICES= HF_HOME=/data/work/longvnm/local/VoiceAudit_dl/.cache/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
PY=".venv/bin/python -X utf8 -B -W ignore"; D=experts/P4/n1112/r4_suatay
$PY $D/nen.py suy --bo p4_suatay_mophong --thr 3
$PY $D/nen.py gop --bo p4_suatay_mophong
$PY $D/nen.py cham --bo p4_suatay_mophong --out experts/P4/cache/n1112_r4_suatay/cham_p4_suatay_mophong.md
$PY $D/nen.py gopdev
echo HET
