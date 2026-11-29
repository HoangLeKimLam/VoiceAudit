#!/usr/bin/env bash
# r4_suatay buoc 1 (CHI BAO): nen ZW+X0+W+X tren p4_suatay_claude — suy CPU -> kiem dev -> gop -> cham thuoc q08
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT"
export CUDA_VISIBLE_DEVICES= HF_HOME=/data/work/longvnm/local/VoiceAudit_dl/.cache/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=".venv/bin/python -X utf8 -B -W ignore"; K=experts/P4/n1112/r4_suatay/nen.py; BO=${BO:-p4_suatay_claude}
$PY $K suy --bo $BO --thr 3
$PY $K kiem --n 300
$PY $K gop --bo $BO
$PY $K cham --bo $BO --out experts/P4/cache/n1112_r4_suatay/cham_$BO.md
echo HET
