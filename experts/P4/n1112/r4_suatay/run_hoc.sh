#!/usr/bin/env bash
# r4_suatay L1 A1-r4: hoc 5 fold (GPU) -> x0 (cot 1 en) -> buoc 0 (a) AUC dev goc -> chong tren mophong (proxy, duoc chon) -> buoc 0 (b)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT"
export HF_HOME=/data/work/longvnm/local/VoiceAudit_dl/.cache/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
PY=".venv/bin/python -X utf8 -B -W ignore"; D=experts/P4/n1112/r4_suatay
for f in 0 1 2 3 4; do [ -f experts/P4/cache/n1112_r4_suatay/a1r4/m_f$f.pt ] || $PY $D/hoc.py hoc --fold $f; done
$PY $D/hoc.py x0
$PY $D/hoc.py buoc0
export R4_TAG=_a1r4
$PY $D/nen.py suy --bo p4_suatay_mophong --gpu
$PY $D/nen.py gopdev
$PY $D/nen.py gop --bo p4_suatay_mophong
$PY $D/nen.py cham --bo p4_suatay_mophong --out experts/P4/cache/n1112_r4_suatay/cham_p4_suatay_mophong_a1r4.md
echo HET
