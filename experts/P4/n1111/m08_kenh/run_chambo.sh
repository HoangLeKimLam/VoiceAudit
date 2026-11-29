#!/usr/bin/env bash
# m08_kenh buoc c (GPU): diem FT dung rieng 5 fold (OOF theo nguoi noi) cua mot tag tren m08_dieukien2. Dung: run_chambo.sh <tag>
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; export FT_MEM_FRAC=0.30
for f in 0 1 2 3 4; do $PY experts/P4/ft3.py chambo --fold $f --tag $1 --bo m08_dieukien2 || { echo "chambo $1 f$f LOI"; exit 1; }; done
echo "CHAMBO $1 XONG"
