#!/usr/bin/env bash
# cao_da_dang: kiem_bo --moi + lockbox check cho mot bo -> data_labels/v6/<bo>/kiem_bo.txt; rc != 0 neu CHUA DAT.
#   bash experts/P4/n1116/cao_da_dang/kiem.sh <ten_bo>     (chay tu KHO)
set -uo pipefail
M=data_labels/v6/$1/manifest.json
PY=".venv/bin/python -X utf8 -B -W ignore"
$PY -m experts.P4.n1116.cao_da_dang.the_bo $1
{ date; $PY -m v6.data.kiem_bo $M --moi; r1=$?; echo "== lockbox"; $PY -m v6.data.lockbox check $M; r2=$?; echo "rc kiem_bo=$r1 lockbox=$r2"; } 2>&1 | tee data_labels/v6/$1/kiem_bo.txt
grep -q "=> DAT" data_labels/v6/$1/kiem_bo.txt && grep -q "rc kiem_bo=0 lockbox=0" data_labels/v6/$1/kiem_bo.txt
