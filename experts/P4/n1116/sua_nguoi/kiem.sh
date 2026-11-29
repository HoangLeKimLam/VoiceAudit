#!/usr/bin/env bash
# sua_nguoi: the bo + kiem_bo --moi + lockbox check -> data_labels/v6/<bo>/kiem_bo.txt; rc != 0 neu CHUA DAT.  bash experts/P4/n1116/sua_nguoi/kiem.sh <bo>  (tu KHO)
set -uo pipefail
M=data_labels/v6/$1/manifest.json; PY=".venv/bin/python -X utf8 -B -W ignore"
$PY experts/P4/n1116/sua_nguoi/sinh_nguoi.py the $1
{ date; $PY -m v6.data.kiem_bo $M --moi; r1=$?; echo "== lockbox"; $PY -m v6.data.lockbox check $M; r2=$?; echo "rc kiem_bo=$r1 lockbox=$r2"; } > data_labels/v6/$1/kiem_bo.txt 2>&1
tail -3 data_labels/v6/$1/kiem_bo.txt
grep -q "=> DAT" data_labels/v6/$1/kiem_bo.txt && grep -q "rc kiem_bo=0 lockbox=0" data_labels/v6/$1/kiem_bo.txt
