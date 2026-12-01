#!/bin/bash
# E1 (chi kho cu) chay lai qua train.py cua E3 de co diem OOF tren bo moi (ttsmulti + cong cu de danh) -> so voi E4 bang do_moi.py
cd "$(dirname "$(readlink -f "$0")")/../../.."
export OMP_NUM_THREADS=4
P5_TAG=_e1lai P5_E3_SETS=none nice -n 15 taskset -c 0-3 .venv/bin/python experts/P5/e3_moi/train.py > experts/P5/e3_moi/train_e1lai.log 2>&1 || exit 1
for s in _e1lai _e4 _e5; do echo "=== $s"; nice -n 15 .venv/bin/python experts/P5/e3_moi/do_moi.py --suf $s; done > experts/P5/e3_moi/do_moi_so_sanh.md 2>&1
echo XONG >> experts/P5/e3_moi/train_e1lai.log
