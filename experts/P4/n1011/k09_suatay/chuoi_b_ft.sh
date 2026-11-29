#!/usr/bin/env bash
# k09 huong B buoc 1 (GPU): diem FT ft2 / ft4v / ft4vs1 tren p4_catlang_A (5 fold, OOF) -> k09_suatay_fu_<tag>_p4_catlang_A.pkl. KHONG sua khi dang chay.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT"
PY=.venv/bin/python
for t in ft2 ft4v ft4vs1; do for f in 0 1 2 3 4; do $PY experts/P4/n1011/k09_suatay/ft_catA.py chambo --tag $t --fold $f --bo p4_catlang_A; done; done
for t in ft4v ft4vs1; do $PY -m experts.P4.n1011.k09_suatay.ft_catA fu --tag $t --bo p4_catlang_A; done
echo HET
