#!/usr/bin/env bash
# m04_xoa_dulieu PILOT fold 0 seed 0: hoc m04ab -> eval/chambo -> cong 1 (gate_f0.py). DAT -> tu xep 50_ f1..f4 + 30_ cham s0; TRUOT -> ghi CONTEXT, dung.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; K=experts/P4/n1111/m04_xoa_dulieu; C=experts/P4/cache/n1111_m04_xoa_dulieu; H=experts/P4/dem/hang/cho; OUT=experts/P4/dem/N1111_M04_XOA_DULIEU.md
bash $K/run_fold.sh 0 0 || exit 1
OMP_NUM_THREADS=1 $PY -X utf8 $K/gate_f0.py --tag m04ab --ref ft4v --out $OUT > $C/cong1.log 2>&1; rc=$?
cat $C/cong1.log
if [ $rc = 0 ]; then
  for f in 1 2 3 4; do printf '# ETA: 230\n# GPU: 2400\n# m04_xoa_dulieu seed 0 fold %s: FT-4v + buoc 0 + B (hoc + eval + chambo)\nbash experts/P4/n1111/m04_xoa_dulieu/run_fold.sh %s 0\n' $f $f > $H/50_m04_xoa_dulieu_f$f.job; done
  printf '# ETA: 180\n# GPU: 0\n# DEP: for f in 0 1 2 3 4; do [ -f experts/P4/cache/n1111_m04_xoa_dulieu/fold_m04ab_f$f.xong ] || exit 1; done\n# m04_xoa_dulieu cham seed 0 + cong 2\nbash experts/P4/n1111/m04_xoa_dulieu/cham.sh 0\n' > $H/30_m04_xoa_dulieu_cham_s0.job
  kl="cổng 1 ĐẠT → đã tự xếp 50_m04_xoa_dulieu_f1..f4 + 30_m04_xoa_dulieu_cham_s0"
elif [ $rc = 3 ]; then kl="cổng 1 TRƯỢT → dừng, không chạy 5 fold"
else exit $rc; fi
{ echo "m04_xoa_dulieu pilot fold 0 (do job tự ghi, Claude chưa đọc lại) — $kl. experts/P4/dem/N1111_M04_XOA_DULIEU.md:"; grep -E "^\| (yếu|mạnh|trong)|^- " $C/cong1.log; } \
  | $PY experts/P4/dem/ghi_context.py "§34 m04_xoa_dulieu cổng 1 pilot (tự ghi)" "$kl" > /dev/null
