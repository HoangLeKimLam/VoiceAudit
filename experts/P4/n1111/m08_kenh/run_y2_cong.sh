#!/usr/bin/env bash
# m08_kenh y 2 cong fold 0 (luat co dinh trong lanes/P4/nghien_cuu_1111/m08_kenh.md §6, ma: cong_on.py). DAT -> xep 50_ + 30_; TRUOT -> CONTEXT, rc 0
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; M=experts/P4/n1111/m08_kenh; H=experts/P4/dem/hang; OUT=experts/P4/dem/N1111_M08_KENH.md; L=experts/P4/dem/log
bash $M/run_y2_fold.sh 0 0 || exit 1
FT_MEM_FRAC=0.30 $PY -X utf8 $M/cong_on.py --ref ft4v --tag m08on --out $OUT > $L/m08_cong_on.log 2>&1; rc=$?
cat $L/m08_cong_on.log
if [ $rc = 0 ]; then
  for s in 0 1; do for f in 0 1 2 3 4; do [ $s = 0 ] && [ $f = 0 ] && continue
    printf '# ETA: 120\n# GPU: 4500\n# m08_kenh y 2: FT-4v + on rong, fold %s seed %s (hoc + eval + chambo)\nbash experts/P4/n1111/m08_kenh/run_y2_fold.sh %s %s\n' $f $s $f $s > $H/cho/50_m08_kenh_y2_s${s}_f$f.job
  done; done
  cat > $H/cho/30_m08_kenh_g_y2_cham.job <<'JOB'
# ETA: 240
# GPU: 0
# DEP: for t in m08on m08ons1; do for f in 0 1 2 3 4; do [ -f experts/P4/cache/n1111_m08_kenh/y2_${t}_f$f.xong ] || exit 1; done; done
# m08_kenh y 2 cham: ft3_ghep + ghep_bo -> cham_bo_moi --cham-nat (3 bo T4.5) -> ghep_thu 0,2 / 0,5 / 1 / 2 % + bao (b)(b1) -> T4.5 -> N1111_M08_KENH.md + CONTEXT
bash experts/P4/n1111/m08_kenh/run_y2_cham.sh
JOB
  echo "CONG DAT -> da xep 9 job 50_ + 30_m08_kenh_g_y2_cham"
else
  { echo "m08_kenh ý 2 (FT-4v + ngân hàng ồn rộng, m08on) cổng fold 0 TRƯỢT (job tự ghi) — $OUT:"; grep -E "Cổng|^\| (vi|en) " $L/m08_cong_on.log | head -12; } \
    | $PY experts/P4/dem/ghi_context.py "§34 m08_kenh ý 2 cổng TRƯỢT (tự ghi)" "FT-4v + ồn rộng không qua cổng fold 0; dừng" > /dev/null
  echo "CONG TRUOT -> dung"
fi
