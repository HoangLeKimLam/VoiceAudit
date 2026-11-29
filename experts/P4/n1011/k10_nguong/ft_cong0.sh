#!/usr/bin/env bash
# k10_nguong: fold 0 + cong (ft_cong0.py). QUA -> tu xep 4 fold con lai (GPU) + 70_k10_nguong_ftz_cham ; TRUOT -> ghi ly do + tu ghi CONTEXT, rc 0.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; K=experts/P4/n1011/k10_nguong; S=experts/P4/cache/n1011_k10_nguong; H=experts/P4/dem/hang; OUT=experts/P4/dem/N1011_K10_NGUONG.md
export HF_HOME=/data/work/longvnm/local/VoiceAudit_dl/.cache/hf FT_MEM_FRAC=0.30
bash $K/ft_fold.sh 0 || exit 1
NG="p4_that_ngoai_yodas2 p4_tepdai_dev_vi p4_that_ngoai_datahive"
$PY $K/cham_ngoai.py --tag k10ft4vy --fold 0 --bo $NG > $S/ft/ngoai_k10_f0.log 2>&1 || { tail $S/ft/ngoai_k10_f0.log; exit 1; }
$PY $K/cham_ngoai.py --tag ft4v --fold 0 --bo $NG > $S/ft/ngoai_ft4v_f0.log 2>&1 || { tail $S/ft/ngoai_ft4v_f0.log; exit 1; }
$PY -X utf8 $K/ft_cong0.py > $S/ft/cong0.md 2>&1 || { cat $S/ft/cong0.md; exit 1; }
{ echo; echo "## FT-4v + âm khó YouTube vi (k10ft4vy) — cổng fold 0 ($(date '+%d/%m %H:%M'); FT dùng riêng, ngưỡng nội fold 0)"; echo
  echo "Nhánh FT KHÔNG học p4_that_ngoai_yodas2 (âm thêm = 60 tệp thật p4_hoc_tepdai_vi, dung_am.py) ⇒ yodas2 / tepdai_dev_vi / datahive là bộ tệp thật vi ngoài mẫu."; echo
  cat $S/ft/cong0.md; } >> $OUT
cat $S/ft/cong0.md
if grep -q "CONG QUA" $S/ft/cong0.md; then
  for f in 1 2 3 4; do printf '# ETA: 80\n# GPU: 3500\n# k10_nguong FT-4v + am kho vi fold %s (tu xep boi cong fold 0)\nbash experts/P4/n1011/k10_nguong/ft_fold.sh %s\n' $f $f > $H/cho/70_k10_nguong_ft$f.job; done
  printf '# ETA: 60\n# GPU: 0\n# DEP: for f in 0 1 2 3 4; do [ -f %s/ft/k10ft4vy_f$f.xong ] || exit 1; done\n# k10_nguong: verify tren FT moi + dai duoi + do chinh thuc 1 lan + T4.5\nbash experts/P4/n1011/k10_nguong/ft_cham.sh\n' $S > $H/cho/70_k10_nguong_ftz_cham.job
  echo "QUA -> da xep 70_k10_nguong_ft1..4 + 70_k10_nguong_ftz_cham"
else
  { echo "k10_nguong FT-4v + âm khó vi: cổng fold 0 TRƯỢT (do script tự ghi, Claude chưa đọc lại):"; grep -E "^\| (vi|en|p4_)|Δ TPR" $S/ft/cong0.md; } \
    | $PY experts/P4/dem/ghi_context.py "§32 k10_nguong FT-4v + âm khó vi (tự ghi)" "cổng fold 0 trượt — xem N1011_K10_NGUONG.md" > /dev/null
  echo "TRUOT -> dung"
fi
