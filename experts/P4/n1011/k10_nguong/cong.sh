#!/usr/bin/env bash
# k10_nguong: cong (danh_gia chon) -> qua: tao job 30_k10_nguong_cham ; truot: tu ghi CONTEXT va dung.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; RS="bash .tmp_v6/wf/run_serial.sh"; K=experts/P4/n1011/k10_nguong; S=experts/P4/cache/n1011_k10_nguong; H=experts/P4/dem/hang
mkdir -p $S
$PY -X utf8 $K/danh_gia.py chon > $S/chon.log 2>&1 || { echo "chon LOI"; tail -20 $S/chon.log; exit 1; }
tail -3 $S/chon.log
{ echo; echo "## Việc 2 — vu oan trên tệp thật vi (bảng in bởi am_vi)"; echo
  echo "LƯU Ý: YODAS2 (p4_that_ngoai_yodas2) là tập HỌC của Y (theo fold người nói) VÀ là bộ báo vu oan; số yodas2 của Y không phải ngoài mẫu theo kho. Bộ tệp thật vi KHÔNG dùng để học: p4_tepdai_dev_vi, p4_that_ngoai_datahive (chỉ có trong log am2 / ams1)."
  for j in am am2 ams1; do f=$H/log/10_k10_nguong_$j.log; [ -f $f ] && { echo; echo "### $j"; grep -E "^\| " $f; }; done; } >> experts/P4/dem/N1011_K10_NGUONG.md
if grep -q "^WIN NONE" $S/chon.log; then
  { echo "k10_nguong cổng KHÔNG qua (do script tự ghi, Claude chưa đọc lại) — experts/P4/dem/N1011_K10_NGUONG.md:"; grep -E "^- |^\*\*Kết luận|^\| (base|[0-9]+) " experts/P4/dem/N1011_K10_NGUONG.md | head -40; } \
    | $PY experts/P4/dem/ghi_context.py "§32 k10_nguong gộp OOF theo đuôi (tự ghi)" "cổng trượt — xem N1011_K10_NGUONG.md" > /dev/null
  exit 0
fi
cat > $H/cho/30_k10_nguong_cham.job <<'J'
# ETA: 25
# GPU: 0
# k10_nguong: do CHINH THUC 1 lan cau hinh da khoa (cache/n1011_k10_nguong/khoa.json), moi the hien seed
bash experts/P4/n1011/k10_nguong/cham.sh
J
echo "QUA -> da xep 30_k10_nguong_cham.job"
