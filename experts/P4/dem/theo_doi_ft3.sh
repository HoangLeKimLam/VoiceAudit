#!/usr/bin/env bash
# P4 08/11: theo doi chuoi FT-3r 5 fold, TU GHI vao CONTEXT.md (luat nguoi dung: cap nhat CONTEXT lien tuc). Ghi: (1) 8 job hoc xong; (2) FT-2 xong; (3) ket qua cuoi; bat ky LOI.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
L=experts/P4/dem/log; G() { .venv/bin/python experts/P4/dem/ghi_context.py "$@"; }
da_loi=0; b1=0; b2=0
while true; do
  if [ $da_loi = 0 ] && grep -qh "LOI" $L/run_ft3_5fold.log $L/run_ft3_cuoi.log 2>/dev/null; then
    { echo "**LỖI** trong chuỗi FT-3r (do script tự ghi, Claude chưa đọc lại):"; grep -h "LOI" $L/run_ft3_5fold.log $L/run_ft3_cuoi.log 2>/dev/null | tail -5; } | G "§25 LỖI" "chuỗi FT-3r có job lỗi — xem log"; da_loi=1
  fi
  if [ $b1 = 0 ] && [ $(ls $L | grep -cE "^ft3_ft3[bd]_f[1-4]\.xong$") -ge 8 ]; then
    echo "8 job FT-3r (B, D′ × fold 1–4) học + chấm xong (do script tự ghi). Thời gian học: $(grep -h '^epoch 8/8' $L/ft3_train_ft3?_f?.log | sed 's/.*xong: loss \([0-9.]*\), \([0-9.]*\) phut.*/\2 phút/' | tr '\n' ' ')." | G "§25 tiến độ" "8 job FT-3r 5 fold xong"; b1=1
  fi
  if [ $b2 = 0 ] && [ $(ls $L | grep -cE "^ft3_ft2_f[0-4]\.xong$") -ge 5 ]; then
    echo "FT-2 eval + chambo fold 0–4 xong (do script tự ghi) → chuỗi cuối run_ft3_cuoi.sh bắt đầu dựng fuse1′." | G "§25 tiến độ" "FT-2 5 fold xong"; b2=1
  fi
  if grep -q "HET" $L/run_ft3_cuoi.log 2>/dev/null; then
    { echo "**Kết quả 5 fold FT-3r (do script tự ghi, Claude chưa đọc lại)** — bảng đủ \`experts/P4/dem/FT3_5FOLD.md\`:"; echo '```'; grep -E "^## |^\| v6nat|^\| \(" experts/P4/dem/FT3_5FOLD.md | head -40; echo '```'; } | G "§25 kết quả 5 fold" "FT-3r 5 fold: fuse1′ + verify_v1 học lại — số tự ghi"
    exit 0
  fi
  sleep 120
done
