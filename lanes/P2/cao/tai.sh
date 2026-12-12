#!/usr/bin/env bash
# P2 — TAI am thanh cho cac kenh moi (lanes/P2/cao/kenh_chon_*.tsv) qua v6.scrape.fetch, chi luong am thanh, KHONG cookie.
# Moi vong 9 phut qua run_serial nhu hang doi chung; dung han khi YouTube doi xac minh (ma thoat 3) -> cho vai gio, RATE=1M.
# RETRY=1: thu lai video da loi (vd video dang tai thi YouTube doi xac minh). TAG=b_: ten nhat ky rieng cho luot sau.
# P2_CHI_KENH=<tep ma kenh>: chi tai cho tap con kenh (luot bo sung).
# Dung: [RATE=2M] [RETRY=1] [TAG=b_] bash lanes/P2/cao/tai.sh [so video / kenh = 2] [gio toi da / kenh = 3] [giay toi da / video = 10800]
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT" || exit 1
RS="bash $ROOT/.tmp_v6/wf/run_serial.sh"
PY=.venv/Scripts/python.exe
W=lanes/P2/cao/chi_kenh_moi.py
LOG=data/scrape/logs
PER=${1:-2}; HRS=${2:-3}; DUR=${3:-10800}
mkdir -p "$LOG"
export PYTHONIOENCODING=utf-8
i=1
MAXV=${VONG:-40}   # VONG=3: mot lo nho (khoang 30 tep o 1M) roi nghi vai gio, tranh bi YouTube chan
while [ $i -le "$MAXV" ]; do
  $RS $PY $W v6.scrape.fetch --lang "${P2_LANG:-vi}" --per-channel "$PER" --max-hours-channel "$HRS" --max-gb 40 --max-dur "$DUR" \
      --religious skip --order prefer --rate "${RATE:-2M}" --budget-min 9 ${RETRY:+--retry-failed} > "$LOG/p2_fetch_${TAG:-}$i.log" 2>&1
  rc=$?
  grep "ke hoach tai" "$LOG/p2_fetch_${TAG:-}$i.log"; grep -c "^  \[" "$LOG/p2_fetch_${TAG:-}$i.log"; grep "LOI" "$LOG/p2_fetch_${TAG:-}$i.log" | head -5
  [ $rc -eq 3 ] && { echo "fetch: YouTube doi xac minh -> DUNG; chay lai sau vai gio voi RATE=1M"; exit 3; }
  [ $rc -ne 0 ] && { echo "fetch: loi rc=$rc (xem $LOG/p2_fetch_$i.log)"; exit $rc; }
  grep -q "ke hoach tai: 0 tep" "$LOG/p2_fetch_${TAG:-}$i.log" && { echo "fetch: ke hoach rong -> xong sau $i vong"; exit 0; }
  i=$((i + 1))
done
echo "fetch: dung sau $MAXV vong (con tep chua tai)"
exit 5
