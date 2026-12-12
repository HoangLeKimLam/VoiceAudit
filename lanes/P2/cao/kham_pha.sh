#!/usr/bin/env bash
# P2 — KHAM PHA (chi metadata, chua tai am thanh) cho cac kenh moi trong lanes/P2/cao/kenh_chon_*.tsv:
#   tabs (liet ke video cua kenh) -> meta (metadata day du co giay phep, uu tien video da thay trong tim kiem CC) -> gate (cong).
# Moi lan chay python di qua run_serial va co ngan sach 9 phut nhu hang doi chung (.tmp_v6/cache/scrape_queue.sh).
# Dung: bash lanes/P2/cao/kham_pha.sh [so video / kenh, mac dinh 6]
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT" || exit 1
RS="bash $ROOT/.tmp_v6/wf/run_serial.sh"
PY=.venv/Scripts/python.exe
W=lanes/P2/cao/chi_kenh_moi.py
LOG=data/scrape/logs
PER=${1:-6}
mkdir -p "$LOG"
export PYTHONIOENCODING=utf-8

lap() {   # lap mot lenh co --budget-min cho den khi khong con bao het ngan sach; ma thoat 3 = YouTube doi xac minh -> dung han
  local tag=$1; shift
  local i=1
  while [ $i -le 20 ]; do
    $RS $PY "$@" > "$LOG/p2_${tag}_$i.log" 2>&1
    local rc=$?
    grep -v "Warn\|warn" "$LOG/p2_${tag}_$i.log" | tail -2
    if grep -qi "confirm you\|not a bot\|HTTP Error 429" "$LOG/p2_${tag}_$i.log"; then echo "[$tag] YouTube doi xac minh: DUNG"; return 3; fi
    [ $rc -ne 0 ] && { echo "[$tag] loi rc=$rc"; return $rc; }
    grep -q "het ngan sach" "$LOG/p2_${tag}_$i.log" || { echo "[$tag] xong sau $i vong"; return 0; }
    i=$((i + 1))
  done
  echo "[$tag] dung sau 20 vong"; return 5
}

lap tabs $W v6.scrape.discover tabs --lang "${P2_LANG:-vi}" --max-channels 200 --per-tab 100 --prio 3 --budget-min 9 || exit $?
CH=$($PY -c "import sys; sys.path.insert(0, 'lanes/P2/cao'); import chi_kenh_moi as M; print(' '.join('--channel ' + c for c in sorted(M.kenh_chon())))")
[ -n "$CH" ] || { echo "DUNG: danh sach kenh rong"; exit 4; }
lap meta $W v6.scrape.discover meta --lang "${P2_LANG:-vi}" --per-channel "$PER" --prefer-search $CH --budget-min 9 || exit $?
# KHONG chay 'python -m v6.scrape.gate' o day: no ghi lai gated.jsonl / gate_stats.json chung, trong khi moi buoc sau deu tinh lai cong
# trong bo nho (gate.current). Xem so video qua cong bang: python lanes/P2/cao/chi_kenh_moi.py v6.scrape.fetch --lang "${P2_LANG:-vi}" --dry-run
