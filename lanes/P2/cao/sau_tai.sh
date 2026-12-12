#!/usr/bin/env bash
# P2 — CAC BUOC SAU KHI TAI cho kenh moi: probe -> filter -> segment -> align -> lid -> spk. Moi lan chay python qua run_serial.
#   probe / filter / segment: CPU (ffmpeg + numpy, 1 tien trinh, uu tien thap); chi xu ly tep CHUA co trong trang thai -> chi tep moi.
#   align / lid / spk: GPU qua lanes/P2/cao/chay_gpu_cao.py (can PYTHONPATH toi .cache/gpu_lib), chi kenh moi.
# KHONG chay v6.scrape.hosts / build_sets o day (chung ghi de host va bo kiem thu chung) — xem lanes/P2/cao/dung_bo.py.
# Dung: bash lanes/P2/cao/sau_tai.sh [buoc ...]   (mac dinh: probe filter segment align lid spk)
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT" || exit 1
RS="bash $ROOT/.tmp_v6/wf/run_serial.sh"
PY=.venv/Scripts/python.exe
W=lanes/P2/cao/chi_kenh_moi.py
WG=lanes/P2/cao/chay_gpu_cao.py
LOG=data/scrape/logs
MAX_STD=${MAX_STD:-30}; MAX_LONG=${MAX_LONG:-3}
mkdir -p "$LOG"
export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

lap() {   # lap lenh co --budget-min cho den khi het thong bao 'het ngan sach'
  local tag=$1; shift
  local i=1
  while [ $i -le 60 ]; do
    "$@" > "$LOG/p2_${tag}_$i.log" 2>&1
    local rc=$?
    grep -v -i "warn" "$LOG/p2_${tag}_$i.log" | tail -1 | cut -c1-200
    [ $rc -ne 0 ] && { echo "[$tag] loi rc=$rc (xem $LOG/p2_${tag}_$i.log)"; return $rc; }
    grep -q "het ngan sach" "$LOG/p2_${tag}_$i.log" || { echo "[$tag] xong sau $i vong"; return 0; }
    i=$((i + 1))
  done
  echo "[$tag] dung sau 60 vong"; return 5
}

buoc() {
  case "$1" in
    probe)   $RS nice -n 19 $PY -m v6.scrape.probe > "$LOG/p2_probe.log" 2>&1 || return $?
             tail -1 "$LOG/p2_probe.log"; echo "probe loai: $(grep -c "ok=False" "$LOG/p2_probe.log")" ;;
    filter)  lap filter $RS nice -n 19 $PY -m v6.scrape.filter --budget-min 9 ;;
    segment) $RS nice -n 19 $PY $W v6.scrape.segment --lang "${P2_LANG:-vi}" --max-std "$MAX_STD" --max-long "$MAX_LONG" > "$LOG/p2_segment.log" 2>&1 || return $?
             tail -1 "$LOG/p2_segment.log" ;;
    align)   PYTHONPATH="$ROOT/.cache/gpu_lib" lap align $RS $PY $WG v6.scrape.align --lang "${P2_LANG:-vi}" --budget-min 9 ;;
    lid)     PYTHONPATH="$ROOT/.cache/gpu_lib" lap lid $RS $PY $WG v6.scrape.lid --lang "${P2_LANG:-vi}" --threads 2 --budget-min 9 ;;
    spk)     PYTHONPATH="$ROOT/.cache/gpu_lib" lap spk $RS $PY $WG v6.scrape.spk_cluster --lang "${P2_LANG:-vi}" --max-per-channel 60 --budget-min 9 ;;
    *) echo "buoc la: probe filter segment align lid spk"; return 2 ;;
  esac
}

[ $# -eq 0 ] && set -- probe filter segment align lid spk
for b in "$@"; do
  echo "== $b $(date +%H:%M:%S)"
  buoc "$b" || { echo "DUNG o buoc $b"; exit 1; }
done
echo "== xong $(date +%H:%M:%S)"
