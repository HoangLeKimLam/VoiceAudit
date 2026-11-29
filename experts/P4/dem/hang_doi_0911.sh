#!/usr/bin/env bash
# P4 09/11 20:50: HANG DOI duy nhat theo yeu cau nguoi dung «toi da ~300 % CPU tong, queue cac process». Chay CA script duoi taskset 3 nhan:
#   setsid nohup taskset -c 37,38,39 bash experts/P4/dem/hang_doi_0911.sh &   -> moi process con thua ke affinity => tong <= 300 %.
# Thu tu: (A) A1 cho vfd4 -> (B) FT-4v 5 fold, <= 3 job cung luc -> (C) cham FT-4v -> (D) FT-4w 5 fold, <= 3 -> (E) cham FT-4w.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY=.venv/bin/python; L=experts/P4/dem/log; Q=$L/hang_doi_0911.log; RS="bash .tmp_v6/wf/run_serial.sh"
source experts/P4/dem/gpu_chon.sh; export GPU_DOI_PHUT=600
st() { echo "[$(date '+%d/%m %H:%M:%S')] $*" >> $Q; }
st "BAT DAU (affinity $(taskset -cp $$ | awk -F': ' '{print $2}'))"
# (A) phan A1 con lai cua vfd4 (cham / ghep_thu / bao / T4.5 da xong truoc khi huy)
t=vfd4; OUT=experts/P4/dem/VFD4.md
$RS $PY -X utf8 -m experts.P4.giai_ma_hoc bao --bounds gt_p4_$t,gt_p4_fcombo --f03 0.004 --out experts/P4/dem/GIAI_MA_HOC_$t.md > $L/gmh_${t}_bao.log 2>&1 && {
  { echo; echo "## Bộ giải mã học A1 (Req 10 / 11)"; grep -E "^\|" experts/P4/dem/GIAI_MA_HOC_$t.md | head -20; } >> $OUT
  { echo "vfd4 xong (do script tự ghi, Claude chưa đọc lại) — experts/P4/dem/VFD4.md:"; grep -E "^## |\(b\)|\(b1\)|^\| (vang03|on10|app_zalo|app_goi) " $OUT | head -24; } | $PY experts/P4/dem/ghi_context.py "§29 ứng viên cuối vfd4 xong (tự ghi)" "verify_v1 + FT-4 đặc trưng @ 0,4 % + T4.5 + A1 — xem VFD4.md" > /dev/null; }
st "A vfd4 A1 xong"
chay_5fold() {   # $1 = script fold; <= 3 job cung luc, GPU theo luat lap GPU 1 truoc
  for f in 0 1 2 3 4; do
    while [ $(jobs -rp | wc -l) -ge 3 ]; do wait -n; done
    g=$(gpu_chon 2800); [ -z "$g" ] && { st "LOI het gio doi GPU $1 f$f"; continue; }
    st "$1 f$f GPU $g"; bash experts/P4/dem/$1 $f "$g" > $L/${1%.sh}_$f.nohup 2>&1 &
    sleep 120                                                   # cho VRAM len that truoc khi gpu_chon lan sau
  done
  wait
}
rm -f $L/ft3_ft4v_f?.xong $L/ft3_ft4w_f?.xong
chay_5fold run_ft4v_fold.sh; st "B FT-4v 5 fold xong"
bash experts/P4/dem/run_ft4v_cham.sh > $L/run_ft4v_cham.nohup 2>&1; st "C cham FT-4v xong"
chay_5fold run_ft4w_fold.sh; st "D FT-4w 5 fold xong"
bash experts/P4/dem/run_ft4w_cham.sh > $L/run_ft4w_cham.nohup 2>&1; st "E cham FT-4w xong"
st HET
