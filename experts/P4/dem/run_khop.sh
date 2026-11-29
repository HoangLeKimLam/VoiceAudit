#!/usr/bin/env bash
# P4 25/10 (CONTEXT §20): hoc tren du lieu «noi khop dang song» p4_hoc_khop.
#  (i)  H1 kpcombo = fcombo + them-hoc p4_hoc_khop (CPU, run_serial) -> 3 dong + T4.5 (dieu kien, kenh) + bo mo phong
#  (ii) detector chi bien v2k = goc + tang cuong (p4_hoc_bien, csm) + p4_hoc_khop (GPU 7) -> danh_gia_bien
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; L=experts/P4/dem/log; RS="bash .tmp_v6/wf/run_serial.sh"
echo $$ > $L/run_khop.pid
st() { echo "[$(date '+%d/%m %H:%M:%S')] $*" | tee -a $L/run_khop.log; }
while ps -eo args | grep -q "[t]rich_khung.py chay --bo p4_hoc_khop"; do sleep 30; done
$PY experts/P4/trich_khung.py gop --bo p4_hoc_khop 2>&1 | tail -1 | tee -a $L/run_khop.log
(
  st "(ii) v2k BAT DAU"
  CUDA_VISIBLE_DEVICES=${GPU:-7} PYTHONPATH=. OMP_NUM_THREADS=8 $PY experts/P4/hoc_bien_v2.py --tag v2k --aug --them p4_hoc_khop > $L/bien_v2k.log 2>&1 || { st "v2k loi"; exit 1; }
  PYTHONPATH=. OMP_NUM_THREADS=6 $RS $PY -X utf8 experts/P4/danh_gia_bien.py --tag v2k > $L/danh_gia_v2k.log 2>&1
  st "(ii) v2k XONG"
) &
st "(i) kpcombo BAT DAU"
export OMP_NUM_THREADS=8
$RS $PY -X utf8 -m experts.P4.cham_bo_moi --ban kpcombo --them-hoc p4_hoc_khop --cham-nat \
    --bo p4_dieukien p4_dieukien_kenh p4_xoakhop_mophong p4_khacnguoi_mophong p4_suatay_mophong p4_khacthietbi_mophong --jobs 24 > $L/cham_kpcombo.log 2>&1 || { st "kpcombo loi"; wait; exit 1; }
$RS $PY -m v6.product.ghep_thu --name p4_kpcombo --col ghep=experts/P4/oof/kpcombo.pkl:0 --col xoa=experts/P4/oof/kpcombo.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025 > $L/gt_kpcombo.log 2>&1
$RS $PY -X utf8 -B experts/P4/bao_3_dong.py --bound gt_p4_kpcombo --out experts/P4/dem/bao_3_dong_p4_kpcombo_ns3.md > $L/b3_kpcombo.log 2>&1
for b in p4_dieukien p4_dieukien_kenh; do
  $PY -X utf8 -m experts.P4.do_dieu_kien --tag kpcombo_$b --bo $b --oof experts/P4/oof/kpcombo.pkl experts/P4/oof/kpcombo_$b.pkl --rescore none > $L/dk_kpcombo_$b.log 2>&1
done
st "(i) kpcombo XONG"
wait
st "HET"
