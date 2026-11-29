#!/usr/bin/env bash
# P4 10/11 12:20: HANG DOI S1 + S2 (luat <= 400 % CPU: chay duoi taskset -c 36-39, chung nhom nhan voi hang_doi_1011.sh)
#   setsid nohup taskset -c 36-39 bash experts/P4/dem/hang_doi_1011b.sh &
# (1) S2 soup ft4v+ft4w: 5 fold tuan tu (khong hoc, chi eval + chambo, GPU) + chuoi cham nen  (2) S1 hieu chuan tang tep tren vft4v, w 1,0 / 0,5 (CPU)
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY=.venv/bin/python; L=experts/P4/dem/log; Q=$L/hang_doi_1011b.log; RS="bash .tmp_v6/wf/run_serial.sh"
source experts/P4/dem/gpu_chon.sh; export GPU_DOI_PHUT=600
st() { echo "[$(date '+%d/%m %H:%M:%S')] $*" >> $Q; }
st "BAT DAU (affinity $(taskset -cp $$ | awk -F': ' '{print $2}'))"
setsid nohup bash experts/P4/dem/run_soup_cham.sh > $L/run_soup_cham.nohup 2>&1 < /dev/null &
( for f in 0 1 2 3 4; do g=$(gpu_chon 2800); [ -z "$g" ] && { st "LOI GPU soup f$f"; continue; }; st "soup f$f GPU $g"; bash experts/P4/dem/run_soup_fold.sh $f "$g" > $L/run_soup_fold_$f.nohup 2>&1; done; st "S2 soup 5 fold xong" ) &
OUT=experts/P4/dem/S1_HIEU_CHUAN.md
echo "# S1 — hiệu chuẩn mức điểm theo tầng tệp (hiệp biến K1) trên vft4v ($(date '+%d/%m %H:%M'))" > $OUT
{ echo; echo "## vft4v gốc @ 0,4 %"; $RS $PY -X utf8 -B experts/P4/bao_3_dong.py --bound gt_p4_vft4v_ns004 --f03 0.004 2>/dev/null | grep -E "^\| \(b\)"; $RS $PY -X utf8 -B experts/P4/bao_3_dong_en.py --bound gt_p4_vft4v_ns004 --f03 0.004 2>/dev/null | grep -E "^\| \(b1\)"; } >> $OUT
for w in 1.0 0.5; do
  n=vft4v_s1w$(printf '%02d' $(python3 -c "print(round($w*10))"))
  $PY -X utf8 experts/P4/hieu_chuan_tang.py --ban vft4v --w $w > $L/s1_$n.log 2>&1 || { st "S1 $n LOI"; continue; }
  $RS $PY -m v6.product.ghep_thu --name p4_$n --col ghep=experts/P4/oof/$n.pkl:0 --col xoa=experts/P4/oof/$n.pkl:1 --f03 0.004 --freg 0.005 --fh 0.0025 > $L/gt_$n.log 2>&1
  { echo; echo "## $n @ 0,4 %"; $RS $PY -X utf8 -B experts/P4/bao_3_dong.py --bound gt_p4_$n --f03 0.004 2>/dev/null | grep -E "^\| \(b\)"; $RS $PY -X utf8 -B experts/P4/bao_3_dong_en.py --bound gt_p4_$n --f03 0.004 2>/dev/null | grep -E "^\| \(b1\)"; grep "corr" $L/s1_$n.log; } >> $OUT
  st "S1 $n xong"
done
{ echo "S1 xong (do script tự ghi, Claude chưa đọc lại) — $OUT:"; grep -E "^## |\(b\)|\(b1\)" $OUT; } | $PY experts/P4/dem/ghi_context.py "§31 S1 hiệu chuẩn tầng tệp xong (tự ghi)" "vft4v ± S1 w 1,0 / 0,5 @ 0,4 % — xem S1_HIEU_CHUAN.md" > /dev/null
wait; st HET
