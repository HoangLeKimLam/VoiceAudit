#!/usr/bin/env bash
# m08_kenh buoc d (CPU): fuse1' (ghep_bo) -> verify (cham_bo_moi, qua run_serial) -> do_dieu_kien @ 0,5 % cho vft4v / vft4vs1 / vft4vs2
# -> tong.py -> experts/P4/dem/N1111_M08_KENH.md + tu ghi CONTEXT; neu kich y 2 thi xep 10_m08_kenh_e_y2_cong.job
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; RS="bash .tmp_v6/wf/run_serial.sh"; B=m08_dieukien2; M=experts/P4/n1111/m08_kenh; OUT=experts/P4/dem/N1111_M08_KENH.md
L=experts/P4/dem/log; H=experts/P4/dem/hang; CA=experts/P4/cache/n1111_m08_kenh
$PY $M/ghep_bo.py --bo $B --tag ft4v ft4vs1 ft4vs2 || exit 1
for t in ft4v ft4vs1 ft4vs2; do
  OMP_NUM_THREADS=1 $RS $PY -X utf8 -m experts.P4.cham_bo_moi --ban v$t --p6-tron $t --bo $B --jobs 1 > $L/m08_cham_v${t}_$B.log 2>&1 || { echo "cham_bo_moi v$t LOI"; exit 1; }
  $PY -X utf8 -m experts.P4.do_dieu_kien --tag m08_v$t --bo $B --oof experts/P4/oof/v$t.pkl experts/P4/oof/v${t}_$B.pkl --rescore none > $L/m08_dk_v$t.log 2>&1 || { echo "do_dieu_kien v$t LOI"; exit 1; }
done
{ echo "# N1111 m08_kenh — T4.5 đo lại: ồn KHÔNG trùng tập học FT-4v + 4 cấu hình nén P0 + tăng n ($(date '+%d/%m %H:%M'), job tự ghi)"; echo
  echo "Bộ \`$B\` (README trong data_labels/v6/$B). Ngưỡng 0,5 %/kênh (do_dieu_kien, tệp thật natvi / naten gốc fold khác)."
  for t in ft4v ft4vs1 ft4vs2; do echo; echo "### do_dieu_kien — v$t"; grep -E "^\|" experts/P4/dem/DIEU_KIEN_m08_v$t.md; done; } > $OUT
$PY -X utf8 $M/tong.py --ban vft4v vft4vs1 vft4vs2 --out $OUT > $L/m08_tong.log 2>&1 || { echo "tong LOI"; exit 1; }
cat $L/m08_tong.log
if [ -f $CA/kich_y2.txt ]; then
  cat > $H/cho/10_m08_kenh_e_y2_cong.job <<'JOB'
# ETA: 150
# GPU: 4500
# m08_kenh y 2 CONG fold 0: FT-4v + ngan hang on rong (m08on, seed 0) hoc + eval + chambo fold 0 -> cong_on.py (dev rieng) -> DAT: xep 50_ (fold 1-4 seed 0, fold 0-4 seed 1) + 30_ cham; TRUOT: ghi CONTEXT, rc 0
bash experts/P4/n1111/m08_kenh/run_y2_cong.sh
JOB
  KICH="ĐÃ xếp 10_m08_kenh_e_y2_cong (on10bc < 0,6: $(cat $CA/kich_y2.txt))"
else KICH="KHÔNG kích ý 2"; fi
{ echo "m08_kenh đo lại T4.5 trên m08_dieukien2 xong (job tự ghi, Claude chưa đọc lại) — $OUT. $KICH."; grep -E "^\| on10bc |^\| (aac_24|aac_32|opus_32|mp3_128|app_zalo_tin_nhan|app_goi_ghi_lai) |Kích" $OUT | head -20; } \
  | $PY experts/P4/dem/ghi_context.py "§34 m08_kenh đo lại T4.5 (tự ghi)" "ồn ngoài tập học + 4 nén P0 + tăng n; $KICH" > /dev/null
echo "TONG XONG"
