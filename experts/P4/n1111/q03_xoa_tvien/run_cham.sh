#!/usr/bin/env bash
# q03 X0 buoc 2 (CPU): ghep_thu @ 0,5 % cho 3 nen q03x0 -> bao_3_dong (b) / (b1) dai f03 0,2-2 % so DUNG seed nen STACK (m01_nen_vi_<nen>)
# -> STACK (giai ma A1 + A2 <= 20 s) bang kenh_cap_dai -> cong §7 (q03_xoa_tvien.md) -> N1111_Q03_X0.md + CONTEXT (tu ghi)
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=.venv/bin/python; RS="bash .tmp_v6/wf/run_serial.sh"; CD=experts/P4/cache/n1111_q03_xoa_tvien; OUT=experts/P4/dem/N1111_Q03_X0.md; D=experts/P4/n1111/q03_xoa_tvien
{ echo "# N1111 q03 X0 — mượn A1 whisper + A2Z Zipformer (đã học cho ghép) làm thành viên KÊNH XOÁ, gộp muộn λ = 0,5 đặt trước (job tự ghi, $(date '+%d/%m %H:%M'))"
  echo "vi: z(A2Z); en: (z(A1) + z(A2Z)) / 2. Chỉ đổi cột 1 của m01_nen_vi_<nền> (cột ghép giữ nguyên). Đề xuất + cổng: lanes/P4/nghien_cuu_1111b/q03_xoa_tvien.md §7."
  cat $CD/suy.log 2>/dev/null | grep -E "^ung|^suy|^gop"; echo
  echo "## bao_3_dong (b) vi / bao_3_dong_en (b1) theo f03 — nền = gt_p4_m01_nen_vi_<n>_ns005, X0 = gt_p4_q03x0_<n>_ns005"
  echo "Dòng: | nền | f03 | bản | cột của bao_3_dong |"; } > $OUT
$RS bash $D/cham_trong.sh >> $OUT 2> $CD/cham.err || { echo "cham LOI (xem $CD/cham.err)" >> $OUT; exit 1; }
OMP_NUM_THREADS=1 $RS $PY -X utf8 -B -m experts.P4.n1111.m05_req10.kenh_cap_dai bao --seeds q03x0_vft4v q03x0_vft4vs1 q03x0_vft4vs2 \
  --khong-dai --khong-dk --out experts/P4/dem/N1111_Q03_X0_STACK.md > $CD/stack.log 2>&1 || echo "kenh_cap_dai LOI (xem $CD/stack.log)" >> $OUT
$PY -X utf8 $D/cong.py >> $OUT
{ echo "q03 X0 chấm xong (do job tự ghi, Claude chưa đọc lại) — $OUT:"; grep -E "^## CỔNG|^- \(|^\| (vi|en) \|" $OUT | head -30; } \
  | $PY experts/P4/dem/ghi_context.py "§35 q03 X0 thành viên kênh xoá (tự ghi)" "$(grep -E '^## CỔNG' $OUT | head -1)" > /dev/null
echo HET
