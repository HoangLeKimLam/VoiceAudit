#!/usr/bin/env bash
# q03 X1 cham (CPU): ghep_thu @ 0,5 % 3 nen q03x1 + bao (b)/(b1) f03 0,2-2 % so DUNG seed nen STACK (m01_nen_vi_<n>) va X0 (q03x0_<n>, neu da co)
# -> STACK (kenh_cap_dai) -> cong §7 (cung luat X0) -> N1111_Q03_X1.md + CONTEXT (tu ghi)
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=.venv/bin/python; RS="bash .tmp_v6/wf/run_serial.sh"; CD=experts/P4/cache/n1111_q03_xoa_tvien/x1; OUT=experts/P4/dem/N1111_Q03_X1.md; D=experts/P4/n1111/q03_xoa_tvien
{ echo "# N1111 q03 X1 — Zipformer-vi tinh chỉnh ĐA NHIỆM (đầu ghép + đầu XOÁ), đầu xoá làm thành viên kênh xoá, gộp muộn λ = 0,5 đặt trước (job tự ghi, $(date '+%d/%m %H:%M'))"
  echo "vi: z(X1); en: (z(A1 whisper mượn) + z(X1)) / 2. Chỉ đổi cột 1 của m01_nen_vi_<nền>. Đề xuất + cổng: lanes/P4/nghien_cuu_1111b/q03_xoa_tvien.md §4 X1, §7."
  for f in 0 1 2 3 4; do tail -1 $CD/hoc_f$f.log; done; echo; echo "## Fold 0 mức ứng viên (chỉ báo)"; grep "^|" $CD/cong.log; grep "^gop" $CD/gop.log; echo
  echo "## bao_3_dong (b) vi / bao_3_dong_en (b1) theo f03 — nền = gt_p4_m01_nen_vi_<n>_ns005, X1 = gt_p4_q03x1_<n>_ns005, X0 = gt_p4_q03x0_<n>_ns005 (nếu có)"; } > $OUT
$RS bash $D/cham_trong_x1.sh >> $OUT 2> $CD/cham.err || { echo "cham LOI (xem $CD/cham.err)" >> $OUT; exit 1; }
$RS $PY -X utf8 -B -m experts.P4.n1111.m05_req10.kenh_cap_dai bao --seeds q03x1_vft4v q03x1_vft4vs1 q03x1_vft4vs2 \
  --khong-dai --khong-dk --out experts/P4/dem/N1111_Q03_X1_STACK.md > $CD/stack.log 2>&1 || echo "kenh_cap_dai LOI (xem $CD/stack.log)" >> $OUT
$PY -X utf8 $D/cong_x1.py >> $OUT
{ echo "q03 X1 chấm xong (do job tự ghi, Claude chưa đọc lại) — $OUT:"; grep -E "^## CỔNG|^\| fold 0|^\| vft4v|^Δ X1" $OUT | head -30; } \
  | $PY experts/P4/dem/ghi_context.py "§35 q03 X1 đầu xoá Zipformer (tự ghi)" "$(grep -E '^## CỔNG' $OUT | head -1)" > /dev/null
echo HET
