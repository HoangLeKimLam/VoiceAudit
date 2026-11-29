#!/usr/bin/env bash
# q10 M2 CONG A-0 (dat truoc 12/11, Long): hoc fold 0 dau BAM cho wh (whisper A1) va zf (Zipformer A2) -> moi thanh vien:
# AUC ung vien vi >= dau cu - 0,005 VA AUC duoi (p vft4v >= 0,5) >= dau cu + 0,01. Thanh vien DAT -> xep 50_q10_m2_du_<tv> (fold 1-4);
# it nhat 1 DAT -> xep 30_q10_m2_cham (gop zipwh voi dau moi cho thanh vien dat, chong day du, ghep_thu 3 seed, bao, RTF). Ca hai BAI -> dung.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
export HF_HOME=/data/work/longvnm/local/VoiceAudit_dl/.cache/hf OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=".venv/bin/python -W ignore -X utf8 -B"; K=experts.P4.n1111.q10_m2.m2; M2=experts/P4/cache/n1111_q10_m2; OUT=experts/P4/dem/N1111_Q10_M2.md; HC=experts/P4/dem/hang/cho
cat > $OUT <<'H'
# N1111 Q10 M2 — đầu nhận biết biên kiểu BAM (BE + BFA) thay đầu «TB r khung» của whisper A1 và Zipformer A2, chồng ĐẦY ĐỦ (job tự ghi)

Thân, cửa sổ, bảng ứng viên / nhãn / fold (`cache/n1111_m01_nen_vi/ung.pkl`), siêu tham số học (3 epoch, lr thân 2e-5 / 5e-5, lr đầu 1e-3, seed 0): y nguyên A1 / A2. Chỉ đổi đầu: nhánh biên khung (loss phụ 0,5 · BCE, nhãn mốc ghép ±1 khung ra) + 2 khối attention 1 head d 256 có bias biên |C_i − C_j| + pool có trọng số ±200 ms + TB trái / phải / |hiệu| + max logit biên. Gộp như zipwh (λ 0,5 mỗi thành viên, đặt trước). Mã: `experts/P4/n1111/q10_m2/m2.py`.

**Cổng A-0 (đặt trước, fold 0, vi không (thật ∧ VSS), đỉnh vft4v):** mỗi thành viên — AUC ứng viên ≥ đầu cũ − 0,005 **và** AUC đuôi (p vft4v ≥ 0,5) ≥ đầu cũ + 0,01. Thành viên bại giữ đầu cũ; cả hai bại ⇒ dừng.
**Cổng nhận (đặt trước, chồng đầy đủ ZW+X0+W+X, 3 seed @ 0,5 %):** 7a vi TB ≥ đầy đủ + 0,005; không seed tụt > 0,005; vu oan (b) ghép tổng 3 seed ≤ đầy đủ + 1; 7b vi TB không tụt > 0,01; Req 10 ghép vi / en TB không tụt > 0,005. Báo kèm dải 0,2 / 1 / 2 % và RTF.

## Cổng A-0 (fold 0)
H
for tv in wh zf; do
  $PY -m $K hoc --tv $tv --fold 0 > $M2/hoc_${tv}_f0.log 2>&1 || { echo "hoc $tv f0 LOI" >> $OUT; tail -5 $M2/hoc_${tv}_f0.log >> $OUT; exit 1; }
  grep -E "^nhan|^(wh|zf) fold" $M2/hoc_${tv}_f0.log >> $OUT
done
$PY -m $K cong --tv wh zf > $M2/cong.log 2>&1 || { echo "cong LOI" >> $OUT; exit 1; }
{ echo; grep "^|" $M2/cong.log; } >> $OUT
MOI=""; DEP=""
for tv in wh zf; do
  grep -q "CONG_OK_$tv" $M2/cong.log || continue
  MOI="$MOI $tv"; V=$(grep -o "VRAM dinh [0-9]*" $M2/hoc_${tv}_f0.log | grep -o "[0-9]*$"); V=$(( ${V:-3000} + 800 )); E=$([ $tv = wh ] && echo 25 || echo 75)
  printf '# ETA: %s\n# GPU: %s\n# q10 M2: hoc fold 1-4 dau BAM %s (cong A-0 DAT; GPU = VRAM do fold 0 + 800)\nset -euo pipefail\nfor f in 1 2 3 4; do .venv/bin/python -W ignore -X utf8 -B -m %s hoc --tv %s --fold $f > %s/hoc_%s_f$f.log 2>&1; tail -1 %s/hoc_%s_f$f.log; done\ntouch %s/du_%s.xong\n' \
    $E $V $tv $K $tv $M2 $tv $M2 $tv $M2 $tv > $HC/50_q10_m2_du_$tv.job
  DEP="${DEP:+$DEP && }test -f $M2/du_$tv.xong"
done
if [ -n "$MOI" ]; then
  printf '# ETA: 60\n# GPU: 0\n# DEP: %s\n# q10 M2 cham: gop zipwh (dau moi:%s), chong day du, ghep_thu 3 seed @ 0,5 %%, bao + cong nhan, RTF\nbash experts/P4/n1111/q10_m2/run_cham.sh%s\n' \
    "$DEP" "$MOI" "$MOI" > $HC/30_q10_m2_cham.job
  echo "⇒ ĐẠT:$MOI. Đã xếp 50_q10_m2_du_* + 30_q10_m2_cham." >> $OUT
else
  echo "⇒ BẠI cả hai thành viên: dừng, không chạy 5 fold." >> $OUT
fi
echo HET
