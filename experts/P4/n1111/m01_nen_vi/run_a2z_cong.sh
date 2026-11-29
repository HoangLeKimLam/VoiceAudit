#!/usr/bin/env bash
# m01 A2 CONG A-0 (dat truoc, nhu A1): fbank cua so + hoc fold 0 -> AUC ung vien >= 0,84 · corr voi vft4v <= 0,65 · AUC duoi >= 0,65
# DAT: tu xep 50_m01_a2z_du (fold 1-4, # GPU = VRAM do o fold 0 + 600) + 30_m01_a2z_cham; BAI: ghi N1111_M01_A2Z + CONTEXT, dung.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
export HF_HOME=/data/work/longvnm/local/VoiceAudit_dl/.cache/hf OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=".venv/bin/python -W ignore"; K=experts.P4.n1111.m01_nen_vi.a2z; CD=experts/P4/cache/n1111_m01_nen_vi/a2z; OUT=experts/P4/dem/N1111_M01_A2Z.md; HC=experts/P4/dem/hang/cho
echo "# N1111 m01 A2 — Zipformer-vi (VietASR 70k giờ, Apache-2.0) tinh chỉnh, cửa sổ ±1,0 s quanh ứng viên ghép, gộp muộn ngoài HGB, chỉ vi ($(date '+%d/%m %H:%M'), job tự ghi)" > $OUT
echo "Bảng ứng viên / nhãn / fold dùng chung với A1 (cache/n1111_m01_nen_vi/ung.pkl). λ = 0,5 mỗi thành viên (đặt trước)." >> $OUT
[ -f $CD/fb.npy ] || $PY -m $K fb > $CD/fb.log 2>&1 || { echo "fb LOI" >> $OUT; exit 1; }
tail -1 $CD/fb.log >> $OUT
$PY -m $K hoc --fold 0 > $CD/hoc_f0.log 2>&1 || { echo "hoc f0 LOI" >> $OUT; tail -5 $CD/hoc_f0.log >> $OUT; exit 1; }
grep -E "^nap|^fold" $CD/hoc_f0.log >> $OUT
$PY -m $K cong > $CD/cong.log 2>&1 || { echo "cong LOI" >> $OUT; exit 1; }
{ echo; echo "## Cổng A-0 (đặt trước: AUC ứng viên ≥ 0,84 · corr ≤ 0,65 · AUC đuôi ≥ 0,65)"; grep "^|" $CD/cong.log; } >> $OUT
if grep -q CONG_OK $CD/cong.log; then
  V=$(grep -o "VRAM dinh [0-9]*" $CD/hoc_f0.log | grep -o "[0-9]*$"); V=$(( ${V:-3000} + 600 ))
  printf '# ETA: 40\n# GPU: %s\n# m01 A2 chay du: hoc fold 1-4 Zipformer-vi (cong A-0 da DAT; GPU = VRAM do fold 0 + 600)\nset -euo pipefail\nexport HF_HOME=/data/work/longvnm/local/VoiceAudit_dl/.cache/hf OMP_NUM_THREADS=1\nfor f in 1 2 3 4; do .venv/bin/python -W ignore -m %s hoc --fold $f > %s/hoc_f$f.log 2>&1; tail -1 %s/hoc_f$f.log; done\ntouch %s/du.xong\n' $V $K $CD $CD $CD > $HC/50_m01_a2z_du.job
  printf '# ETA: 90\n# GPU: 0\n# DEP: test -f %s/du.xong\n# m01 A2 cham: gop zip / zip+whisper 3 seed, dai duoi, ghep_thu @ 0,5 %% so dung seed nen, RTF A1+A2, N1111_M01_A2Z + CONTEXT\nbash experts/P4/n1111/m01_nen_vi/run_a2z_cham.sh\n' $CD > $HC/30_m01_a2z_cham.job
  echo "⇒ ĐẠT. Đã xếp 50_m01_a2z_du (fold 1–4, GPU $V MiB) + 30_m01_a2z_cham." >> $OUT
else
  echo "⇒ BẠI: dừng, không chạy 5 fold." >> $OUT
  { echo "m01 A2 Zipformer-vi cổng A-0 BẠI (do job tự ghi, Claude chưa đọc lại) — $OUT:"; grep -E "^\||^fb|^fold|^nap" $OUT; } \
    | $PY experts/P4/dem/ghi_context.py "§34 m01 A2 Zipformer-vi cổng A-0 BẠI (tự ghi)" "Zipformer-vi tinh chỉnh quanh ứng viên, gộp muộn vi: hụt cổng A-0 fold 0" > /dev/null
fi
echo HET
