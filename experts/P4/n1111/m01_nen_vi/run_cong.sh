#!/usr/bin/env bash
# m01 A1 CONG A-0 (m01_nen_vi.md §8): bang ung vien day du + hoc fold 0 -> AUC >= 0,84, corr <= 0,65, AUC duoi >= 0,65
# DAT: tu xep 50_m01_nen_vi_du (fold 1-4) + 30_m01_nen_vi_cham; BAI: ghi N1111 + CONTEXT, dung.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
export HF_HOME=/data/work/longvnm/local/VoiceAudit_dl/.cache/hf OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=.venv/bin/python; K=experts.P4.n1111.m01_nen_vi.a1; CD=experts/P4/cache/n1111_m01_nen_vi; OUT=experts/P4/dem/N1111_M01_NEN_VI.md; HC=experts/P4/dem/hang/cho
mkdir -p $CD
echo "# N1111 m01_nen_vi — A1: whisper-small 6 tầng tinh chỉnh, cửa sổ ±0,6 s quanh ứng viên ghép, gộp muộn ngoài HGB, chỉ vi ($(date '+%d/%m %H:%M'), job tự ghi)" > $OUT
[ -f $CD/ung.pkl ] && [ -f $CD/mel.npy ] || $PY -m $K ung > $CD/ung.log 2>&1 || { echo "ung LOI" >> $OUT; exit 1; }
tail -1 $CD/ung.log >> $OUT
$PY -m $K hoc --fold 0 > $CD/hoc_f0.log 2>&1 || { echo "hoc f0 LOI" >> $OUT; exit 1; }
tail -1 $CD/hoc_f0.log >> $OUT
$PY -m $K cong > $CD/cong.log 2>&1 || { echo "cong LOI" >> $OUT; exit 1; }
{ echo; echo "## Cổng A-0 (đặt trước: AUC ứng viên ≥ 0,84 · corr ≤ 0,65 · AUC đuôi ≥ 0,65)"; grep "^|" $CD/cong.log; } >> $OUT
if grep -q CONG_OK $CD/cong.log; then
  printf '# ETA: 45\n# GPU: 2500\n# m01_nen_vi A1 chay du: hoc fold 1-4 (cong A-0 da DAT)\nset -euo pipefail\nexport HF_HOME=/data/work/longvnm/local/VoiceAudit_dl/.cache/hf OMP_NUM_THREADS=1\nfor f in 1 2 3 4; do .venv/bin/python -m %s hoc --fold $f > %s/hoc_f$f.log 2>&1; tail -1 %s/hoc_f$f.log; done\ntouch %s/du.xong\n' $K $CD $CD $CD > $HC/50_m01_nen_vi_du.job
  printf '# ETA: 70\n# GPU: 0\n# DEP: test -f %s/du.xong && test -f experts/P4/dem/hang/xong/00_m01_nen_vi_gopsmoke.job\n# m01_nen_vi A1 cham: gop 3 seed, dai duoi, ghep_thu @ 0,5 %% so dung seed nen, RTF, N1111 + CONTEXT\nbash experts/P4/n1111/m01_nen_vi/run_cham.sh\n' $CD > $HC/30_m01_nen_vi_cham.job
  echo "⇒ ĐẠT. Đã xếp 50_m01_nen_vi_du (fold 1–4, GPU) + 30_m01_nen_vi_cham." >> $OUT
else
  echo "⇒ BẠI: dừng, không chạy 5 fold." >> $OUT
  { echo "m01_nen_vi A1 cổng A-0 BẠI (do job tự ghi, Claude chưa đọc lại) — $OUT:"; grep -E "^\||^ung|^fold" $OUT; } \
    | $PY experts/P4/dem/ghi_context.py "§34 m01_nen_vi A1 cổng A-0 BẠI (tự ghi)" "whisper-small 6 tầng tinh chỉnh quanh ứng viên, gộp muộn vi: hụt cổng A-0 fold 0" > /dev/null
fi
echo HET
