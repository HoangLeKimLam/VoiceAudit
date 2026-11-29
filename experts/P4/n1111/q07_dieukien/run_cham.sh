#!/usr/bin/env bash
# q07 Y1 CHAM (sau 10 fold): tach -> gop (a1aug, zipaug, zipwhaug) -> ghep_thu @ 0,5 % 3 nen, so DUNG seed voi ban goc (m01 A1 / A2Z)
# -> cham_dk (GPU) + T4.5 (chi do) -> cong dat truoc -> experts/P4/dem/N1111_Q07_AUG.md + CONTEXT
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
export HF_HOME=/data/work/longvnm/local/VoiceAudit_dl/.cache/hf OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=".venv/bin/python -W ignore"; K=experts.P4.n1111.q07_dieukien.aug; RS="bash .tmp_v6/wf/run_serial.sh"; Q7=experts/P4/cache/n1111_q07_dieukien; OUT=experts/P4/dem/N1111_Q07_AUG.md
{ echo "# N1111 q07 Ý 1 — A1 (whisper) / A2 (Zipformer) học lại với tăng cường ồn (m08 on/train, SNR 5–20) + kênh app (k04), gộp muộn vi (job tự ghi, $(date '+%d/%m %H:%M'))"
  echo "Kế hoạch / cổng: lanes/P4/nghien_cuu_1111b/q07_dieukien.md §4 Ý 1. Bảng ứng viên nhân đôi (gốc + 1 bản điều kiện / tệp), 2 epoch, tag q07. KHÔNG học / chọn trên p4_dieukien / p4_dieukien_kenh / m08_dieukien2 (chỉ đo)."
  echo; grep -h "^sinh:" $Q7/sinh.log; for t in a1 zip; do for f in 0 1 2 3 4; do echo "- $t: $(tail -1 $Q7/hoc_${t}_f$f.log)"; done; done; } > $OUT
$PY -m $K tach > $Q7/tach.log 2>&1 || { echo "tach LOI" >> $OUT; exit 1; }; { echo; cat $Q7/tach.log; } >> $OUT
$PY -m $K gop > $Q7/gop.log 2>&1 || { echo "gop LOI" >> $OUT; exit 1; }
echo -e "\n## 7a / 7b @ 0,5 %/kênh (ghep_thu --f03 0.005), so đúng seed nền; (b) = vi không VSS, (b1) = en" >> $OUT
for n in vft4v vft4vs1 vft4vs2; do
  for arm in m01_nen_vi_$n m01_a2z_zipwh_$n q07_a1aug_$n q07_zipaug_$n q07_zipwhaug_$n; do
    g=p4_${arm}_ns005; f=experts/P4/oof/$arm.pkl
    [ -f .tmp_v6/results/ghep_thu_$g.md ] || $RS $PY -m v6.product.ghep_thu --name $g --col ghep=$f:0 --col xoa=$f:1 --f03 0.005 --freg 0.005 --fh 0.0025 > $Q7/gt_$g.log 2>&1 || { echo "ghep_thu $g LOI" >> $OUT; exit 1; }
  done
  for bnd in gt_p4_${n}_ns005 gt_p4_m01_nen_vi_${n}_ns005 gt_p4_q07_a1aug_${n}_ns005 gt_p4_m01_a2z_zipwh_${n}_ns005 gt_p4_q07_zipwhaug_${n}_ns005 gt_p4_q07_zipaug_${n}_ns005; do
    { echo; echo "### $bnd @ 0,5 %"; $RS $PY -X utf8 -B experts/P4/bao_3_dong.py --bound $bnd --f03 0.005 2>/dev/null | grep -E "^\| \(b\)"; $RS $PY -X utf8 -B experts/P4/bao_3_dong_en.py --bound $bnd --f03 0.005 2>/dev/null | grep -E "^\| \(b1\)"; } >> $OUT
  done
done
$PY -m $K cham_dk > $Q7/cham_dk.log 2>&1 || { echo "cham_dk LOI" >> $OUT; exit 1; }
$PY -m $K t45 > $Q7/t45.log 2>&1 || { echo "t45 LOI" >> $OUT; exit 1; }
{ echo; echo "## T4.5 ghép vi (CHỈ ĐO): × = bắt dk / bắt gốc, gộp 3 nền, ngưỡng 0,5 % tệp thật gốc riêng từng bản; vu oan = tổng tệp thật dk có dòng 03"; cat $Q7/t45.md; } >> $OUT
KQ=$($PY - <<'P'
import pickle
L = open("experts/P4/dem/N1111_Q07_AUG.md", encoding="utf-8").read().split("\n### ")[1:]
r = {}
for blk in L:
    ten = blk.split(" @")[0]; rows = blk.split("\n")
    b = [l for l in rows if l.startswith("| (b) ")]; e = [l for l in rows if l.startswith("| (b1)")]
    if b and e:
        c = [x.strip() for x in b[0].strip().strip("|").split("|")]; d = [x.strip() for x in e[0].strip().strip("|").split("|")]
        r[ten] = (int(c[1].split("/")[0]), float(c[-2]), float(c[-1]), float(d[-2]))
cnt = pickle.load(open("experts/P4/cache/n1111_q07_dieukien/t45.pkl", "rb"))
NS = ("vft4v", "vft4vs1", "vft4vs2")
def x(b, dks):
    v = []
    for bo, c in dks:
        for op in ("thay", "chen"):
            g = [cnt.get((bo, c, b, n, "goc", op), [0, 0]) for n in NS]; d = [cnt.get((bo, c, b, n, "dk", op), [0, 0]) for n in NS]
            G, D = sum(a[0] for a in g), sum(a[0] for a in d); nG, nD = sum(a[1] for a in g), sum(a[1] for a in d)
            if G and nD:
                v.append((D / nD) / (G / nG))
    return sum(v) / len(v) if v else float("nan")
KEN = [("m08_dieukien2", c) for c in ("on10b", "on10c", "app_zalo_tin_nhan", "app_goi_ghi_lai")]; VA = [("p4_dieukien", "vang03")]
out = []
for ten, goc, moi in (("A1 whisper", "m01_nen_vi_", "q07_a1aug_"), ("A2 zip + whisper", "m01_a2z_zipwh_", "q07_zipwhaug_")):
    try:
        B = [r[f"gt_p4_{goc}{n}_ns005"] for n in NS]; N = [r[f"gt_p4_{moi}{n}_ns005"] for n in NS]
    except KeyError as k:
        out.append(f"{ten}: thiếu {k}"); continue
    tb0, tb1 = sum(a[1] for a in B) / 3, sum(a[1] for a in N) / 3
    c7 = tb1 >= tb0 - 0.01 and all(n[1] >= b[1] - 0.02 for b, n in zip(B, N)) and all(n[0] <= b[0] + 1 for b, n in zip(B, N))
    bg, bm = ("a1", "a1aug") if ten.startswith("A1") else ("zipwh", "zipwhaug")
    k0, k1, v0, v1 = x(bg, KEN), x(bm, KEN), x(bg, VA), x(bm, VA)
    c45 = k1 >= k0 + 0.03 and v1 >= v0 - 0.02
    out.append(f"{ten}: {'ĐẠT' if c7 and c45 else 'BẠI'} — 7a vi " + "/".join(f"{n[1]:.3f}" for n in N) + f" (TB {tb1:.3f}; bản gốc {tb0:.3f}) [{'đạt' if c7 else 'bại'}]; vu oan (b) "
               + "/".join(str(n[0]) for n in N) + " (gốc " + "/".join(str(b[0]) for b in B) + f"); T4.5 ghép vi TB on10b/c+zalo+gọi (m08) ×{k1:.2f} (gốc ×{k0:.2f}), vang03 ×{v1:.2f} (gốc ×{v0:.2f}) [{'đạt' if c45 else 'bại'}]; 7b vi TB "
               + f"{sum(n[2] for n in N) / 3:.3f}; 7a en " + "/".join(f"{n[3]:.3f}" for n in N))
print(" || ".join(out))
P
)
{ echo; echo "## CỔNG Ý 1 (đặt trước, q07_dieukien.md §4): 7a vi TB ≥ bản gốc − 0,01, không seed nào < gốc − 0,02, vu oan (b) ≤ gốc + 1 / seed; VÀ T4.5 ghép vi (thay + chèn, gộp 3 nền) TB trên on10b / on10c / zalo / gọi của m08_dieukien2 ≥ gốc + 0,03, vang03 không tụt > 0,02 (chỉ đo, không chỉnh λ / ngưỡng)"; echo "$KQ" | sed 's/ || /\n/g' | sed 's/^/- /'; } >> $OUT
{ echo "q07 Ý 1 (A1 / A2 học lại với tăng cường điều kiện) chấm xong (job tự ghi, Claude chưa đọc lại) — $OUT:"; grep -E "^- |^tach" $OUT | head -20; } \
  | $PY experts/P4/dem/ghi_context.py "§34 q07 Ý 1 tăng cường điều kiện A1 / A2 (tự ghi)" "$(echo "$KQ" | cut -c1-600)" > /dev/null
echo HET
