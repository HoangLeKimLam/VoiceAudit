#!/usr/bin/env bash
# m01 A2 CHAM: gop (zip rieng; zip + whisper A1) x 3 seed -> dai duoi vi -> ghep_thu @ 0,5 % so DUNG seed nen -> cong A-2 (nhu A1) -> RTF A1 + A2 -> N1111_M01_A2Z + CONTEXT
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
export HF_HOME=/data/work/longvnm/local/VoiceAudit_dl/.cache/hf OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=".venv/bin/python -W ignore"; K=experts.P4.n1111.m01_nen_vi.a2z; RS="bash .tmp_v6/wf/run_serial.sh"; CD=experts/P4/cache/n1111_m01_nen_vi/a2z; OUT=experts/P4/dem/N1111_M01_A2Z.md
{ echo; echo "## Chạy đủ 5 fold ($(date '+%d/%m %H:%M'))"; for f in 1 2 3 4; do tail -1 $CD/hoc_f$f.log; done; } >> $OUT
for B in zip zipwh; do $PY -m $K gop --ban $B --nen vft4v vft4vs1 vft4vs2 > $CD/gop_$B.log 2>&1 || { echo "gop $B LOI" >> $OUT; exit 1; }; grep "^gop" $CD/gop_$B.log >> $OUT; done
echo -e "\n## Dải đuôi FPR 0,2–2 % (proxy h10, vi, bootstrap người nói); A1 = m01_nen_vi_<nền>" >> $OUT
for n in vft4v vft4vs1 vft4vs2; do
  $PY -m experts.P4.n1011.k01_whisper.duoi --ref $n --arms m01_nen_vi_$n m01_a2z_zip_$n m01_a2z_zipwh_$n --json $CD/duoi_$n.json > $CD/duoi_$n.md 2>&1 || exit 1
  grep "^| ghep" $CD/duoi_$n.md >> $OUT
done
echo -e "\n## Chính thức @ 0,5 %/kênh (--f03 0.005), so đúng seed nền (nền, A1 có sẵn; zip, zip+whisper mới)" >> $OUT
for n in vft4v vft4vs1 vft4vs2; do
  for B in zip zipwh; do
    g=p4_m01_a2z_${B}_${n}_ns005; f=experts/P4/oof/m01_a2z_${B}_$n.pkl
    [ -f .tmp_v6/results/ghep_thu_$g.md ] || $RS $PY -m v6.product.ghep_thu --name $g --col ghep=$f:0 --col xoa=$f:1 --f03 0.005 --freg 0.005 --fh 0.0025 > $CD/gt_$g.log 2>&1 || { echo "ghep_thu $g LOI" >> $OUT; exit 1; }
  done
  for bnd in gt_p4_${n}_ns005 gt_p4_m01_nen_vi_${n}_ns005 gt_p4_m01_a2z_zip_${n}_ns005 gt_p4_m01_a2z_zipwh_${n}_ns005; do
    { echo; echo "### $bnd @ 0,5 %"; $RS $PY -X utf8 -B experts/P4/bao_3_dong.py --bound $bnd --f03 0.005 2>/dev/null | grep -E "^\| \(b\)"; $RS $PY -X utf8 -B experts/P4/bao_3_dong_en.py --bound $bnd --f03 0.005 2>/dev/null | grep -E "^\| \(b1\)"; } >> $OUT
  done
done
KQ=$($PY - <<'P'
L = open("experts/P4/dem/N1111_M01_A2Z.md", encoding="utf-8").read().split("\n### ")[1:]
r = {}
for blk in L:
    ten = blk.split(" @")[0]; rows = blk.split("\n")
    b = [l for l in rows if l.startswith("| (b) ")]; e = [l for l in rows if l.startswith("| (b1)")]
    if b and e:
        c = [x.strip() for x in b[0].strip().strip("|").split("|")]; d = [x.strip() for x in e[0].strip().strip("|").split("|")]
        r[ten] = (int(c[1].split("/")[0]), float(c[-2]), float(c[-1]), float(d[-2]))
ns = ("vft4v", "vft4vs1", "vft4vs2"); B = [r[f"gt_p4_{n}_ns005"] for n in ns]; out = []
for ban, pre in (("A1 whisper", "gt_p4_m01_nen_vi_"), ("A2 zip", "gt_p4_m01_a2z_zip_"), ("A1+A2 zip+whisper", "gt_p4_m01_a2z_zipwh_")):
    N = [r[f"{pre}{n}_ns005"] for n in ns]
    tb0, tb1 = sum(x[1] for x in B) / 3, sum(x[1] for x in N) / 3
    ok = (tb1 >= tb0 + 0.03 and all(n[1] >= b[1] for b, n in zip(B, N)) and all(n[0] <= b[0] + 1 for b, n in zip(B, N))
          and all(abs(n[3] - b[3]) < 0.0015 for b, n in zip(B, N)) and sum(n[2] for n in N) / 3 >= sum(b[2] for b in B) / 3 - 0.01)
    out.append(f"{ban}: A-2 {'ĐẠT' if ok else 'BẠI'} — 7a vi " + "/".join(f"{n[1]:.3f}" for n in N) + f" (TB {tb1:.3f}, nền {tb0:.3f}, Δ {tb1 - tb0:+.3f}); vu oan (b) "
               + "/".join(str(n[0]) for n in N) + " (nền " + "/".join(str(b[0]) for b in B) + "); 7b vi TB " + f"{sum(n[2] for n in N) / 3:.3f}; 7a en " + "/".join(f"{n[3]:.3f}" for n in N))
print(" || ".join(out))
P
)
{ echo; echo "## CỔNG A-2 (đặt trước, như A1, @ 0,5 %: 7a vi TB ≥ nền + 0,03, không seed nào tụt, vu oan (b) ≤ nền + 1, en (b1) 7a không đổi, 7b vi TB không tụt > 0,01)"; echo "$KQ" | sed 's/ || /\n/g' | sed 's/^/- /'; } >> $OUT
$PY -m $K rtf > $CD/rtf.log 2>&1 && { echo; echo "## RTF CPU (ngân sách P4 0,06 trên 4 nhân, A1 + A2)"; cat $CD/rtf.txt; } >> $OUT || echo "rtf LOI (xem $CD/rtf.log)" >> $OUT
{ echo "m01 A2 Zipformer-vi chấm xong (do job tự ghi, Claude chưa đọc lại) — $OUT:"; grep -E "^\| ghep|^- |^RTF A1 \+ A2|^RTF A2 theo" $OUT | head -30; } \
  | $PY experts/P4/dem/ghi_context.py "§34 m01 A2 Zipformer-vi chấm @ 0,5 % (tự ghi)" "$(echo "$KQ" | cut -c1-600)" > /dev/null
echo HET
