#!/usr/bin/env bash
# m01 A1 CHAM (sau du.xong): gop 3 seed -> dai duoi vi -> ghep_thu @ 0,5 % (--f03 0.005) so DUNG seed nen -> cong A-2 -> RTF -> N1111 + CONTEXT
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
export HF_HOME=/data/work/longvnm/local/VoiceAudit_dl/.cache/hf OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=.venv/bin/python; K=experts.P4.n1111.m01_nen_vi.a1; RS="bash .tmp_v6/wf/run_serial.sh"; CD=experts/P4/cache/n1111_m01_nen_vi; OUT=experts/P4/dem/N1111_M01_NEN_VI.md
{ echo; echo "## Chạy đủ 5 fold ($(date '+%d/%m %H:%M'))"; for f in 1 2 3 4; do tail -1 $CD/hoc_f$f.log; done; } >> $OUT
$PY -m $K gop --nen vft4v vft4vs1 vft4vs2 > $CD/gop.log 2>&1 || { echo "gop LOI" >> $OUT; exit 1; }
cat $CD/gop.log >> $OUT
echo -e "\n## Dải đuôi FPR 0,2–2 % (proxy h10, vi, bootstrap người nói) — λ = 0,5 đặt trước" >> $OUT
for n in vft4v vft4vs1 vft4vs2; do
  $PY -m experts.P4.n1011.k01_whisper.duoi --ref $n --arms m01_nen_vi_$n --json $CD/duoi_$n.json > $CD/duoi_$n.md 2>&1 || exit 1
  grep "^| ghep" $CD/duoi_$n.md >> $OUT
done
echo -e "\n## Chính thức @ 0,5 %/kênh (--f03 0.005), so đúng seed nền" >> $OUT
for n in vft4v vft4vs1 vft4vs2; do
  g=p4_m01_nen_vi_${n}_ns005; f=experts/P4/oof/m01_nen_vi_$n.pkl
  $RS $PY -m v6.product.ghep_thu --name $g --col ghep=$f:0 --col xoa=$f:1 --f03 0.005 --freg 0.005 --fh 0.0025 > $CD/gt_$g.log 2>&1 || { echo "ghep_thu $n LOI" >> $OUT; exit 1; }
  for bnd in gt_p4_${n}_ns005 gt_$g; do
    { echo; echo "### $bnd @ 0,5 %"; $RS $PY -X utf8 -B experts/P4/bao_3_dong.py --bound $bnd --f03 0.005 2>/dev/null | grep -E "^\| \(b\)"; $RS $PY -X utf8 -B experts/P4/bao_3_dong_en.py --bound $bnd --f03 0.005 2>/dev/null | grep -E "^\| \(b1\)"; } >> $OUT
  done
done
read OK LY < <($PY - <<'P'
L = open("experts/P4/dem/N1111_M01_NEN_VI.md", encoding="utf-8").read().split("\n### ")[1:]
r = {}
for blk in L:
    ten = blk.split(" @")[0]; rows = blk.split("\n")
    b = [l for l in rows if l.startswith("| (b) ")]; e = [l for l in rows if l.startswith("| (b1)")]
    if b and e:
        c = [x.strip() for x in b[0].strip().strip("|").split("|")]; d = [x.strip() for x in e[0].strip().strip("|").split("|")]
        r[ten] = (int(c[1].split("/")[0]), float(c[-2]), float(c[-1]), float(d[-2]))
ns = ("vft4v", "vft4vs1", "vft4vs2"); B = [r[f"gt_p4_{n}_ns005"] for n in ns]; N = [r[f"gt_p4_m01_nen_vi_{n}_ns005"] for n in ns]
tb0, tb1 = sum(x[1] for x in B) / 3, sum(x[1] for x in N) / 3
ok = (tb1 >= tb0 + 0.03 and all(n[1] >= b[1] for b, n in zip(B, N)) and all(n[0] <= b[0] + 1 for b, n in zip(B, N))
      and all(abs(n[3] - b[3]) < 0.0015 for b, n in zip(B, N)) and sum(n[2] for n in N) / 3 >= sum(b[2] for b in B) / 3 - 0.01)
print(int(ok), "7a_vi=" + "/".join(f"{n[1]:.3f}" for n in N) + f"(TB_{tb1:.3f})_vs_" + "/".join(f"{b[1]:.3f}" for b in B) + f"(TB_{tb0:.3f});vu_oan="
      + "/".join(str(n[0]) for n in N) + "_vs_" + "/".join(str(b[0]) for b in B) + ";7b_vi=" + "/".join(f"{n[2]:.3f}" for n in N) + "_vs_" + "/".join(f"{b[2]:.3f}" for b in B))
P
)
{ echo; echo "## CỔNG A-2 (đặt trước, @ 0,5 %: 7a vi TB ≥ nền + 0,03, không seed nào tụt, vu oan ≤ nền + 1, en (b1) 7a không đổi, 7b vi TB không tụt > 0,01): $( [ "${OK:-0}" = 1 ] && echo ĐẠT || echo BẠI ) — $LY"; } >> $OUT
$PY -m $K rtf > $CD/rtf.log 2>&1 && { echo; echo "## RTF CPU"; cat $CD/rtf.txt; } >> $OUT
{ echo "m01_nen_vi A1 chấm xong (do job tự ghi, Claude chưa đọc lại) — $OUT:"; grep -E "^\| ghep|^## CỔNG|^### |^\| \(b1?\)|^RTF A1 theo" $OUT | head -40; } \
  | $PY experts/P4/dem/ghi_context.py "§34 m01_nen_vi A1 chấm @ 0,5 % (tự ghi)" "whisper 6 tầng tinh chỉnh + gộp muộn vi, 3 seed: cổng A-2 $( [ "${OK:-0}" = 1 ] && echo ĐẠT || echo BẠI ) — $LY" > /dev/null
echo HET
