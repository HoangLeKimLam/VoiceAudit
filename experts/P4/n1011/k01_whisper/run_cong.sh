#!/usr/bin/env bash
# k01_whisper CONG (chi natvi / naten, 2 nen = 2 seed FT-4v: ft4v, ft4vs1): bien the none / p8 / p16 / lr -> dai duoi FPR 0,2-2 % theo kenh
# -> chon v* -> ghep_thu @ 0,4 % cho v* (ca hai seed) -> luat cong (k01_whisper.md §5) -> DAT: tu xep 50_ (chay du bo) + 30_ (cham); TRUOT: ghi ly do + CONTEXT.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; K=experts.P4.n1011.k01_whisper; RS="bash .tmp_v6/wf/run_serial.sh"
CD=experts/P4/cache/n1011_k01_whisper; OUT=experts/P4/dem/N1011_K01_WHISPER.md; HC=experts/P4/dem/hang/cho
VS="p8 p16 lr"
echo "# N1011 k01_whisper — whisper-small L4 W06 vào verify (vi), nền vft4v ($(date '+%d/%m %H:%M'), job tự ghi)" > $OUT
for B in ft4v ft4vs1; do
  # dac trung 44 cot -> cache NGOAI khoa run_serial (khong giu khoa chung luc tinh librosa); lan sau chi doc cache
  OMP_NUM_THREADS=1 $PY -X utf8 -m $K.cham_wh --p6-tron $B --wh > $CD/feat_$B.log 2>&1 || { echo "dac trung $B LOI" >> $OUT; exit 1; }
  OMP_NUM_THREADS=1 $RS $PY -X utf8 -m $K.cham_wh --p6-tron $B --wh none $VS --cham-nat > $CD/cong_$B.log 2>&1 || { echo "cham_wh $B LOI" >> $OUT; exit 1; }
  $PY -X utf8 -m $K.duoi --ref k01_whisper_${B}_none --arms $(for v in $VS; do echo k01_whisper_${B}_$v; done) --json $CD/duoi_$B.json > $CD/duoi_$B.md 2>&1 || exit 1
  { echo; echo "## Dải đuôi vi (proxy h10) — nền $B"; grep "kiem tai lap" $CD/cong_$B.log; grep "thieu vector" $CD/cong_$B.log; cat $CD/duoi_$B.md; } >> $OUT
done
# chon v* theo trung binh Δ dai duoi ghep vi qua 2 seed; kenh xoa lay whisper chi khi Δ xoa > 0 ca 2 seed
read V KENH OK1 LY < <($PY - <<'E'
import json
D = {b: json.load(open(f"experts/P4/cache/n1011_k01_whisper/duoi_{b}.json")) for b in ("ft4v", "ft4vs1")}
vs = ("p8", "p16", "lr")
dg = {v: [D[b][f"ghep|k01_whisper_{b}_{v}"]["d"] for b in D] for v in vs}
dx = {v: [D[b][f"xoa|k01_whisper_{b}_{v}"]["d"] for b in D] for v in vs}
v = max(vs, key=lambda v: sum(dg[v]))
ok = min(dg[v]) > 0 and sum(dg[v]) / 2 >= 0.015
k = "01" if min(dx[v]) > 0 else "0"
print(v, k, int(ok), f"Δghep={dg[v][0]:+.3f}/{dg[v][1]:+.3f};Δxoa={dx[v][0]:+.3f}/{dx[v][1]:+.3f}")
E
)
echo "v*=$V kenh=$KENH buoc1=$OK1 $LY"; [ -n "$V" ] || exit 1
{ echo; echo "## Chọn: v* = $V, kênh whisper = $KENH (01 = ghép + xoá, 0 = chỉ ghép) — $LY; bước 1 (Δ ghép > 0 cả 2 seed, TB ≥ 0,015): $OK1"; } >> $OUT
S=""; [ "$KENH" = 0 ] && S=_g
for B in ft4v ft4vs1; do
  [ "$KENH" = 0 ] && { OMP_NUM_THREADS=1 $RS $PY -X utf8 -m $K.cham_wh --p6-tron $B --wh $V --wh-kenh 0 --cham-nat >> $CD/cong_$B.log 2>&1 || exit 1; }
  n=k01_whisper_${B}_$V$S; g=p4_${n}_ns004
  $RS $PY -m v6.product.ghep_thu --name $g --col ghep=experts/P4/oof/$n.pkl:0 --col xoa=experts/P4/oof/$n.pkl:1 --f03 0.004 --freg 0.005 --fh 0.0025 > $CD/gt_$g.log 2>&1 || exit 1
  for bnd in gt_p4_v${B}_ns004 gt_$g; do
    { echo; echo "### $bnd @ 0,4 %"; $RS $PY -X utf8 -B experts/P4/bao_3_dong.py --bound $bnd --f03 0.004 2>/dev/null | grep -E "^\| \(b\)"; $RS $PY -X utf8 -B experts/P4/bao_3_dong_en.py --bound $bnd --f03 0.004 2>/dev/null | grep -E "^\| \(b1\)"; } >> $OUT
  done
done
# buoc 2: 7a vi (b) TB 2 seed >= nen - 0,01 VA vu oan vi (b) moi seed <= nen + 1
read OK2 LY2 < <($PY - <<'E'
import re
L = open("experts/P4/dem/N1011_K01_WHISPER.md", encoding="utf-8").read().split("\n### ")[1:]
r = {}
for blk in L:
    ten = blk.split(" @")[0]; b = [l for l in blk.split("\n") if l.startswith("| (b)")]
    if b:
        c = [x.strip() for x in b[0].strip("|").split("|")]
        r[ten] = (int(c[1].split("/")[0]), float(c[-2]), float(c[-1]))
base = [k for k in r if k.startswith("gt_p4_vft4v")]; new = [k for k in r if "k01_whisper" in k]
a0 = sum(r[k][1] for k in base) / len(base); a1 = sum(r[k][1] for k in new) / len(new)
fa = all(r[n][0] <= r[b][0] + 1 for b, n in zip(sorted(base), sorted(new)))
print(int(a1 >= a0 - 0.01 and fa), f"7a_vi_TB={a1:.3f}_vs_{a0:.3f};vu_oan={[r[k][0] for k in sorted(new)]}_vs_{[r[k][0] for k in sorted(base)]}")
E
)
OK=$(( ${OK1:-0} && ${OK2:-0} ))
{ echo; echo "## CỔNG: bước 1 = $OK1, bước 2 = $OK2 ($LY2) ⇒ $( [ $OK = 1 ] && echo ĐẠT || echo TRƯỢT )"; } >> $OUT
if [ $OK = 1 ]; then
  printf '# ETA: 90\n# GPU: 0\n# k01_whisper chay du: cham_wh nen ft4v + moi bo (do cong tu xep)\nbash experts/P4/n1011/k01_whisper/run_du.sh %s %s\n' $V $KENH > $HC/50_k01_whisper_du.job
  printf '# ETA: 40\n# GPU: 0\n# DEP: test -f %s/du.xong\n# k01_whisper cham: T4.5 + bo bao + N1011_K01_WHISPER.md + CONTEXT\nbash experts/P4/n1011/k01_whisper/run_cham.sh %s %s\n' $CD $V $KENH > $HC/30_k01_whisper_cham.job
  echo "Đã xếp 50_k01_whisper_du + 30_k01_whisper_cham." >> $OUT
else
  { echo "k01_whisper CỔNG TRƯỢT (do job tự ghi, Claude chưa đọc lại) — $OUT:"; grep -E "^## (Chọn|CỔNG)|^\| ghep \||^\| xoa \||^\| \(b\)|^### " $OUT | head -40; } \
    | $PY experts/P4/dem/ghi_context.py "§32 k01_whisper cổng TRƯỢT (tự ghi)" "whisper L4 W06 vào verify vi: $LY; $LY2" > /dev/null
fi
echo HET
