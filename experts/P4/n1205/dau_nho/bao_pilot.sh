#!/usr/bin/env bash
# dau_nho 05/12: bao PILOT fold 0 (job 98_dn_30_bao). Thuoc trung gian + cong dat truoc (b0.cong) -> them vao dem/N1205_DAU_NHO.md.
# Luat chon (dat truoc): kieu QUA cong; ca hai QUA -> kieu co TB(R@2%,R@5%) ghep vi cao hon (bang -> A, re hon). QUA -> sinh job fold 1-4 (8 epoch, 4 khuc 2 epoch)
# + cham DU fold 0..4 (moi tep fold k, moi cfg) cho kieu chon: 98_dn_4<k>_<K>_e<e>, 98_dn_5<k>_cham_<K>. TRUOT -> khong sinh gi (huong dong o buoc 0).
set -uo pipefail
PY=".venv/bin/python -X utf8 -B -W ignore"; L=experts/P4/cache/n1205_dau_nho; M=experts/P4/dem/N1205_DAU_NHO.md; H=experts/P4/dem/hang; X=$H/xong
$PY experts/P4/n1205/dau_nho/b0.py --them "DN-A=$L/oof_dnA_f0.pkl" "DN-B=$L/oof_dnB_f0.pkl" --cong DN-A DN-B > $L/pilot.md || exit 1
{ echo; echo "## Kết quả pilot fold 0 ($(date '+%d/%m %H:%M'))"; echo; sed '1,2d' $L/pilot.md; echo; grep -h KIEM_INT8 $L/cham_A_f0.log $L/cham_B_f0.log | sed 's/^/- /'; } >> $M
K=$($PY - <<'EOF'
import json, re
q = json.load(open("experts/P4/cache/n1205_dau_nho/cong_pilot_f0.json"))
ok = [k for k in ("DN-A", "DN-B") if q.get(k)]
if not ok:
    print(""); raise SystemExit
if len(ok) == 1:
    print(ok[0][-1]); raise SystemExit
t = open("experts/P4/cache/n1205_dau_nho/pilot.md", encoding="utf-8").read().split("### en")[0]
def mr(k):
    r = [x.strip() for x in re.search(rf"^\| {k} \|(.*)$", t, re.M).group(1).split("|")]
    return (float(r[2]) + float(r[3])) / 2
print("B" if mr("DN-B") > mr("DN-A") else "A")
EOF
)
if [ -z "$K" ]; then echo "- **Pilot TRƯỢT cả A và B ⇒ không mở 5 fold (đặt trước).**" >> $M; exit 0; fi
echo "- **Pilot QUA ⇒ chọn kiểu $K; sinh job 5 fold (98_dn_4x / 98_dn_5x).**" >> $M
hdr() { printf '# ETA: %s\n# GPU: %s\n# DEP: %s\n# %s\nset -uo pipefail\nexport HF_HUB_OFFLINE=1\nPY=".venv/bin/python -X utf8 -B -W ignore"; L=experts/P4/cache/n1205_dau_nho\n' "$1" "$2" "$3" "$4"; }
for f in 1 2 3 4; do
  for c in 0 1 2 3; do
    e0=$((2*c)); e1=$((2*c+2)); dep=$([ $c = 0 ] && echo true || echo "test -f $X/98_dn_4${f}_${K}_e$((e0-2)).job")
    { hdr 45 2200 "$dep" "dau_nho 5 fold (pilot QUA, kieu $K): fold $f epoch $e0..$((e1-1)) / 8"
      echo "\$PY experts/P4/n1205/dau_nho/dn.py hoc --fold $f --kieu $K --ep $e0 $e1 >> \$L/hoc_${K}_f$f.log 2>&1 || exit 1"; } > $H/cho/98_dn_4${f}_${K}_e$e0.job
  done
done
for f in 0 1 2 3 4; do
  dep=$([ $f = 0 ] && echo true || echo "test -f $X/98_dn_4${f}_${K}_e6.job")
  { hdr 60 2000 "$dep" "dau_nho 5 fold kieu $K: cham DU fold $f (moi tep, moi cfg) -> oof_dn${K}_f$f.pkl (de thay vao chuoi ung vien)"
    echo "\$PY experts/P4/n1205/dau_nho/dn.py cham --fold $f --kieu $K > \$L/cham_${K}_f${f}_du.log 2>&1 || exit 1"; } > $H/cho/98_dn_5${f}_cham_$K.job
done
