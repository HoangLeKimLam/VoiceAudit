#!/usr/bin/env bash
# m07_vang K3b buoc 30_ (chi chay khi cong 10_ DAT): ghep_thu 3 seed @ 0,5 % + dai 0,2 / 2 % cho K3b va dung seed nen (vft4v / vft4vs1 / vft4vs2)
# -> bao_3_dong (b) / bao_3_dong_en (b1) -> noi vao experts/P4/dem/N1111_M07_VANG.md + cong C + tu ghi CONTEXT.
set -uo pipefail
PY=.venv/bin/python; RS="bash .tmp_v6/wf/run_serial.sh"; OD=experts/P4/cache/n1111_m07_vang; OUT=$OD/bang_ghepthu.md; N=experts/P4/dem/N1111_M07_VANG.md
: > $OUT
for t in ft4v ft4vs1 ft4vs2; do
  b=v$t
  for q in 005 002 02; do
    for n in $b m07_vang_k3b_$t; do
      g=p4_m07_${n}_ns$q; [ $n = $b ] && [ $q = 005 ] && g=p4_${b}_ns005          # nen @ 0,5 % da co (CHINH_THUC_NS005)
      f=experts/P4/oof/$n.pkl
      [ -f .tmp_v6/results/ghep_thu_$g.md ] || $RS $PY -m v6.product.ghep_thu --name $g --col ghep=$f:0 --col xoa=$f:1 --f03 0.$q --freg 0.005 --fh 0.0025 > $OD/gt_$g.log 2>&1
      { echo "@@ $t $q $n"; $RS $PY -X utf8 -B experts/P4/bao_3_dong.py --bound gt_$g --f03 0.$q 2>/dev/null | grep -E "^\| \(b\)";
        $RS $PY -X utf8 -B experts/P4/bao_3_dong_en.py --bound gt_$g --f03 0.$q 2>/dev/null | grep -E "^\| \(b1\)"; } >> $OUT
    done
  done
done
$PY - "$OUT" <<'EOF' > $OD/ghepthu_cong.md
import re, sys
B = {}; cur = None
for l in open(sys.argv[1], encoding="utf-8"):
    if l.startswith("@@"):
        _, t, q, n = l.split(); cur = (t, q, "k3b" if n.startswith("m07") else "nen"); B[cur] = {}
    elif l.startswith("| (b)"):
        c = [x.strip() for x in l.strip().strip("|").split("|")]; B[cur]["vi"] = (float(c[-2]), float(c[-1])); B[cur]["vo"] = int(c[1].split("/")[0])
    elif l.startswith("| (b1)"):
        c = [x.strip() for x in l.strip().strip("|").split("|")]; B[cur]["en"] = (float(c[-2]), float(c[-1]))
        m = re.search(r"đã xử lý (\d+)/", l); B[cur]["voen"] = int(m.group(1)) if m else 0
print("## 30_ ghep_thu — 7a / 7b dòng (b) vi, (b1) en; vu oan (b) vi / en đã xử lý; nền → K3b\n")
print("| seed | f03 | 7a vi | 7b vi | 7a en | 7b en | vu oan vi (b) | vu oan en đã xử lý |\n|---|---|---|---|---|---|---|---|")
ok = 0
for t in ("ft4v", "ft4vs1", "ft4vs2"):
    for q in ("002", "005", "02"):
        a, b = B.get((t, q, "nen"), {}), B.get((t, q, "k3b"), {})
        if not a.get("vi") or not b.get("vi") or not a.get("en") or not b.get("en"):
            print(f"| {t} | 0,{q} | thiếu | | | | | |"); continue
        print(f"| {t} | 0,{q} | {a['vi'][0]:.3f} → {b['vi'][0]:.3f} | {a['vi'][1]:.3f} → {b['vi'][1]:.3f} | {a['en'][0]:.3f} → {b['en'][0]:.3f} | "
              f"{a['en'][1]:.3f} → {b['en'][1]:.3f} | {a['vo']} → {b['vo']} | {a['voen']} → {b['voen']} |")
        if q == "005":
            ok += all(b[l][j] >= a[l][j] - 0.02 for l in ("vi", "en") for j in (0, 1)) and b["vo"] <= a["vo"] + 2 and b["voen"] <= a["voen"] + 2
print(f"\n**Cổng C (@ 0,5 %: 7a / 7b vi, en không tụt > 0,02; vu oan (b) / en đã xử lý không tăng > 2 tệp; ≥ 2/3 seed): {ok}/3 ⇒ {'ĐẠT' if ok >= 2 else 'BẠI'}**")
EOF
cat $OD/ghepthu_cong.md >> $N
{ echo "m07_vang K3b bước 30_ ghep_thu xong (tự ghi) — experts/P4/dem/N1111_M07_VANG.md:"; cat $OD/ghepthu_cong.md; } \
  | $PY experts/P4/dem/ghi_context.py "§34 m07_vang K3b ghep_thu 3 seed (tự ghi)" "7a / 7b @ 0,5 % + dải 0,2 / 2 % so đúng seed nền — xem N1111_M07_VANG.md" > /dev/null
touch $OD/ghepthu.xong
