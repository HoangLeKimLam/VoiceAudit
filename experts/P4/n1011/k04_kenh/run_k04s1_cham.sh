#!/usr/bin/env bash
# k04_kenh SEED 2: ft3_ghep k04ks1 -> cham_bo_moi k04vks1 -> 3 dong 0,2/0,4/1 % (k04vks1 + vft4vs1) -> T4.5 -> BANG TRUNG BINH 2 SEED
# (vft4v + vft4vs1 vs k04vk + k04vks1, tong2seed.py) -> N1011_K04_KENH.md + tu ghi CONTEXT. Cong seed 0 khong DAT -> thoat 0.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; C=experts/P4/cache/n1011_k04_kenh; S=$C/s1; RS="bash .tmp_v6/wf/run_serial.sh"; OUT=experts/P4/dem/N1011_K04_KENH.md; t=k04ks1; b=k04vks1
grep -q "Cổng: ĐẠT" $C/cong.log 2>/dev/null || { echo "cong seed 0 khong DAT -> bo"; exit 0; }
for f in 0 1 2 3 4; do [ -f $S/fold_f$f.xong ] || { echo "thieu fold $f seed 2"; exit 1; }; done
$PY -m experts.P4.ft3_ghep --tag $t > $S/ft3_ghep.log 2>&1 || exit 1
BO="p4_catlang_B p4_xoakhop_mophong p4_suatay_mophong p4_vangtruoc p4_tachkenh p4_dieukien p4_dieukien_kenh p4_suatay_claude p4_that_ngoai_icsi p4_that_ngoai_yodas2 p4_tepdai_dev_vi p4_tepdai_dev_en amilong"
OMP_NUM_THREADS=1 $RS $PY -X utf8 -m experts.P4.cham_bo_moi --ban $b --p6-tron $t --cham-nat --bo $BO --jobs 1 > $S/cham_$b.log 2>&1 || exit 1
for fr in 0.002 0.004 0.01; do
  for n in vft4v vft4vs1 k04vk $b; do
    f=experts/P4/oof/$n.pkl; g=p4_k04_${n}_f$fr
    [ $fr = 0.004 ] && [ $n = vft4v -o $n = vft4vs1 ] && g=p4_${n}_ns004
    [ -f .tmp_v6/results/ghep_thu_$g.md ] || $RS $PY -m v6.product.ghep_thu --name $g --col ghep=$f:0 --col xoa=$f:1 --f03 $fr --freg 0.005 --fh 0.0025 > $S/gt_$g.log 2>&1
    { $RS $PY -X utf8 -B experts/P4/bao_3_dong.py --bound gt_$g --f03 $fr 2>/dev/null | grep -E "^\| \(b\)"; $RS $PY -X utf8 -B experts/P4/bao_3_dong_en.py --bound gt_$g --f03 $fr 2>/dev/null | grep -E "^\| \(b1\)"; } > $S/bao_${n}_$fr.txt
  done
done
for bo in p4_dieukien p4_dieukien_kenh; do
  $PY -X utf8 -m experts.P4.do_dieu_kien --tag ${b}_$bo --bo $bo --oof experts/P4/oof/$b.pkl experts/P4/oof/${b}_$bo.pkl --rescore none > $S/dk_$bo.log 2>&1
done
{ echo; echo "# k04_kenh seed 2 (k04ks1, khởi tạo ft4vs1) + TRUNG BÌNH 2 SEED ($(date '+%d/%m %H:%M'), do job tự ghi, Claude chưa đọc lại)"; echo; $PY -X utf8 experts/P4/n1011/k04_kenh/tong2seed.py $S; } >> $OUT
{ echo "k04_kenh 2 seed xong (do job tự ghi, Claude chưa đọc lại) — experts/P4/dem/N1011_K04_KENH.md:"; $PY -X utf8 experts/P4/n1011/k04_kenh/tong2seed.py $S | head -40; } \
  | $PY experts/P4/dem/ghi_context.py "§32 k04_kenh 2 seed xong (tự ghi)" "trung bình 2 seed vft4v/vft4vs1 vs k04vk/k04vks1 — 3 dòng 0,2/0,4/1 % + T4.5 kênh / vang — xem N1011_K04_KENH.md" > /dev/null
echo HET
