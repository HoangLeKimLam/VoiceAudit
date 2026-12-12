#!/bin/bash
# P5 · 07/12: DANH GIA TRON GOI mot ban tron (hoac mot luot) theo cach lap rap hien tai:
#   kenh DOAN  = trung binh cac luot (tron_nhieu.py) -> [noi diem qua khung im lang] -> lam muot 25 khung [-> diem tuong phan]
#   dau CA TEP = tron hang (q90 diem khung cua ban tron + bo phan loai dac trung gop theo tep, e3_moi/ca_tep_gop.py --w-vc 8)   [DAU=gop]
#                hoac q90 nhu cu                                                                                             [DAU=cu, mac dinh]
#   danh_gia.sh <ten ra> <oof_a.pkl> [<oof_b.pkl> ...]        (tep trong experts/P5/e6_l4; mot tep = danh gia luot don, khong tron)
# Bien: IM=1 (noi im lang) · TP=eps,qq,lam (tuong phan) · DAU=gop|cu · BO_PHU=1 (in them bang chon tren bo P5 + mep doan; cham hon)
# In: natvi 8a / 8b / Req6 / Req10 / Req11 / o doi giong / may ca tep; bang cong cu chua thay (doan, FA 0,25 %); bao nham vcmulti.
cd "$(dirname "$(readlink -f "$0")")/../../.."; E=experts/P5/e6_l4; E3=experts/P5/e3_moi; t=$1; shift
PY="nice -n 15 taskset -c ${LOI_CPU:-34,36,38} $PWD/.venv/bin/python -W ignore"; export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
if [ $# -gt 1 ]; then (cd $E && $PY tron_nhieu.py $t "$@" | tail -n 1); elif [ "$1" != "oof_e6_$t.pkl" ]; then cp $E/$1 $E/oof_e6_$t.pkl; cp $E/$(echo $1 | sed 's/^oof_/items_/; s/\.pkl$/.json/') $E/items_e6_$t.json; fi
cp $E/oof_e6_$t.pkl $E3/oof_e3_$t.pkl
$PY $E3/lam_muot.py _$t ${IM:+im=1} ${TP:+tp=$TP} > /dev/null 2>&1
if [ "${DAU:-cu}" = "gop" ]; then
  $PY $E3/ca_tep_gop.py $t --w-vc 8 > $E/danh_gia_${t}_catep.md 2>&1
  $PY - "$t" <<'EOF'
import pickle, sys, numpy as np
E3 = "experts/P5/e3_moi"; t = sys.argv[1]
H = pickle.load(open(f"{E3}/heads_gop_{t}.pkl", "rb")); P = np.zeros((len(H["ids"]), 3), np.float32); P[:, 0] = H["P"][:, 0]; P[:, 1] = H["P"][:, 2]; P[:, 2] = H["P"][:, 1]
pickle.dump({"ids": list(H["ids"]), "P": P}, open(f"{E3}/heads_e3m_{t}.pkl", "wb"))
EOF
fi
echo "== $t · kenh doan: $# luot${IM:+ + noi im lang}${TP:+ + tuong phan $TP} · dau ca tep: ${DAU:-cu}"
experts/P5/tron/cham_t4.sh $t 2>&1 | grep -E "^goc +v6natvi|Req10" | cut -c1-170
grep -E "v6natvi \| (doi_giong_ai|may_ca_file) " .tmp_v6/results/ghep_thu_p5_${t}_t4.md | cut -c1-70 | tr '\n' ' '; echo
printf 'doan (FA 0,25 %%): '; $PY experts/P5/phan_tich/cong_cu_chua_thay.py oof_e6_$t.pkl ${TP:+--tp $TP} 2>&1 | sed -n '/## goc · doan/,/## goc · ca tep/p' | grep -E "^\| (vi|en)" | awk -F'|' '{printf "%s%s=%s%s; ", $2, $3, $6, $7} END {print ""}' | tr -s ' '
[ "${DAU:-cu}" = "gop" ] && { echo "ca tep (dau cu | gop | tron hang):"; grep -E "^\| (DA HOC|kokoro|vieneu|styletts2|natvi may|BN )" $E/danh_gia_${t}_catep.md | cut -c1-110; }
$PY experts/P5/phan_tich/vc_bao_sai.py oof_e6_$t.pkl ${TP:+--tp $TP} 2>&1 | grep "TAT CA" | awk -F'|' '{printf "bao nham %s=%s ", $2, $7} END {print ""}' | tr -s ' '
if [ -n "$BO_PHU" ]; then
  $PY experts/P5/phan_tich/chon_tuong_phan.py --chi-goc $t 2>/dev/null | cut -c1-260
  $PY experts/P5/phan_tich/mep_doan.py oof_e6_$t.pkl 2>&1 | grep -E "cach giai ma|^\| cu " | cut -c1-1200
fi
