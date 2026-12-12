#!/bin/bash
# P5 · 07/12: ghep KENH DOAN cua mot luot / ban tron voi DAU CA TEP cua luot khac, roi cham thuoc moi.
# $1 = luot cho KENH DOAN (oof_e6_<A>.pkl) · $2 = luot cho DAU CA TEP (oof_e6_<B>.pkl) · $3 = ten ra · $4 = tham so tuong phan (tuy chon)
# Vd ban chinh 09/12: experts/P5/tron/dau_rieng.sh h2 t4wTsCq_s4 h2_dCq
cd "$(dirname "$(readlink -f "$0")")/../../.."; a=$1; b=$2; o=$3; tp=$4; E3=experts/P5/e3_moi
for t in $a $b; do [ -f $E3/oof_e3_$t.pkl ] || cp experts/P5/e6_l4/oof_e6_$t.pkl $E3/oof_e3_$t.pkl; done
cp $E3/oof_e3_$a.pkl $E3/oof_e3_$o.pkl; nice -n 15 .venv/bin/python $E3/lam_muot.py _$o ${tp:+tp=$tp} dau=_$b > /dev/null 2>&1
experts/P5/tron/cham_t4.sh $o 2>&1 | grep -E "^goc +v6natvi|Req10" | cut -c1-170
grep -E "v6natvi \| (doi_giong_ai|may_ca_file) " .tmp_v6/results/ghep_thu_p5_${o}_t4.md | cut -c1-70 | tr '\n' ' '; echo
