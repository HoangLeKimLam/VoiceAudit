# 12/12 GEM2-A: chuoi TRONG CAY VA_i8du cho cot xoa moi. Goi: bash chuoi_cay.sh <job> <tag> <cot|NEN>
#   cot = ten tep cot moi trong kho goc cache/n1212_gem2a/<cot>_<s>.pkl ((T, 2), chi lay cot 1); NEN = bound W4 nguyen (tai lap, A1R qua gt.py kiem).
#   -> bound gt_p4_w6b2m3mulcqgw4g2a<tag>_<s>_ns005 (ghep w4g0_<s>) -> A1R nhanh (gem/a gt.py hoc) -> records A2X + A1R f03 0,5 % -> cay cache/n1212_gem2a/rec_<tag>_<s>.pkl
set -uo pipefail
J=$1; T=$2; COT=$3
G=/data/work/longvnm/local/VoiceAudit_longvnm
. $G/experts/P4/n1205/i8du/mt.sh $J || exit 1
K=experts/P4/n1212/gem2/a; L=$C/n1212_gem2a; mkdir -p $K $L || exit 1
sed "s#$G#$PWD#g; s#^GOC = .*#GOC = \"$G\"#; s#n1211_gema#n1212_gem2a#g" $G/experts/P4/n1211/gem/a/gt.py > $K/gt.py || exit 1
for s in vft4v vft4vs1 vft4vs2; do
  if [ "$COT" = NEN ]; then
    B=gt_p4_w6b2m3mulcqgw4_${s}_ns005
    $PY $K/gt.py kiem --bound $B > $L/kiem_${T}_$s.log 2>&1 || { tail -20 $L/kiem_${T}_$s.log; exit 1; }
    ZA=$L/kiem_$B.pkl
  else
    cp $G/experts/P4/cache/n1212_gem2a/${COT}_$s.pkl $O/g2a_${COT}_$s.pkl || exit 1
    N=p4_w6b2m3mulcqgw4g2a${T}_${s}_ns005; B=gt_$N
    gt $N $O/w4g0_$s.pkl:0 $O/g2a_${COT}_$s.pkl:1 > $L/gt_${T}_$s.log 2>&1 || { tail -20 $L/gt_${T}_$s.log; exit 1; }
    $PY $K/gt.py hoc --bound $B > $L/hoc_${T}_$s.log 2>&1 || { tail -20 $L/hoc_${T}_$s.log; exit 1; }
    ZA=$C/giai_ma_hoc_${N#p4_}.pkl
  fi
  $PY $K/gt.py rec --bound $B --za $ZA --ra ${T}_$s > $L/rec_${T}_$s.log 2>&1 || { tail -20 $L/rec_${T}_$s.log; exit 1; }
  tail -2 $L/rec_${T}_$s.log
done
