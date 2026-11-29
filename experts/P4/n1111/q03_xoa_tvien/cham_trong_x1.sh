#!/usr/bin/env bash
# chay TRONG run_serial: ghep_thu 3 nen q03x1 + bao (b)/(b1) 6 muc f03 cho nen / X1 / X0 (X0 thieu bound thi dong rong, cong_x1 bo qua)
set -uo pipefail
PY=.venv/bin/python; CD=experts/P4/cache/n1111_q03_xoa_tvien/x1
for n in vft4v vft4vs1 vft4vs2; do
  f=experts/P4/oof/q03x1_$n.pkl
  $PY -m v6.product.ghep_thu --name p4_q03x1_${n}_ns005 --col ghep=$f:0 --col xoa=$f:1 --f03 0.005 --freg 0.005 --fh 0.0025 > $CD/gt_$n.log 2>&1 || { echo "ghep_thu $n LOI" >&2; exit 1; }
  for arm in m01_nen_vi_$n q03x1_$n q03x0_$n; do for q in 0.002 0.004 0.005 0.0075 0.01 0.02; do
    b=$($PY -X utf8 -B experts/P4/bao_3_dong.py --bound gt_p4_${arm}_ns005 --f03 $q 2>/dev/null | grep -E "^\| \(b\) ")
    e=$($PY -X utf8 -B experts/P4/bao_3_dong_en.py --bound gt_p4_${arm}_ns005 --f03 $q 2>/dev/null | grep -E "^\| \(b1\)")
    echo "| $n | $q | $arm | $b"; echo "| $n | $q | $arm | $e"
  done; done
done
