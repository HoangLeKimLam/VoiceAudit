#!/usr/bin/env bash
# P4 08/11: E3 buoc 2 — chay SONG SONG cac seed con lai (v2t_s1, v2c_s2, v2t_s2), lap day GPU 1 truoc; doi v2c_s1 (dang chay) roi tong hop 3 seed.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; L=experts/P4/dem/log; LOG=$L/run_e3b2.log
source experts/P4/dem/gpu_chon.sh
st() { echo "[$(date '+%d/%m %H:%M:%S')] $*" | tee -a $LOG; }
for tg in "v2t_s1:0.5:1" "v2c_s2:0:2" "v2t_s2:0.5:2"; do
  IFS=: read tag lam sd <<< "$tg"
  g=$(gpu_chon 1500); st "hoc $tag (duoi $lam, seed $sd) GPU='$g' (song song)"
  CUDA_VISIBLE_DEVICES=$g PYTHONPATH=. OMP_NUM_THREADS=4 $PY experts/P4/hoc_bien_v2.py --tag $tag --aug --them p4_hoc_khop --duoi $lam --seed $sd > $L/bien_$tag.log 2>&1 &
  sleep 60                                                          # cho tien trinh truoc chiem VRAM roi moi chon GPU cho tien trinh sau
done
wait
while ! grep -q "^-> oof/bien_v2c_s1.pkl" $L/bien_v2c_s1.log 2>/dev/null || ! grep -q "^-> oof/bien_v2t.pkl" $L/bien_v2t.log 2>/dev/null; do sleep 30; done
$PY -X utf8 -m experts.P4.e3_buoc2 --tags v2c v2t v2c_s1 v2t_s1 v2c_s2 v2t_s2 > $L/e3_buoc2_3seed.log 2>&1 || st "e3_buoc2 3 seed loi"
st "HET E3 buoc 2, 3 seed -> experts/P4/dem/E3_BUOC2.md"
