#!/usr/bin/env bash
# P4 07/11 (CONTEXT §17.3): hoc H1 them tap HOC tep dai tieng Viet p4_hoc_tepdai_vi -> tvcombo; do T4.6 dev + 3 dong.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; L=experts/P4/dem/log; RS="bash .tmp_v6/wf/run_serial.sh"; B=p4_hoc_tepdai_vi
echo $$ > $L/run_tdvi.pid
st() { echo "[$(date '+%d/%m %H:%M:%S')] $*" | tee -a $L/run_tdvi.log; }
st "trich khung $B (GPU ${GPU:-1})"
CUDA_VISIBLE_DEVICES=${GPU:-1} $PY experts/P4/trich_khung.py chay --bo $B --gpu > $L/trich_$B.log 2>&1 || { st "trich loi"; exit 1; }
$PY experts/P4/trich_khung.py gop --bo $B 2>&1 | tail -1 | tee -a $L/run_tdvi.log
st "hoc + cham tvcombo"
export OMP_NUM_THREADS=8
$RS $PY -X utf8 -m experts.P4.cham_bo_moi --ban tvcombo --them-hoc $B --cham-nat --bo p4_tepdai_dev_vi p4_tepdai_dev_en amilong --jobs 16 > $L/cham_tvcombo.log 2>&1 || { st "cham loi"; exit 1; }
$RS $PY -m v6.product.ghep_thu --name p4_tvcombo --col ghep=experts/P4/oof/tvcombo.pkl:0 --col xoa=experts/P4/oof/tvcombo.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025 > $L/gt_tvcombo.log 2>&1
$RS $PY -X utf8 -B experts/P4/bao_3_dong.py --bound gt_p4_tvcombo --out experts/P4/dem/bao_3_dong_p4_tvcombo_ns3.md > $L/b3_tvcombo.log 2>&1
for b in p4_tepdai_dev_vi p4_tepdai_dev_en amilong; do
  $PY -X utf8 -m experts.P4.do_tep_dai --bo $b --arms fuse1 fcombo hx tvcombo > $L/td_tvcombo_$b.log 2>&1
  $PY -X utf8 -m experts.P4.do_tep_dai --bo $b --arms fuse1 fcombo hx tvcombo --khong-vss > $L/td_tvcombo_${b}_kv.log 2>&1
done
st "HET"
