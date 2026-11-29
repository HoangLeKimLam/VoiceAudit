#!/usr/bin/env bash
# P4 09/11 10:25: buoc gop cuoi — doi D3 (ft3v) + seed 2 (ft3bs2 / ft3ds2) du 5 fold va E6b xong ->
# (1) chambo 3 thanh vien moi tren p4_hoc_am_mien (GPU, luat lap GPU 1 truoc) ; (2) vfdt8 / vfdt8am = verify + 8 thanh vien FT lam dac trung (+/- am mien)
# (3) t6 / t6am = ghep tu vfdt8(am), xoa = tb 7 ban verify + vft3v ; (4) ghep_thu + 3 dong + giai ma v3 rong 0,1 (IoU) -> experts/P4/dem/TIEP_0911.md, tu ghi CONTEXT
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; L=experts/P4/dem/log; RS="bash .tmp_v6/wf/run_serial.sh"; OUT=experts/P4/dem/TIEP_0911.md; B=p4_hoc_am_mien
export HF_HOME=/GuestShare_NAS/WorkingSpace/Personal/longvnm/VoiceAudit_dl/.cache/hf FT_MEM_FRAC=0.15
source experts/P4/dem/gpu_chon.sh; export GPU_DOI_PHUT=600
du() { for t in ft3v ft3bs2 ft3ds2; do for f in 0 1 2 3 4; do [ -f $L/ft3_${t}_f$f.xong ] || return 1; done; done; grep -q "e6b2 HET" $L/run_e6b.log; }
until du; do sleep 300; done
for t in ft3v ft3bs2 ft3ds2; do for f in 1 2 3 4; do
  g=$(gpu_chon 1800); CUDA_VISIBLE_DEVICES=$g $PY experts/P4/ft3.py chambo --fold $f --tag $t --bo $B >> $L/chambo_${B}_moi.log 2>&1 || { echo "chambo $t f$f LOI" >> $L/run_tiep_0911.log; exit 1; }
done; $PY -c "import pickle; pickle.dump({}, open('experts/P4/oof/ft_${t}_f0_$B.pkl', 'wb'))"; done      # tap am mien khong co nguoi noi fold 0
M8=ft2,ft3b,ft3d,ft3bs1,ft3ds1,ft3v,ft3bs2,ft3ds2
echo "# Gộp cuối 09/11 — 8 thành viên FT làm đặc trưng ± âm miền ($(date '+%d/%m %H:%M'))" > $OUT
for v in "vfdt8:" "vfdt8am:--them-hoc $B"; do
  t=${v%%:*}; x=${v#*:}
  OMP_NUM_THREADS=8 $RS $PY -X utf8 -m experts.P4.cham_bo_moi --ban $t --cham-nat --bo --ft-dt $M8 $x --jobs 16 > $L/cham_$t.log 2>&1 || { echo "$t LOI" >> $OUT; continue; }
done
X7="fcombo vft3b vft3d ve3 vebd ve5 ve4"; [ -f experts/P4/oof/vft3v.pkl ] && X7="$X7 vft3v"
for g in vfdt8 vfdt8am; do
  [ -f experts/P4/oof/$g.pkl ] || continue
  n=t6${g#vfdt8}
  $PY -m experts.P4.ft3_tron --ten $n --ghep $g --xoa $X7 >> $L/run_tiep_0911.log 2>&1
  for t in $g $n; do
    $RS $PY -m v6.product.ghep_thu --name p4_$t --col ghep=experts/P4/oof/$t.pkl:0 --col xoa=experts/P4/oof/$t.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025 > $L/gt_$t.log 2>&1
    $RS $PY -X utf8 -B experts/P4/bao_3_dong.py --bound gt_p4_$t --out experts/P4/dem/bao_3_dong_p4_${t}_ns3.md > /dev/null 2>&1
    { echo; echo "## $t"; grep -E "^\| v6nat(vi|en) \| MOI|03_ghep_giong_that" .tmp_v6/results/ghep_thu_p4_$t.md; grep -E "^\| \((a|b)\)" experts/P4/dem/bao_3_dong_p4_${t}_ns3.md; } >> $OUT
  done
  $PY -X utf8 -c "
import sys; sys.path.insert(0, '.')
from experts.P4.giai_ma_v3 import mot
_, dv = mot((0.15, 0.5, 0.2, 0.2, False, 0.1, None), 'gt_p4_$n')
print(f'IoU Req 11 (v3 rong 0,1) $n: vi {dv[\"vi\"][2]:.3f} · en {dv[\"en\"][2]:.3f}; Req 10 ghép vi {dv[\"vi\"][0]:.3f} · en {dv[\"en\"][0]:.3f}')" >> $OUT 2>> $L/run_tiep_0911.log
done
{ echo "Gộp cuối 09/11 xong (do script tự ghi, Claude chưa đọc lại):"; grep -E "^## |MOI|03_ghep|\(b\)|IoU" $OUT; } | $PY experts/P4/dem/ghi_context.py "§26 gộp cuối t6 (tự ghi)" "vfdt8 / vfdt8am / t6 / t6am — xem TIEP_0911.md" > /dev/null
echo HET >> $L/run_tiep_0911.log
