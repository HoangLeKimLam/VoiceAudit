#!/usr/bin/env bash
# Dung lai bo hoi thoai vi voi luot noi DiariZen (CONTEXT #277): goc moi data/scrape/cao_vi_hoithoai_dz (CVH_S), bo cu giu nguyen.
# Manifest moi: p4_cao_vi_hoithoai_dz (CC) + p4_cao_vi_hoithoai_ngoaile_dz (P0_1311). DataHive van dung luot that 2 kenh.
set -uo pipefail
R=/data/work/longvnm/local/VoiceAudit_longvnm; cd $R
export CVH_S=$R/data/scrape/cao_vi_hoithoai_dz OMP_NUM_THREADS=2 HF_HOME=/data/work/longvnm/local/VoiceAudit_dl/.cache/hf
PY=".venv/bin/python -X utf8 -B -W ignore"; K=experts/P4/cao_1113/cao_vi_hoithoai; L=$R/experts/P4/n1115/dz_hoithoai
$PY $K/xay_host.py --moi-ban 6 > $L/xay_host.log 2>&1 || { echo xay_host LOI; exit 1; }; tail -2 $L/xay_host.log
$PY -m experts.P4.cao_1113.cao_vi_hoithoai.sinh_hoithoai --cos-max 0.40 --nguon cc --ten p4_cao_vi_hoithoai_dz --tien-to p4cvhd > $L/sinh_cc.log 2>&1 || { echo sinh cc LOI; exit 1; }
$PY -m experts.P4.cao_1113.cao_vi_hoithoai.sinh_hoithoai --cos-max 0.40 --nguon khong_cc --ten p4_cao_vi_hoithoai_ngoaile_dz --tien-to p4cvhnd > $L/sinh_kcc.log 2>&1 || { echo sinh kcc LOI; exit 1; }
for m in p4_cao_vi_hoithoai_dz p4_cao_vi_hoithoai_ngoaile_dz; do
  $PY $K/kiem_sua.py data_labels/v6/$m/manifest.json > $L/kiem_sua_$m.log 2>&1; tail -1 $L/kiem_sua_$m.log
done
$PY $K/nhac_nen.py tat_ca > $L/nhac_nen.log 2>&1; tail -1 $L/nhac_nen.log
CUDA_VISIBLE_DEVICES=${G:-0} $PY $K/kiem_may.py data_labels/v6/p4_cao_vi_hoithoai_dz/manifest.json data_labels/v6/p4_cao_vi_hoithoai_ngoaile_dz/manifest.json > $L/kiem_may.log 2>&1; tail -2 $L/kiem_may.log
for m in p4_cao_vi_hoithoai_dz p4_cao_vi_hoithoai_ngoaile_dz; do
  $PY $K/gan_co.py data_labels/v6/$m/manifest.json > $L/gan_co_$m.log 2>&1; tail -1 $L/gan_co_$m.log
  $PY -m v6.data.kiem_bo data_labels/v6/$m/manifest.json --moi > $L/kiem_bo_$m.log 2>&1; tail -1 $L/kiem_bo_$m.log
  $PY -m v6.data.lockbox check data_labels/v6/$m/manifest.json > $L/lockbox_$m.log 2>&1; tail -1 $L/lockbox_$m.log
  $PY $K/dem_o.py data_labels/v6/$m/manifest.json > $L/dem_o_$m.md 2>&1
done
for m in p4_cao_vi_hoithoai p4_cao_vi_hoithoai_ngoaile; do $PY $K/dem_o.py data_labels/v6/$m/manifest.json > $L/dem_o_${m}_cu.md 2>&1; done
echo HET
