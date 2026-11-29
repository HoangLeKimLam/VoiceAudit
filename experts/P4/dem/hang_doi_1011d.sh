#!/usr/bin/env bash
# P4 10/11 12:20: HANG DOI DUY NHAT (thay 1011 / 1011b / 1011c) — luat nguoi dung: TOI DA 4 PROCESS cung luc (moi job 1 process python, joblib --jobs 1),
# CPU <= 400 % (taskset -c 36-39). Phat theo thu tu uu tien, job co phu thuoc (chuoi cham) chi phat khi du 5 dau .xong.
#   setsid nohup taskset -c 36-39 bash experts/P4/dem/hang_doi_1011d.sh &
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
L=experts/P4/dem/log; Q=$L/hang_doi_1011d.log; MAX=4; D=experts/P4/dem
H05=/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/nc0911/h05x
source $D/gpu_chon.sh; export GPU_DOI_PHUT=900
st() { echo "[$(date '+%d/%m %H:%M:%S')] $*" >> $Q; }
dang() { pgrep -fc 'experts/P4/dem/run_(ft4vs_fold|ft4v2_fold|soup_fold|s3|s1en|soup_cham|ft4vs_cham|ft4v2_cham)\.sh|h05x/run\.sh'; }
du5() { [ -z "$1" ] && return 0; for f in 0 1 2 3 4; do [ -f $L/ft3_$1_f$f.xong ] || return 1; done; }
# ten | phu thuoc (tag can du 5 .xong) | GPU? | lenh (G = GPU duoc chon)
VIEC=(
"s1en||0|bash $D/run_s1en.sh"
"soup1||1|bash $D/run_soup_fold.sh 1 @G@"
"soup2||1|bash $D/run_soup_fold.sh 2 @G@"
"soup3||1|bash $D/run_soup_fold.sh 3 @G@"
"soup4||1|bash $D/run_soup_fold.sh 4 @G@"
"soup_cham|ft4soup|0|bash $D/run_soup_cham.sh"
"ft4vs1_f3||1|bash $D/run_ft4vs_fold.sh 3 @G@"
"ft4vs1_f4||1|bash $D/run_ft4vs_fold.sh 4 @G@"
"s3||1|bash $D/run_s3.sh @G@"
"s5_h05x||0|S5"
"ft4vs_cham|ft4vs1|0|bash $D/run_ft4vs_cham.sh"
"ft4v2_f0||1|bash $D/run_ft4v2_fold.sh 0 @G@"
"ft4v2_f1||1|bash $D/run_ft4v2_fold.sh 1 @G@"
"ft4v2_f2||1|bash $D/run_ft4v2_fold.sh 2 @G@"
"ft4v2_f3||1|bash $D/run_ft4v2_fold.sh 3 @G@"
"ft4v2_f4||1|bash $D/run_ft4v2_fold.sh 4 @G@"
"ft4v2_cham|ft4v2|0|bash $D/run_ft4v2_cham.sh"
)
st "BAT DAU (affinity $(taskset -cp $$ | awk -F': ' '{print $2}'), toi da $MAX job, ${#VIEC[@]} viec)"
con=("${VIEC[@]}")
while [ ${#con[@]} -gt 0 ]; do
  phat=""
  if [ "$(dang)" -lt $MAX ]; then
    for k in "${!con[@]}"; do
      IFS='|' read -r ten dep gpu lenh <<< "${con[$k]}"
      du5 "$dep" || continue
      if [ "$gpu" = 1 ]; then g=$(gpu_chon 2800); [ -z "$g" ] && { st "LOI GPU $ten"; unset 'con[k]'; phat=1; break; }; lenh=${lenh//@G@/$g}; fi
      [ "$ten" = s5_h05x ] && lenh="bash $H05/run.sh 'ext wh_small' 'ext phow_small' probe > $H05/q.log 2>&1"
      st "PHAT $ten $([ "$gpu" = 1 ] && echo "GPU $g")"; setsid nohup bash -c "$lenh" > $L/hd_$ten.nohup 2>&1 < /dev/null &
      unset 'con[k]'; con=("${con[@]}"); phat=1; sleep 90; break
    done
  fi
  [ -z "$phat" ] && sleep 60
done
st "da phat het viec"
