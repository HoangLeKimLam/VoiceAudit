#!/usr/bin/env bash
# 18/11 21:20 ban g1e (Long: «dung day them job len cuda0»): tep dung DUNG1E; UU TIEN 9v_ (xac nhan W8): job 9v_ san sang ma chua du VRAM va KHONG co 9v_ nao dang chay -> khong phat job khac (giu VRAM cho W8).
# 17/11 22:00 ban g1d: CPU <= 600 %, tep dung DUNG1E.
# 17/11 21:05 ban g1c: them tran TONG <= 6 job (chay/ + chay1/), Long: «6 jobs thoi».
# P4 16/11 21:30: HANG DOI CUDA 1 (nguoi dung: «xai han 2 cuda luon di»). Chay SONG SONG voi hang_doi_1111l.sh (cuda0, khong sua).
# Chi job GPU. Viec = experts/P4/dem/hang/cho1/*.job (phat theo thu tu ten), dang chay o hang/chay1/, xong -> hang/xong/, loi -> hang/loi/, log hang/log/.
# Dau tep: # GPU: <MiB> (bat buoc > 0)  # DEP: <lenh bash>. Toi da MAXG job cung luc tren cuda1; VRAM uoc = tong - (cua nguoi khac) - (da khai cua job minh tren cuda1) - 1200.
# Tran CPU chung 700 % (dem moi python / ffmpeg / sox cua user, nhu hang doi cuda0); ghim nhan 20-26 (ban g1b).
# Dung: tao tep hang/DUNG1.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
H=experts/P4/dem/hang; Q=$H/hang_doi_g1.log; MAXG=3; MAXC=600; G=1
mkdir -p $H/cho1 $H/chay1
st() { echo "[$(date '+%d/%m %H:%M:%S')] $*" >> $Q; }
cpu() { LC_ALL=C top -bn2 -d1 -u "$USER" -w 512 | awk '/^top -/{k++} k==2 && $12 ~ /python|ffmpeg|sox/ {s+=$9} END{print int(s+0)}'; }
hdr() { sed -n 's/^# GPU: *\([0-9]*\).*/\1/p' "$1" | head -1; }
ngpu() { ls $H/chay1/*.job 2>/dev/null | wc -l; }
tong() { ls $H/chay/*.job $H/chay1/*.job 2>/dev/null | wc -l; }   # 17/11: tong job ca 2 hang doi
khai() { local s=0 x g; for x in $H/chay1/*.job; do [ -f "$x" ] || continue; g=$(hdr $x); s=$(( s + ${g:-0} )); done; echo $s; }
khac() { local u; u=$(nvidia-smi -i $G --query-gpu=uuid --format=csv,noheader | tr -d ' '); nvidia-smi --query-compute-apps=pid,used_memory,gpu_uuid --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | awk -F, -v u=$u '$3==u {print $1, $2}' | while read p m; do [ "$(ps -o user= -p $p 2>/dev/null)" != "$USER" ] && echo $m; done | awk '{s+=$1} END{print s+0}'; }
con() { local t; t=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i $G | tr -d ' '); echo $(( t - $(khac) - $(khai) - 1200 )); }
st "BAT DAU g1 (CHI cuda1; toi da $MAXG job; CPU <= $MAXC %)"
while [ ! -f $H/DUNG1E ]; do
  phat=""
  if [ "$(ngpu)" -lt $MAXG ] && [ "$(tong)" -lt 6 ] && [ "$(cpu)" -lt $MAXC ]; then
    for j in $(ls $H/cho1/*.job 2>/dev/null | sort); do
      ten=$(basename $j .job); need=$(hdr $j); need=${need:-0}
      [ "$need" -gt 0 ] || { st "BO QUA $ten: thieu # GPU > 0"; continue; }
      dep=$(sed -n 's/^# DEP: //p' $j | head -1); [ -n "$dep" ] && { bash -c "$dep" > /dev/null 2>&1 || continue; }
      if [ "$(con)" -lt "$need" ]; then
        case $ten in 9v_*) ls $H/chay1/9v_*.job > /dev/null 2>&1 || break;; esac   # g1e: giu cho W8
        continue
      fi
      mv $j $H/chay1/$ten.job
      st "PHAT $ten GPU $G (can $need MiB, con $(con) MiB)"
      setsid nohup taskset -c 20-26 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
        HF_HOME=/GuestShare_NAS/WorkingSpace/Personal/longvnm/VoiceAudit_dl/.cache/hf CUDA_VISIBLE_DEVICES=$G G=$G \
        bash -c "bash $H/chay1/$ten.job > $H/log/$ten.log 2>&1; rc=\$?; echo \$rc > $H/log/$ten.rc; if [ \$rc = 0 ]; then mv $H/chay1/$ten.job $H/xong/; else mv $H/chay1/$ten.job $H/loi/; fi; echo \"[\$(date '+%d/%m %H:%M:%S')] HET $ten rc=\$rc\" >> $Q" < /dev/null > /dev/null 2>&1 &
      phat=1; sleep 120; break   # cho job cap phat VRAM truoc khi uoc lai (khai() da tinh, 120 s de nvidia-smi thay)
    done
  fi
  [ -z "$phat" ] && sleep 30
done
st "DUNG (co tep DUNG1E)"
