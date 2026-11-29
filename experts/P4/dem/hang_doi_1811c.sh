#!/usr/bin/env bash
# 18/11 21:20 (Long: «dung day them job len cuda0, toi can vram»): thay hang_doi_1711p.sh (dung bang DUNG_P). CHI phat job CPU (# GPU 0) tu hang/cho/,
# CUDA_VISIBLE_DEVICES rong. Job GPU nam o cho/ bi BO QUA (dua sang cho1/). Tong <= 6 job (chay/ + chay1/), CPU <= 600 %, toi da 5 job CPU, ghim 20-26. Dung: hang/DUNG_C.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
H=experts/P4/dem/hang; Q=$H/hang_doi.log; MAXP=5; MAXC=600; MAXT=6
st() { echo "[$(date '+%d/%m %H:%M:%S')] $*" >> $Q; }
hdr() { sed -n 's/^# GPU: *\([0-9]*\).*/\1/p' "$1" | head -1; }
tong() { ls $H/chay/*.job $H/chay1/*.job 2>/dev/null | wc -l; }
ncpu() { local n=0 x g; for x in $H/chay/*.job; do [ -f "$x" ] || continue; g=$(hdr $x); [ "${g:-0}" -eq 0 ] && n=$((n+1)); done; echo $n; }
cpu() { LC_ALL=C top -bn2 -d1 -u "$USER" -w 512 | awk '/^top -/{k++} k==2 && $12 ~ /python|ffmpeg|sox/ {s+=$9} END{print int(s+0)}'; }
st "BAT DAU 1811c (CHI job CPU, KHONG cuda0; tong <= $MAXT; CPU <= $MAXC %; job CPU <= $MAXP)"
while [ ! -f $H/DUNG_C ]; do
  phat=""
  if [ "$(tong)" -lt $MAXT ] && [ "$(cpu)" -lt $MAXC ] && [ "$(ncpu)" -lt $MAXP ]; then
    for j in $(ls $H/cho/*.job 2>/dev/null | sort); do
      ten=$(basename $j .job); need=$(hdr $j)
      [ "${need:-0}" -eq 0 ] || continue
      dep=$(sed -n 's/^# DEP: //p' $j | head -1); [ -n "$dep" ] && { bash -c "$dep" > /dev/null 2>&1 || continue; }
      mv $j $H/chay/$ten.job; st "PHAT $ten CPU [tong $(tong)]"
      setsid nohup taskset -c 20-26 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
        HF_HOME=/GuestShare_NAS/WorkingSpace/Personal/longvnm/VoiceAudit_dl/.cache/hf CUDA_VISIBLE_DEVICES= G= \
        bash -c "bash $H/chay/$ten.job > $H/log/$ten.log 2>&1; rc=\$?; echo \$rc > $H/log/$ten.rc; if [ \$rc = 0 ]; then mv $H/chay/$ten.job $H/xong/; else mv $H/chay/$ten.job $H/loi/; fi; echo \"[\$(date '+%d/%m %H:%M:%S')] HET $ten rc=\$rc\" >> $Q" < /dev/null > /dev/null 2>&1 &
      phat=1; sleep 20; break
    done
  fi
  [ -z "$phat" ] && sleep 30
done
st "DUNG (co tep DUNG_C)"
