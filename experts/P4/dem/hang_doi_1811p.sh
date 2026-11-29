#!/usr/bin/env bash
# 1811p 18/11 21:50 (dieu phoi): ban sao v4p + UU TIEN 9v_ (job 9v_ san sang ma thieu VRAM va khong co 9v_ dang chay tren cuda0 -> khong phat job khac); tep dung DUNG_Q.
# v4p 17/11 22:00 (Long: «toi da 6 job 600 %»): tran CPU 700 -> 600, tep dung DUNG_Q.
# v4n 17/11 21:05 (Long: «6 jobs thoi, dat 600 % roi»): tong job dang chay (chay/ + chay1/) <= 6.
# v4m 16/11 21:40 (dieu phoi): ban sao v4l, chi doi ghim nhan 33-39 -> 20-26 (33-39 bi tien trinh nguoi khac chiem ~100 %, nhan 20-26 ranh 85-98 %; van 7 nhan = tran 700 %) va tep dung DUNG_M.
# P4 10/11 22:20: HANG DOI CHUNG v4k (11/11 14:05, job CPU dem RIENG = so .job trong chay/ co # GPU 0 — v4j dem tong python nen 4 job GPU + 1 CPU chan moi job CPU khi CPU moi 104 %. Ke thua v4j (11/11 12:52, sua dem GPU: 50_m04_f4 OOM vi job vua phat chua len nvidia-smi -> dem job GPU = so .job trong chay/ co # GPU > 0; VRAM uoc = tong - (cua nguoi khac theo nvidia-smi) - (tong MiB da khai cua job minh dang chay) - 1200. Ke thua v4i (23:47, nguoi dung: «cu queue cuda0 thoi» -> CHI GPU 0. Ke thua v4h (23:42, nguoi dung: «giam bot GPU di, con 4 thoi» -> toi da 4 job GPU cung luc (dem pid cua minh tren nvidia-smi + cho dang giu 180 s). Ke thua v4g (23:09, nguoi dung: them 2 job GPU nua + gioi han 700 % CPU -> job GPU toi da MAXP+4 = 9 process, job CPU van toi da 5, CPU <= 700 %, ghim 33-39. Ke thua v4f (23:04, nguoi dung duyet: job GPU duoc them +2 process (toi da 7 neu 2 cai them la job GPU), job CPU van toi da 5; CPU van <= 500 %. Ke thua v4e (23:03, khi co cho trong thi phat job CAN GPU truoc job CPU — nguoi dung bao GPU 0 trong trong khi 5 cho la job CPU. Ke thua v4d (23:08, them le an toan 1200 MiB moi GPU — k02_vang_b_f0 OOM luc eval tren GPU 1 vi nguoi khac chiem them VRAM. Ke thua v4c (22:25, thay 1111b: dem process = so python .venv DANG CHAY; job ngoi cho khoa run_serial khong tinh — truoc do 2 job cho khoa giu 2 cho, GPU trong. Ke thua 1111b: phat nhanh — giu cho VRAM 180 s thay cho ngu 90 s sau moi lan phat). Viec = tep experts/P4/dem/hang/cho/*.job, phat theo THU TU TEN TEP (00_ smoke truoc, 10_ cong, 50_ chay du).
# Luat nguoi dung 10/11: toi da 5 process VA toi da 500 % CPU — cham 1 trong 2 thi NGUNG PHAT, viec cho tiep. Uu tien GPU 1, het VRAM moi sang GPU 0.
# Dau tep .job (tuy chon):  # GPU: <MiB can, 0 = khong GPU>   # DEP: <lenh bash, tra 0 khi du phu thuoc>
# Job chay voi: taskset -c 35-39, OMP=1, CUDA_VISIBLE_DEVICES=<gpu>, bien G=<gpu that>. Log: hang/log/<ten>.log; xong -> hang/xong/, loi -> hang/loi/ (kem .rc).
# Dung: setsid nohup taskset -c 35-39 bash experts/P4/dem/hang_doi_1111.sh &   ;  tao tep hang/DUNG de dung hang doi (khong dung job).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
H=experts/P4/dem/hang; Q=$H/hang_doi.log; MAXP=5; MAXC=600; MAXT=6
st() { echo "[$(date '+%d/%m %H:%M:%S')] $*" >> $Q; }
# process = max(so job dang song, so python .venv dang chay) — dem ca job cu (run_ft4v2_*, run_ssoup_all) va thu nghiem tay cua agent
njob() { pgrep -fc '^bash (experts/P4/dem/(run_ft4v2_fold|run_ft4v2_cham|run_ssoup_all)\.sh|experts/P4/dem/hang/chay/)'; }
npy() { pgrep -u "$USER" -fc '^\S*\.venv/bin/python'; }
nproc_() { ls $H/chay/*.job $H/chay1/*.job 2>/dev/null | wc -l; }   # v4n: dem CA cuda0 + cuda1   # v4l 13/11 16:00: chi dem job cua hang doi trong chay/ (agent cao chay ~30 python nhe -> v4k ngung phat, GPU trong); van giu tran CPU 700 %
cpu() { LC_ALL=C top -bn2 -d1 -u "$USER" -w 512 | awk '/^top -/{k++} k==2 && $12 ~ /python|ffmpeg|sox/ {s+=$9} END{print int(s+0)}'; }
declare -A GIU   # giu cho VRAM: "<gpu>:<epoch>" -> MiB, het han sau 180 s (job chua kip cap phat)
giu() { local g=$1 k s=0 now; now=$(date +%s); for k in "${!GIU[@]}"; do [ $(( now - ${k#*:} )) -gt 180 ] && { unset "GIU[$k]"; continue; }; [ "${k%%:*}" = "$g" ] && s=$(( s + GIU[$k] )); done; echo $s; }
MAXG=4
ncpu() { local n=0 x g; for x in $H/chay/*.job; do [ -f "$x" ] || continue; g=$(sed -n 's/^# GPU: *\([0-9]*\).*/\1/p' $x | head -1); [ "${g:-0}" -eq 0 ] && n=$((n+1)); done; echo $n; }   # v4k
ngpu() { local n=0 x g; for x in $H/chay/*.job; do [ -f "$x" ] || continue; g=$(sed -n 's/^# GPU: *\([0-9]*\).*/\1/p' $x | head -1); [ "${g:-0}" -gt 0 ] && n=$((n+1)); done; echo $n; }   # v4j: theo chay/
giu_all() { local k c=0 now; now=$(date +%s); for k in "${!GIU[@]}"; do [ $(( now - ${k#*:} )) -le 180 ] && c=$((c+1)); done; echo $c; }   # job vua phat chua kip len nvidia-smi
khai() { local s=0 x g; for x in $H/chay/*.job; do [ -f "$x" ] || continue; g=$(sed -n 's/^# GPU: *\([0-9]*\).*/\1/p' $x | head -1); s=$(( s + ${g:-0} )); done; echo $s; }
khac() { local g=$1 u; u=$(nvidia-smi -i $g --query-gpu=uuid --format=csv,noheader | tr -d ' '); nvidia-smi --query-compute-apps=pid,used_memory,gpu_uuid --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | awk -F, -v u=$u '$3==u {print $1, $2}' | while read p m; do [ "$(ps -o user= -p $p 2>/dev/null)" != "$USER" ] && echo $m; done | awk '{s+=$1} END{print s+0}'; }
gpu() { local need=$1 g t; for g in 0; do t=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i $g | tr -d ' '); [ $(( t - $(khac $g) - $(khai) - 1200 )) -ge "$need" ] && { echo $g; return; }; done; echo ""; }   # v4j
st "BAT DAU v4p (CPU <= 600 %; TONG <= $MAXT job ca 2 cuda; ghim nhan 20-26; CHI GPU 0; job GPU toi da $MAXG; CPU job toi da $MAXP; tong toi da $((MAXP+4)) process / $MAXC % CPU)"
while [ ! -f $H/DUNG_Q ]; do
  n=$(nproc_); c=$(cpu); phat=""
  if [ "$n" -lt $MAXT ] && [ "$c" -lt $MAXC ]; then   # v4n: tong <= MAXT job (ca 2 hang doi)   # v4f: cho chung toi da 7, job CPU chi khi n < 5
    for j in $(for x in $(ls $H/cho/*.job 2>/dev/null | sort); do n_=$(sed -n 's/^# GPU: *\([0-9]*\).*/\1/p' $x | head -1); echo "$([ "${n_:-0}" -gt 0 ] && echo 0 || echo 1) $x"; done | sort -s -k1,1 | cut -d" " -f2); do   # v4e: job GPU truoc
      ten=$(basename $j .job)
      dep=$(sed -n 's/^# DEP: //p' $j | head -1); [ -n "$dep" ] && { bash -c "$dep" > /dev/null 2>&1 || continue; }
      need=$(sed -n 's/^# GPU: *\([0-9]*\).*/\1/p' $j | head -1); need=${need:-0}; g=""
      [ "$need" -eq 0 ] && [ "$(ncpu)" -ge $MAXP ] && continue   # v4k: toi da 5 job CPU (dem theo chay/)
      if [ "$need" -gt 0 ] && [ "$(ngpu)" -ge $MAXG ]; then continue; fi   # v4h: toi da 4 job GPU
      if [ "$need" -gt 0 ]; then g=$(gpu $need); if [ -z "$g" ]; then case $ten in 9v_*) ls $H/chay/9v_*.job > /dev/null 2>&1 || break;; esac; continue; fi; fi   # 1811p: giu cho W8
      mv $j $H/chay/$ten.job
      st "PHAT $ten ${g:+GPU $g (can $need MiB)} [process $n, CPU $c %]"
      setsid nohup taskset -c 20-26 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
        HF_HOME=/GuestShare_NAS/WorkingSpace/Personal/longvnm/VoiceAudit_dl/.cache/hf CUDA_VISIBLE_DEVICES=${g:-} G=${g:-} \
        bash -c "bash $H/chay/$ten.job > $H/log/$ten.log 2>&1; rc=\$?; echo \$rc > $H/log/$ten.rc; if [ \$rc = 0 ]; then mv $H/chay/$ten.job $H/xong/; else mv $H/chay/$ten.job $H/loi/; fi; echo \"[\$(date '+%d/%m %H:%M:%S')] HET $ten rc=\$rc\" >> $Q" < /dev/null > /dev/null 2>&1 &
      [ -n "$g" ] && GIU["$g:$(date +%s)"]=$need
      phat=1; sleep 20; break
    done
  fi
  [ -z "$phat" ] && sleep 30
done
st "DUNG (co tep DUNG_Q)"
