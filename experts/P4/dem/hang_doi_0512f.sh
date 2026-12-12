# P4 05/12 22:55 (0512f = 0512e nhung GHIM moi job vao 5 nhan 20-24 => tran 500 % giu bang phan cung; BO cong 'CPU + 100 x job moi < 400' (cong do lam hang chi dung ~300 %: 5 manh 9b_tt ghim 20-22, 59 %/manh, 156 bo trong); MAXP 6. Long 05/12 22:40 «thay 156 trong kia». Dung: tao hang/DUNG_0512F.
# P4 05/12 17:35 (0512e = 0512d nhung chi PHAT khi CPU + 100 x (job phat < 30 s) < MAXC - 100, va 1 job / vong: 17:30 do 688 % (6 job x ~100 % + MVA2027 cung user) > tran 500 % cua Long). Dung: tao hang/DUNG_0512E.
# P4 05/12 16:35 (0512d = 0512c, sua con(): VRAM that cung TRU khai cua job moi phat < 120 s (0512c chi tru o nhanh uoc -> 16:24 phat 3 job trong 4 s, 43_bg_cache + 91_lc_91 OOM). con = min(tong - khac - khai_moi - 1200, tong - dung_that - 1300 - khai_moi). Dung: tao hang/DUNG_0512D.
# P4 05/12 16:30 (0512c = 0512b nhung khai() chi tinh job GPU MOI PHAT (< 120 s, mtime cham luc phat); job cu hon tinh theo VRAM THAT (dung - 1300): job tr3 khai 2900 ma dung 1,8-2,4 GB -> 0512b de trong ~3,5 GB. Long «gianh tung vram». OOM -> tu_xep_lai_oom.sh xep lai). Dung: tao hang/DUNG_0512C.
# P4 05/12 16:05 (0512b = 0512a nhung BO tran <= 2 job GPU tren cuda0, chi chan theo VRAM THAT; mo lai cuda1 (<= 2 job, dung chung, chua 1,3 GB that): Long «chay all di, co gi xep het len 156, quet moi 1s gianh tung vram»). Dung: tao hang/DUNG_0512B.
#!/usr/bin/env bash
# P4 05/12 12:40 (0512a = 2911a nhung job GPU CHI len cuda0 (<= 2 job): Long «nhung gi can chay thi xep het len cuda0 156 di»). Dung: tao hang/DUNG_0512A.
# P4 29/11 toi (2911a = 2611b nhung VONG 1 s): Long «queue len ca 2 cuda, quet moi 1s, cuda nao trong nhay vao». cuda0 <= 2 + cuda1 <= 2 job GPU, tran VRAM that ca 2 card. Dung: tao hang/DUNG_2911A.
# P4 24/11 11:50 (2411a = 2311b + job GPU moi duoc len CA cuda1 (<= 2 job, chua >= 1,3 GB that): Long «cho dung cuda1 luon di»; va cuda0 cung bi tran theo VRAM THAT (tong - dang dung - 1300) vi khac() khong thay tien trinh cung user ngoai hang doi (MVA2027 4,9 GB -> 3 job OOM 24/11)). Truoc:
# P4 23/11 09:10 (2311b = 2311a nhung cuda0 TOI DA 2 job GPU cua minh: Long «xep them 1 job len cuda0»). Truoc: P4 23/11 07:15 (2311a = 2211a + cuda0 TOI DA 1 job GPU cua minh: Long «nha job vua chay tren cuda0, bay gio chi duoc chay 1 job»; job CPU van chay). Truoc: P4 22/11 00:15 (2211a = 2011a + job GPU MOI chi len cuda0: Long «cac job sau nay don len cuda0»; job dang chay o cuda1 de yen). Truoc: P4 20/11 23:20 (2011a = 1811y + cuda1 CHUA >= 1,3 GB THAT: Long «nho chua cho cuda1 du tam 1.3gb»; con(1) = min(uoc theo khai, tong - dang dung THAT - 1300)). Truoc: P4 20/11 20:20 (1811y = cuda1 TOI DA 2 job: Long «xep them 1 job len cuda1 di»). Truoc: 1811x = 1811w + cuda1 TOI DA 1 job cua minh: Long «nha bot 1 fold cuda1, vi cuda do share»). Truoc: P4 19/11 17:40 (1811w = 1811v + CPU <= 500 %: Long «toi da 400-500 % cpu, quet moi 5s»). Truoc: 1811v = 1811u + chu ky DUNG 5 s: Long «phai quet moi 5s»; ngu = 5 s tru thoi gian vong). Goc: P4 18/11 22:15 (Long: «cu queue toan bo job len ca 2 cuda, check lien tuc 5 s, uu tien job chiem nhieu VRAM, dac biet job gan 10 GB»).
# HANG DOI HOP NHAT thay hang_doi_1811p.sh (cuda0) + hang_doi_1811g1e.sh (cuda1):
#  - doc CA hang/cho/ va hang/cho1/; job GPU dat len cuda nao du VRAM (dang chay: chay/ = cuda0, chay1/ = cuda1, giu tuong thich voi job cu);
#  - job GPU san sang (DEP dat) xep theo # GPU GIAM DAN (roi ten); dat theo best-fit (GPU con it VRAM nhat ma van vua -> de lo lon cho job lon);
#  - job LON NHAT san sang ma khong vua GPU nao -> GIU 1 GPU cho no (GPU ma no co the vua khi job cua minh xong, it VRAM khai cua minh nhat);
#    job nho hon khong duoc dat len GPU dang giu;
#  - job CPU (# GPU 0) phat sau job GPU, CUDA_VISIBLE_DEVICES rong.
# Tran: tong <= 6 job (chay/ + chay1/), CPU <= 500 %, job CPU <= 5, ghim nhan 20-26. VRAM uoc = tong - (cua nguoi khac) - (da khai cua job minh tren GPU do) - 1200.
# Vong 1 s. DEP da dat duoc nho (file xong/ khong mat). Nhat ky hang/hang_doi_u.log. Dung: tao hang/DUNG_0512F.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
H=experts/P4/dem/hang; Q=$H/hang_doi_u.log; MAXT=6; MAXC=500; MAXP=6; LE=1200
DIR=("$H/chay" "$H/chay1")
st() { echo "[$(date '+%d/%m %H:%M:%S')] $*" >> $Q; }
hdr() { local g; g=$(sed -n 's/^# GPU: *\([0-9]*\).*/\1/p' "$1" | head -1); echo "${g:-0}"; }
tong() { ls $H/chay/*.job $H/chay1/*.job 2>/dev/null | wc -l; }
ncpu() { local n=0 x; for x in $H/chay/*.job $H/chay1/*.job; do [ -f "$x" ] || continue; [ "$(hdr $x)" -eq 0 ] && n=$((n+1)); done; echo $n; }
cpu() { LC_ALL=C top -bn2 -d1 -u "$USER" -w 512 | awk '/^top -/{k++} k==2 && $12 ~ /python|ffmpeg|sox/ {s+=$9} END{print int(s+0)}'; }
khai() { local s=0 x n=$(date +%s); for x in ${DIR[$1]}/*.job; do [ -f "$x" ] || continue; [ $(( n - $(stat -c %Y "$x") )) -lt 120 ] || continue; s=$(( s + $(hdr $x) )); done; echo $s; }
TOT=(); UU=()
for g in 0 1; do TOT[$g]=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i $g | tr -d ' '); UU[$g]=$(nvidia-smi -i $g --query-gpu=uuid --format=csv,noheader | tr -d ' '); done
khac() { nvidia-smi --query-compute-apps=pid,used_memory,gpu_uuid --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | awk -F, -v u=${UU[$1]} '$3==u {print $1, $2}' | while read p m; do [ "$(ps -o user= -p $p 2>/dev/null)" != "$USER" ] && echo $m; done | awk '{s+=$1} END{print s+0}'; }
con() { local a=$(( TOT[$1] - $(khac $1) - $(khai $1) - LE )) u b; if true; then u=$(nvidia-smi -i $1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d " "); b=$(( TOT[$1] - u - 1300 - $(khai $1) )); [ $b -lt $a ] && a=$b; fi; echo $a; }
moi() { local n=0 x t=$(date +%s); for x in $H/chay/*.job $H/chay1/*.job; do [ -f "$x" ] && [ $(( t - $(stat -c %Y "$x") )) -lt 30 ] && n=$((n+1)); done; echo $n; }
tran() { echo $(( TOT[$1] - $(khac $1) - LE )); }          # VRAM toi da cho job minh tren GPU nay (khi moi job minh xong)
declare -A OK
san() { local j=$1 ten dep; ten=$(basename $j .job); [ -n "${OK[$ten]:-}" ] && return 0
  dep=$(sed -n 's/^# DEP: //p' $j | head -1)
  if [ -z "$dep" ] || bash -c "$dep" > /dev/null 2>&1; then OK[$ten]=1; return 0; fi; return 1; }
phat() {   # $1 job, $2 gpu ("" = CPU), $3 ghi chu
  local j=$1 g=$2 ten d; ten=$(basename $j .job); d=${DIR[${g:-0}]}
  mv $j $d/$ten.job || return 1; touch $d/$ten.job
  st "PHAT $ten ${g:+GPU $g }$3 [tong $(tong)]"
  setsid nohup taskset -c 20-24 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    HF_HOME=/data/work/longvnm/local/VoiceAudit_dl/.cache/hf CUDA_VISIBLE_DEVICES=${g:-} G=${g:-} \
    bash -c "bash $d/$ten.job > $H/log/$ten.log 2>&1; rc=\$?; echo \$rc > $H/log/$ten.rc; if [ \$rc = 0 ]; then mv $d/$ten.job $H/xong/; else mv $d/$ten.job $H/loi/; fi; echo \"[\$(date '+%d/%m %H:%M:%S')] HET $ten rc=\$rc\" >> $Q" < /dev/null > /dev/null 2>&1 &
}
st "BAT DAU 0512f (ghim 20-24 = tran 500 % cung, khong cong CPU, toi da 6 job CPU; VRAM that - khai job < 120 s; cuda0 theo VRAM that, khong tran so job; cuda1 <= 2 job) (2 cuda hop nhat; uu tien VRAM lon + giu GPU cho job lon nhat; vong 1 s; tong <= $MAXT; CPU <= $MAXC %)"
GIUCU=""
while [ ! -f $H/DUNG_0512F ]; do
  T0=$(date +%s%N)
  if [ "$(tong)" -lt $MAXT ]; then   # 0512f: CPU <= 500 % nho ghim 20-24 (5 nhan)
    giu=""; PH=""
    while read -r need ten j; do
      [ -n "$j" ] || continue
      [ "$(tong)" -lt $MAXT ] || break
      best=""; bc=999999
      for g in 0 1; do   # 05/12 16:05: Long «xep het len 156, gianh tung vram»
        [ "$g" = "$giu" ] && continue
        [ "$g" = 1 ] && [ "$(ls $H/chay1/*.job 2>/dev/null | wc -l)" -ge 2 ] && continue   # cuda1 dung chung: <= 2 job
        c=$(con $g); [ "$c" -ge "$need" ] && [ "$c" -lt "$bc" ] && { best=$g; bc=$c; }
      done
      if [ -n "$best" ]; then phat $j $best "(can $need MiB, con $bc MiB)"; PH=1; break; fi   # 1 job / vong: do lai CPU truoc job sau
      if [ -z "$giu" ]; then                                   # job lon nhat chua vua: giu GPU cho no
        k0=0; k1=1
        for g in $( [ "$k0" -le "$k1" ] && echo 0 1 || echo 1 0 ); do [ "$(tran $g)" -ge "$need" ] && { giu=$g; break; }; done
        [ -n "$giu" ] && [ "$giu:$ten" != "$GIUCU" ] && { st "GIU GPU $giu cho $ten (can $need MiB)"; GIUCU="$giu:$ten"; }
      fi
    done < <(for j in $H/cho/*.job $H/cho1/*.job; do [ -f "$j" ] || continue; n=$(hdr $j); [ "$n" -gt 0 ] || continue; san $j || continue; echo "$n $(basename $j .job) $j"; done | sort -k1,1nr -k2,2)
    if [ -z "$PH" ] && [ "$(tong)" -lt $MAXT ] && [ "$(ncpu)" -lt $MAXP ]; then
      for j in $(for x in $H/cho/*.job $H/cho1/*.job; do [ -f "$x" ] && echo "$(basename $x) $x"; done | sort | cut -d' ' -f2); do
        [ "$(hdr $j)" -eq 0 ] || continue; san $j || continue
        phat $j "" "CPU"; break
      done
    fi
  fi
  dt=$(( ($(date +%s%N) - T0) / 1000000 )); [ $dt -lt 1000 ] && sleep $(awk -v d=$dt "BEGIN{print (1000-d)/1000}")
done
st "DUNG (co tep DUNG_0512F)"
