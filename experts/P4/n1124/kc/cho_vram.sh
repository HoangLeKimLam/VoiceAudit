#!/bin/bash
# 24/11: cho_vram.sh MIN lenh...  — cho toi khi GPU $G con >= MIN MiB THAT (nvidia-smi), giu khoa toi khi tien trinh da chiem >= 1000 MiB.
# Ly do: runner 2311b coi moi tien trinh cua user longvnm (ca MVA2027) la "job minh" nen danh gia thua VRAM -> job OOM luc khoi dong (9j_01..03).
MIN=$1; shift; exec 9>/data/work/longvnm/local/VoiceAudit_longvnm/experts/P4/dem/hang/vram_${G:-0}.lock; flock 9
con() { nvidia-smi -i ${G:-0} --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | awk -F', ' '{print $1-$2}'; }
t0=$(date +%s); until [ "$(con)" -ge "$MIN" ]; do sleep 20; done; echo "cho_vram: GPU ${G:-0} con $(con) MiB sau $(( $(date +%s) - t0 )) s" >&2
"$@" 9>&- & P=$!
for k in $(seq 1 90); do sleep 5; kill -0 $P 2>/dev/null || break
  u=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -F', ' -v p=$P '$1==p{print $2}'); [ "${u:-0}" -ge 1000 ] && break; done
flock -u 9; exec 9>&-; wait $P
