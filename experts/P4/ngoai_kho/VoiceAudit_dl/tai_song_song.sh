#!/usr/bin/env bash
# Tai du_lieu_P<k>.tar tu HF bang N luong Range, bu manh dut, kiem sha256 voi oid LFS. Dung: bash tai_song_song.sh 3 <sha256> [N]
set -u
k=$1; SHA=$2; N=${3:-16}
U="https://huggingface.co/datasets/kimlam1410/VoiceAudit_testD/resolve/main/du_lieu_P$k.tar"
D="$(dirname "$0")"; P="$D/parts_P$k"; mkdir -p "$P"
T=$(curl -sIL "$U" | awk 'tolower($1)=="content-length:"{v=$2} END{gsub("\r","",v); print v}')
C=$(( (T+N-1)/N ))
seg() { local i=$1 a=$((i*C)) b=$(( i*C+C-1 )); [ $b -ge $T ] && b=$((T-1)); local f="$P/part_$(printf %02d $i)" want=$((b-a+1))
  for try in 1 2 3 4 5 6; do s=$( [ -f "$f" ] && stat -c %s "$f" || echo 0 ); [ $s -ge $want ] && return 0
    curl -sSL -r $((a+s))-$b "$U" >> "$f"; done; echo "manh $i van thieu" >&2; }
for i in $(seq 0 $((N-1))); do seg $i & done; wait
cat "$P"/part_* > "$D/du_lieu_P$k.tar" && rm -r "$P"
got=$(sha256sum "$D/du_lieu_P$k.tar" | cut -d' ' -f1)
[ "$got" = "$SHA" ] && echo "P$k OK $T byte" || { echo "P$k SAI SHA $got"; exit 1; }
