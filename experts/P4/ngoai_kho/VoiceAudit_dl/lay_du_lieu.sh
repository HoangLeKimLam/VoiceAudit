#!/usr/bin/env bash
# Kiem SHA P2/P3, tai P5 + P1 (16 luong), roi trich CHON LOC vao kho P4 (--skip-old-files: khong de tep da co).
D=/data/work/longvnm/local/VoiceAudit_dl; R=/data/work/longvnm/local/VoiceAudit_longvnm
cd "$D"
chk() { [ "$(sha256sum du_lieu_P$1.tar | cut -d' ' -f1)" = "$2" ] && echo "P$1 SHA OK" || { echo "P$1 SHA SAI"; return 1; }; }
chk 2 635e6fc982dc0adb459f2b024d26ad53c52a5dc19f8df35d7fd007351145bb7c
chk 3 7a40ff135be6bf5011e15eaabdf96254c7c25b76157b576f6f45c974284af936 || { rm -f du_lieu_P3.tar; bash tai_song_song.sh 3 7a40ff135be6bf5011e15eaabdf96254c7c25b76157b576f6f45c974284af936; }
[ -f du_lieu_P5.tar ] || bash tai_song_song.sh 5 cd143a23b153b7eaa95459868d7a31c1aaa6d0dddf273732dc99ab96b3a485d2
[ -f du_lieu_P1.tar ] || bash tai_song_song.sh 1 bf8cb7df9040f0db0ca52cfc6115b1c098602d6bcff420ce66ba0836d2acba34
x() { echo "[$(date +%T)] trich P$1: ${*:2}"; tar -xf "$D/du_lieu_P$1.tar" --no-same-owner --skip-old-files -C "$R" --wildcards "${@:2}" 2>&1 | grep -v "Not found in archive" | head -5; }
x 3 './data_labels/v6/natvi/*' './data_labels/v6/naten/*' './data_labels/v6/benign/*'
x 5 './data_labels/v6/natvi/*' './data_labels/v6/naten/*' './data/musan_noise/*' './data/natural_v6/*'
x 1 './data_labels/v6/natvi/*' './data_labels/v6/naten/*' './data_labels/suites/*'
x 2 './data/scrape/*' './data/real_pilot/*' './.tmp_v6/cache/tcn_*' './.tmp_v6/cache/ft_*'
cd "$R" && echo "git: $(git status --short | wc -l) dong thay doi ngoai experts/lanes:" && git status --short | grep -v -E "experts/|lanes/" | head
echo "wav natvi/naten: $(find data_labels/v6/natvi data_labels/v6/naten -name '*.wav' | wc -l)"
du -sh data/* data_labels/v6/* 2>/dev/null
echo "[$(date +%T)] HET_LAY_DU_LIEU"
