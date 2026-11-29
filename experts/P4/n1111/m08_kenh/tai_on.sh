#!/usr/bin/env bash
# m08_kenh: tai ngan hang on KHONG giao voi 60 tep MUSAN (data/musan_noise/noise) ma FT-4v da hoc (vang_on) va on10 / on25 cu dung.
#   MS-SNSD (github microsoft/MS-SNSD, ma MIT; on: Freesound CC0 + DEMAND CC BY-SA 3.0). Bo loai co tieng noi (Babble, Neighbor*, Airport*).
#   test  = noise_test (khong tieng noi) + 8 tep moi truong DEMAND trong noise_train (Bus Car Field Kitchen Office Square Traffic Washing)  -> bo CHAM on10b/c, on25b
#   train = noise_train freesound (khong tieng noi) + 8 tep moi truong con lai                                                             -> ngan hang HOC y 2 (cung 60 MUSAN)
#   dev   = DEMAND NRIVER + OMEETING 16 kHz (zenodo 1227121, CC BY-SA 3.0), 16 kenh -> cong fold 0 y 2 (khong trung test / train)
# Tiep tuc duoc (bo qua tep da co). Dung: bash experts/P4/n1111/m08_kenh/tai_on.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
O=experts/P4/cache/n1111_m08_kenh/on; mkdir -p $O/test $O/train $O/dev
API=https://api.github.com/repos/microsoft/MS-SNSD/contents; RAW=https://raw.githubusercontent.com/microsoft/MS-SNSD/master
TEST_ENV="Bus Car Field Kitchen Office Square Traffic Washing"
for d in noise_test noise_train; do
  curl -s --retry 3 --max-time 60 $API/$d | python3 -c "import json,sys; [print(x['name']) for x in json.load(sys.stdin) if x['name'].endswith('.wav')]" > $O/ds_$d.txt || exit 1
  while read -r f; do
    b=${f%.wav}; t=${b%%_*}; t=${t%%[0-9]*}
    case "$t" in Babble|Neighbor|NeighborSpeaking|AirportAnnouncements|AirportAnnouncement) continue;; esac
    if [ $d = noise_test ]; then dst=test; elif [[ " $TEST_ENV " == *" $t "* ]]; then dst=test; else dst=train; fi
    [ -s $O/$dst/$f ] || curl -s -L --retry 3 --max-time 600 -o $O/$dst/$f "$RAW/$d/$f" || { echo "loi $f"; exit 1; }
  done < $O/ds_$d.txt
done
for e in NRIVER OMEETING; do
  [ -s $O/dev/${e}_ch01.wav ] && continue
  curl -s -L --retry 3 --max-time 1800 -o $O/$e.zip "https://zenodo.org/records/1227121/files/${e}_16k.zip" || { echo "loi $e"; exit 1; }
  python3 - "$O/$e.zip" "$O/dev" "$e" <<'PY' || exit 1
import sys, zipfile, os
z = zipfile.ZipFile(sys.argv[1])
for n in z.namelist():
    if n.endswith(".wav"):
        open(os.path.join(sys.argv[2], f"{sys.argv[3]}_{os.path.basename(n)}"), "wb").write(z.read(n))
PY
  rm -f $O/$e.zip
done
for s in test train dev; do echo "$s: $(ls $O/$s/*.wav 2>/dev/null | wc -l) tep, $(du -sh $O/$s | cut -f1)"; done
