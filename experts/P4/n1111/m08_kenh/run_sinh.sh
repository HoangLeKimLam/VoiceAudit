#!/usr/bin/env bash
# m08_kenh buoc a (CPU): tai on moi (tai_on.sh) -> sinh bo m08_dieukien2 (sinh_dk2.py, 1 luong) -> kiem_bo + lockbox
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; B=m08_dieukien2
export PATH=/data/work/longvnm/local/VoiceAudit_dl/ffmpeg_static/ffmpeg-7.0.2-amd64-static:$PATH
bash experts/P4/n1111/m08_kenh/tai_on.sh || { echo "tai on LOI"; exit 1; }
$PY experts/P4/n1111/m08_kenh/sinh_dk2.py --smoke || { echo "smoke sinh LOI"; exit 1; }
FT4_KIEU=vang:0.55,vang_on:0.25,on:0.20 FT4_BANK=rir_bank_day.npz $PY experts/P4/n1111/m08_kenh/ft4n.py selftest || { echo "ft4n selftest LOI"; exit 1; }
$PY experts/P4/n1111/m08_kenh/sinh_dk2.py --jobs 1 || { echo "sinh LOI"; exit 1; }
$PY -m v6.data.kiem_bo data_labels/v6/$B/manifest.json --moi 2>&1 | tail -5
$PY -m v6.data.lockbox check data_labels/v6/$B/manifest.json 2>&1 | tail -3
echo "SINH XONG"
