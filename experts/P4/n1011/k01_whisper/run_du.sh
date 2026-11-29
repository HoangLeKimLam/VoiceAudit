#!/usr/bin/env bash
# k01_whisper CHAY DU (do cong xep): cham_wh nen ft4v, bien the $1, kenh $2, moi bo -> oof/k01_whisper_ft4v_<v>[_g]_<bo>.pkl ; du.xong
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; K=experts.P4.n1011.k01_whisper; RS="bash .tmp_v6/wf/run_serial.sh"; CD=experts/P4/cache/n1011_k01_whisper
V=$1; KENH=$2; . experts/P4/n1011/k01_whisper/bo.sh
OMP_NUM_THREADS=1 $PY -X utf8 -m $K.cham_wh --p6-tron ft4v --wh --bo $BO > $CD/du_feat.log 2>&1 || exit 1          # dac trung bo -> cache, ngoai khoa
OMP_NUM_THREADS=1 $RS $PY -X utf8 -m $K.cham_wh --p6-tron ft4v --wh $V --wh-kenh $KENH --cham-nat --bo $BO > $CD/du.log 2>&1 || exit 1
touch $CD/du.xong; echo HET
