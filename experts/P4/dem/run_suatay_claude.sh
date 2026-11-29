#!/usr/bin/env bash
# P4 07/11: bo T4.7 «quy trinh sua tay, nguoi sua Claude» (P0 cho phep) -> p4_suatay_claude -> cham fuse1 / verify_v1 (chi CHAM, khong hoc).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; L=experts/P4/dem/log; G=../VoiceAudit_dl/goi_sua_tay; B=p4_suatay_claude
st() { echo "[$(date '+%d/%m %H:%M:%S')] $*" | tee -a $L/run_suatay_claude.log; }
$PY - <<'PY' || exit 1
import json, glob
G = "../VoiceAudit_dl/goi_sua_tay/_claude"
p = sorted((x for f in sorted(glob.glob(G + "/ke_hoach_[0-9]*.json")) for x in json.load(open(f, encoding="utf-8"))), key=lambda x: x["n"])
assert len(p) == 160 and len({x["goc"] for x in p}) == 160, len(p)
json.dump(p, open(G + "/ke_hoach.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
print("ke hoach", len(p))
PY
$PY -m experts.P4.claude_sua_tay ap | tee -a $L/run_suatay_claude.log || exit 1
$PY -m experts.P4.sua_tay $G/_claude/da_sua --goc-manifest data_labels/v6/natvi/manifest.json data_labels/v6/naten/manifest.json \
    --bo $B --nguon-sua claude_quy_trinh_tay --nguoi claude --cong-cu "Claude: python theo thao tac Audacity (P0 cho phep 07/11)" | tee -a $L/run_suatay_claude.log
$PY -m v6.data.kiem_bo data_labels/v6/$B/manifest.json --moi 2>&1 | tail -3 | tee -a $L/run_suatay_claude.log
$PY -m v6.data.lockbox check data_labels/v6/$B/manifest.json 2>&1 | tail -3 | tee -a $L/run_suatay_claude.log
st "trich khung"
CUDA_VISIBLE_DEVICES=${GPU:-} $PY experts/P4/trich_khung.py chay --bo $B ${GPU:+--gpu} --threads 12 > $L/trich_$B.log 2>&1 || { st "trich loi"; exit 1; }
$PY experts/P4/trich_khung.py gop --bo $B 2>&1 | tail -1 | tee -a $L/run_suatay_claude.log
st "cham"
OMP_NUM_THREADS=8 bash .tmp_v6/wf/run_serial.sh $PY -X utf8 -m experts.P4.cham_bo_moi --ban fcombo --bo $B --jobs 16 > $L/cham_fcombo_$B.log 2>&1 || { st "cham loi"; exit 1; }
st "HET"
