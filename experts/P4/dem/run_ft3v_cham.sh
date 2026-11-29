#!/usr/bin/env bash
# P4 09/11: doi ft3v du 5 fold -> FT dung rieng (ft3_so: ft2 / D' / D3) + fuse1' -> verify (run_ft3_ens.sh ft3v) + T4.5 (do_dieu_kien p4_dieukien) -> tu ghi CONTEXT
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; L=experts/P4/dem/log
for f in 0 1 2 3 4; do until [ -f $L/ft3_ft3v_f$f.xong ]; do grep -q "ft3v f$f .*LOI" $L/run_ft3_5fold.log && { echo "ft3v f$f LOI (do script tự ghi)" | $PY experts/P4/dem/ghi_context.py "§26 ft3v LOI (tự ghi)" "job D3 lỗi" > /dev/null; exit 1; }; sleep 120; done; done
$PY -X utf8 -m experts.P4.ft3_so --folds 0 1 2 3 4 --arms ft2 ft3d ft3v > $L/ft3_so_ft3v.log 2>&1; cp experts/P4/dem/FT3_SO_5F.md experts/P4/dem/FT3_SO_5F_ft3v.md
bash experts/P4/dem/run_ft3_ens.sh ft3v
$PY -X utf8 -m experts.P4.do_dieu_kien --tag vft3v_p4_dieukien --bo p4_dieukien --oof experts/P4/oof/vft3v.pkl experts/P4/oof/vft3v_p4_dieukien.pkl --rescore none > $L/dk_vft3v.log 2>&1
{ echo "D3 (ft3v = D′ + vang sau khi sửa) 5 fold xong (do script tự ghi, Claude chưa đọc lại). FT dùng riêng ft2 / D′ / D3 — dk vang:"; grep -E "^\| dk (goc|vang03|vang06|vang10) " experts/P4/dem/FT3_SO_5F_ft3v.md | head -8; echo "T4.5 vft3v:"; grep -E "^\|" experts/P4/dem/DIEU_KIEN_vft3v_p4_dieukien.md | head -12; } \
  | $PY experts/P4/dem/ghi_context.py "§26 D3 vang sau khi sửa (tự ghi)" "ft3v 5 fold + verify + T4.5 — xem FT3_SO_5F_ft3v.md, FT3_ENS.md, DIEU_KIEN_vft3v_p4_dieukien.md" > /dev/null
