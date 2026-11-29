#!/usr/bin/env bash
# k01_whisper CHAM (sau du.xong): T4.5 dieukien / kenh + bo bao (MOPHONG) + RTF -> N1011_K01_WHISPER.md (noi tiep phan cong) + CONTEXT
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; CD=experts/P4/cache/n1011_k01_whisper; OUT=experts/P4/dem/N1011_K01_WHISPER.md; D=experts/P4/dem
V=$1; KENH=$2; S=""; [ "$KENH" = 0 ] && S=_g; NM=k01_whisper_ft4v_$V$S; . experts/P4/n1011/k01_whisper/bo.sh
echo -e "\n# Chạy đủ nền ft4v: $NM ($(date '+%d/%m %H:%M'))" >> $OUT
for b in p4_dieukien p4_dieukien_kenh; do
  $PY -X utf8 -m experts.P4.do_dieu_kien --tag k01wh_$b --bo $b --oof experts/P4/oof/$NM.pkl experts/P4/oof/${NM}_$b.pkl --rescore none > $CD/dk_$b.log 2>&1 || exit 1
  { echo; echo "### T4.5 $b — vft4v"; grep -E "^\|" $D/DIEU_KIEN_vft4v_$b.md | head -12; echo; echo "### T4.5 $b — $NM"; grep -E "^\|" $D/DIEU_KIEN_k01wh_$b.md | head -12; } >> $OUT
done
{ echo; echo "### Bộ báo (MOPHONG, ngân sách 0,5 %/kênh; trên: vft4v, dưới: $NM; suatay_claude CHỈ BÁO)"; echo "| cond | vi thay | vi chen | vi xoa | vi vu oan | en thay | en chen | en xoa | en vu oan |"; echo "|---|---|---|---|---|---|---|---|---|"
  for b in $BO; do [ $b = p4_dieukien ] && continue
    grep -E "^\| vft4v \|" $D/MOPHONG_vft4v_$b.md | sed "s/^| vft4v |/| $b vft4v |/"
    grep -E "^\| $NM \|" $CD/MOPHONG_${NM}_$b.md | sed "s/^| $NM |/| $b k01 |/"; done; } >> $OUT
{ echo; echo "### RTF CPU 1 luồng (wh.py rtf)"; cat $CD/rtf.txt 2>/dev/null | grep RTF; } >> $OUT
{ echo "k01_whisper xong (do job tự ghi, Claude chưa đọc lại) — $OUT:"; grep -E "^## (Chọn|CỔNG)|^### gt_|^\| \(b1?\)|^\| (goc|vang03|on10|app_zalo_tin_nhan|app_goi_ghi_lai) |^RTF" $OUT | head -40; } \
  | $PY experts/P4/dem/ghi_context.py "§32 k01_whisper xong (tự ghi)" "whisper L4 W06 vào verify vi ($NM): 7a / 7b @ 0,4 %, dải đuôi, T4.5, RTF — xem N1011_K01_WHISPER.md" > /dev/null
echo HET
