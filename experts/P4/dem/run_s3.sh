#!/usr/bin/env bash
# P4 10/11: S3 — verify hoc them ung vien BAN VANG (p4_hoc_vangsau, 687 ban; nay tang de cu FT-4v song duoi vang nen H1 moi co nghia, h06).
# trich khung + fuse1 cho p4_hoc_vangsau -> ft2 / ft4v chambo 5 fold -> ft3_ghep ft4v -> cham_bo_moi vft4v_s3 --them-hoc -> @ 0,4 % + T4.5 -> S3_VERIFY_VANG.md. Dung: run_s3.sh <gpu>
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; L=experts/P4/dem/log; RS="bash .tmp_v6/wf/run_serial.sh"; B=p4_hoc_vangsau; t=vft4v_s3; OUT=experts/P4/dem/S3_VERIFY_VANG.md
export HF_HOME=/GuestShare_NAS/WorkingSpace/Personal/longvnm/VoiceAudit_dl/.cache/hf CUDA_VISIBLE_DEVICES=$1 FT_MEM_FRAC=0.30
loi() { echo "S3 LOI ở bước $1 (do script tự ghi) — xem log/s3_*.log" | $PY experts/P4/dem/ghi_context.py "§31 S3 LOI (tự ghi)" "S3 lỗi bước $1" > /dev/null; exit 1; }
[ -f experts/P4/oof/fuse1_$B.pkl ] || { $PY experts/P4/trich_khung.py chay --bo $B --gpu --threads 1 > $L/s3_trich.log 2>&1 && $PY experts/P4/trich_khung.py gop --bo $B >> $L/s3_trich.log 2>&1; } || loi trich_khung
for tag in ft2 ft4v; do for f in 0 1 2 3 4; do
  [ -f experts/P4/oof/ft_${tag}_f${f}_$B.pkl ] || $PY experts/P4/ft3.py chambo --fold $f --tag $tag --bo $B > $L/s3_chambo_${tag}_f$f.log 2>&1 || loi "chambo $tag f$f"
done; done
$PY -m experts.P4.ft3_ghep --tag ft4v > $L/s3_ghep.log 2>&1 || loi ft3_ghep
BO="p4_dieukien p4_dieukien_kenh"
$RS $PY -X utf8 -m experts.P4.cham_bo_moi --ban $t --p6-tron ft4v --them-hoc $B --cham-nat --bo $BO --jobs 1 > $L/s3_cham.log 2>&1 || loi cham_bo_moi
$RS $PY -m v6.product.ghep_thu --name p4_$t --col ghep=experts/P4/oof/$t.pkl:0 --col xoa=experts/P4/oof/$t.pkl:1 --f03 0.004 --freg 0.005 --fh 0.0025 > $L/gt_$t.log 2>&1
echo "# S3 — verify học thêm ứng viên bản vang ($(date '+%d/%m %H:%M'))" > $OUT
for n in vft4v_ns004 $t; do { echo; echo "## $n @ 0,4 %"; $RS $PY -X utf8 -B experts/P4/bao_3_dong.py --bound gt_p4_$n --f03 0.004 2>/dev/null | grep -E "^\| \(b\)"; $RS $PY -X utf8 -B experts/P4/bao_3_dong_en.py --bound gt_p4_$n --f03 0.004 2>/dev/null | grep -E "^\| \(b1\)"; } >> $OUT; done
for b in $BO; do
  $PY -X utf8 -m experts.P4.do_dieu_kien --tag ${t}_$b --bo $b --oof experts/P4/oof/$t.pkl experts/P4/oof/${t}_$b.pkl --rescore none > $L/dk_${t}_$b.log 2>&1
  { echo; echo "### T4.5 $b — $t"; grep -E "^\|" experts/P4/dem/DIEU_KIEN_${t}_$b.md | head -12; } >> $OUT
done
{ echo "S3 xong (do script tự ghi, Claude chưa đọc lại) — $OUT:"; grep -E "^## |\(b\)|\(b1\)|^\| (vang03|vang06|on10|app_zalo) " $OUT | head -20; } | $PY experts/P4/dem/ghi_context.py "§31 S3 verify học bản vang xong (tự ghi)" "vft4v_s3 @ 0,4 % + T4.5 — xem S3_VERIFY_VANG.md" > /dev/null
touch $L/s3.xong
