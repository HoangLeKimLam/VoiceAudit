#!/usr/bin/env bash
# k06_xoa_en: KET — dai duoi cac ban moi (S6 vft4vsp, S4 vft4v2, S8 vft4soups1, ft4vs2, S9 vft4vsp3 neu co) + S1-en cua chung -> luat chon dinh truoc (bang.py)
# -> neu NHAN: tron theo ngon ngu (vi = vft4v, en = ban chon) + mo phong LID sai 17 % -> ghep_thu + dai -> N1011_K06_XOA_EN.md + CONTEXT.
# (ft4ws1 / soup seed 1 do Claude chinh chay: S8 vft4soups1, S9 vft4vsp3 — ket2 dua vao.) Dung: ket.sh <nhan: ket1|ket2>
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; RS="bash .tmp_v6/wf/run_serial.sh"; K=experts/P4/n1011/k06_xoa_en; OUT=experts/P4/dem/N1011_K06_XOA_EN.md; H=experts/P4/dem/hang
gt() { [ -f .tmp_v6/cache/boundary_oof_gt_p4_$1.pkl ] || $RS $PY -m v6.product.ghep_thu --name p4_$1 --col ghep=experts/P4/oof/$1.pkl:0 --col xoa=experts/P4/oof/$1.pkl:1 --f03 0.004 --freg 0.005 --fh 0.0025 | tail -1; }
for n in vft4vsp vft4v2 vft4soups1 vft4vs2 vft4vsp3; do
  [ -f .tmp_v6/cache/boundary_oof_gt_p4_${n}_ns004.pkl ] && [ -f experts/P4/oof/f1p_${n#v}.pkl ] || { echo "chua co $n"; continue; }
  bash $K/bien.sh $n
done
c=$($PY $K/bang.py --chon); echo "chon en: '${c}'"
if [ -n "$c" ]; then
  $PY $K/tron.py --vi vft4v --en $c --out k06_xoa_en_nop_$1 && gt k06_xoa_en_nop_$1
  $PY $K/tron.py --vi vft4v --en $c --out k06_xoa_en_nop_$1_lid17 --lid-sai 0.17 --seed 0 && gt k06_xoa_en_nop_$1_lid17
  bash $K/dai.sh gt_p4_k06_xoa_en_nop_$1 gt_p4_k06_xoa_en_nop_$1_lid17
fi
{ echo; echo "## $1 — dải đuôi + luật chọn định trước ($(date '+%d/%m %H:%M'))"; echo
  echo "Ghi chú: nop_$1 = trộn theo ngôn ngữ (vi vft4v, en = bản chọn), nop_$1_lid17 = như trên nhưng 17 % tệp en bị LID gọi vi (lấy điểm vft4v)."; echo
  $PY $K/bang.py; } >> $OUT
B=$($PY $K/bang.py)
{ echo "k06_xoa_en $1 (do script tự ghi, Claude chưa đọc lại) — experts/P4/dem/N1011_K06_XOA_EN.md. Luật chọn định trước: D = trung bình 7b en (b1) qua f03 0,2–2 %; họ nhận khi ≥ 2 bản đều ≥ nền(vft4v, vft4vs1) + 0,03."
  grep -E "^- " <<< "$B"; } | $PY experts/P4/dem/ghi_context.py "§32 k06_xoa_en $1 (tự ghi)" "7b en dải đuôi + chọn thành viên theo ngôn ngữ — xem N1011_K06_XOA_EN.md" > /dev/null
echo "ket $1 xong"
