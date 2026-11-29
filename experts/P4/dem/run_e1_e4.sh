#!/usr/bin/env bash
# P4 08/11: chay NGAM E4 (vu oan tren tep that ngoai) roi E1 buoc 0 (cong luoi AAC) — lanes/P4/NGHIEN_CUU_0711.md §5. Tu ghi ket qua vao CONTEXT.md.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; L=experts/P4/dem/log; RS="bash .tmp_v6/wf/run_serial.sh"; LOG=$L/run_e1_e4.log
st() { echo "[$(date '+%d/%m %H:%M:%S')] $*" | tee -a $LOG; }
echo $$ > $L/run_e1_e4.pid
SETS="p4_that_ngoai_cvvi p4_that_ngoai_fosd p4_that_ngoai_vlsp p4_that_ngoai_cven"
# ---- E4 ----
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1 2>/dev/null | tr -d ' ' || echo 0)
if [ "${free:-0}" -ge 3500 ]; then G="--gpu"; export CUDA_VISIBLE_DEVICES=1; else G="--threads 8"; export CUDA_VISIBLE_DEVICES=; fi
st "E4 trich khung ($G, GPU1 trong ${free} MiB)"
for b in $SETS; do
  $PY experts/P4/trich_khung.py chay --bo $b $G > $L/trich_$b.log 2>&1 || { st "E4 trich loi $b"; continue; }
  $PY experts/P4/trich_khung.py gop --bo $b 2>&1 | tail -1 | tee -a $LOG
done
unset CUDA_VISIBLE_DEVICES
st "E4 cham verify_v1 (fcombo)"
OMP_NUM_THREADS=8 $RS $PY -X utf8 -m experts.P4.cham_bo_moi --ban fcombo --bo $SETS --jobs 16 > $L/cham_fcombo_e4.log 2>&1 || st "E4 cham loi (xem $L/cham_fcombo_e4.log)"
OUT=experts/P4/dem/E4_THAT_NGOAI.md
{ echo "# E4 — vu oan verify_v1 / fuse1 trên tệp THẬT ngoài ($(date '+%d/%m/%Y %H:%M'))"; echo
  echo "Ngưỡng ngansach3 của natvi / naten, fold của người nói; giải mã chính thức (\`do_tep_dai.py\`). (a) = ngưỡng từ mọi tệp thật; (b) = ngưỡng từ tệp thật KHÔNG VSS. Không dùng để đặt ngưỡng."
  echo "Dự báo đăng ký trước (NGHIEN_CUU_0711 §E4): lời đọc ngoài ≤ 1 % (cận trên Wilson ≤ 2 %) → ủng hộ «vu oan vi do nguồn đã biên tập / đặc thù kênh»; nếu cao → mô hình có vu oan vi chung."; echo
  echo "Mốc so: dòng (b) natvi tệp thật không VSS: verify_v1 6/570 = 1,1 %; fuse1 8/570 = 1,4 %."; echo; } > $OUT
for b in $SETS; do
  for kv in "" "--khong-vss"; do
    $PY -X utf8 -m experts.P4.do_tep_dai --bo $b --arms fuse1 fcombo $kv > $L/td_e4_${b}${kv:+_kv}.log 2>&1 || st "E4 do_tep_dai loi $b $kv"
    echo "## $b ${kv:+(dòng b — ngưỡng không VSS)}${kv:-(dòng a)}" >> $OUT
    grep -E "^\| (arm|---|fuse1|fcombo)" experts/P4/dem/TEP_DAI_${b}${kv:+_khongvss}.md >> $OUT 2>/dev/null; echo >> $OUT
  done
done
st "E4 XONG -> $OUT"
# ---- E1 buoc 0 ----
st "E1 cong luoi AAC"
OMP_NUM_THREADS=1 $RS $PY -X utf8 -m experts.P4.e1_luoi_aac chay --jobs 8 > $L/e1_cong.log 2>&1 || st "E1 loi (xem $L/e1_cong.log)"
st "E1 XONG -> experts/P4/dem/E1_CONG.md"
# ---- ghi CONTEXT ----
$PY - <<'PY'
import re, time
p = "CONTEXT.md"; s = open(p, encoding="utf-8").read()
e4 = open("experts/P4/dem/E4_THAT_NGOAI.md", encoding="utf-8").read() if __import__("os").path.exists("experts/P4/dem/E4_THAT_NGOAI.md") else "(không có tệp)"
vu = [l for l in e4.splitlines() if l.startswith("## ") or "vu_oan" in l]
e1 = open("experts/P4/dem/E1_CONG.md", encoding="utf-8").read() if __import__("os").path.exists("experts/P4/dem/E1_CONG.md") else "(không có tệp)"
kl = e1.split("## 5. Kết luận cổng")[-1].strip() if "## 5." in e1 else e1[-600:]
s = s.replace("| 33 | 08/11 |", f"| 34 | {time.strftime('%d/%m %H:%M')} | §21.7 (mới, tự ghi bởi run_e1_e4.sh) | E1 bước 0 + E4 chạy ngầm xong |\n| 33 | 08/11 |", 1)
s = s.rstrip() + f"""

### 21.7 [#34 · {time.strftime('%d/%m %H:%M')}] E1 bước 0 + E4 — chạy ngầm (`experts/P4/dem/run_e1_e4.sh`, log `experts/P4/dem/log/run_e1_e4.log`) — mục này do script tự ghi, Claude chưa đọc lại
**E4** (`experts/P4/e4_that_ngoai.py`; bộ `p4_that_ngoai_{{cvvi,fosd,vlsp,cven}}`, 150 tệp / bộ; VIVOS không dùng vì NC; bảng đủ: `experts/P4/dem/E4_THAT_NGOAI.md`):
```
""" + "\n".join(vu) + f"""
```
**E1 bước 0** (`experts/P4/e1_luoi_aac.py`; bảng đủ `experts/P4/dem/E1_CONG.md`):
{kl}
"""
open(p, "w", encoding="utf-8").write(s + "\n")
PY
st "HET (CONTEXT §21.7 da ghi)"
