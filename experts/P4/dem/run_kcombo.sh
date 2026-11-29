#!/usr/bin/env bash
# P4 vong (a) 24/10: p4_hoc_kenh (1200 nguon x 5 kenh) -> trich khung GPU -> kcombo (H1 + hoc them) -> 3 dong + T4.5 kenh / dieu kien.
# Theo khuyen nghi nhom soi: PATH ffmpeg tinh + kiem encoder; kiem so cfg sau sinh; CUDA_VISIBLE_DEVICES tuong minh; --cham-nat bat buoc,
# p4_dieukien dat TRUOC trong --bo; do_dieu_kien chi tron pkl cua CHINH kcombo.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; L=experts/P4/dem/log; GPU=${GPU:-6}
export PATH=/GuestShare_NAS/WorkingSpace/Personal/longvnm/VoiceAudit_dl/ffmpeg_static/ffmpeg-7.0.2-amd64-static:$PATH OMP_NUM_THREADS=1
st() { echo "[$(date '+%d/%m %H:%M:%S')] $*" | tee -a $L/run_kcombo.log; }
test "$(ffmpeg -hide_banner -encoders 2>/dev/null | grep -c libvo_amrwbenc)" = 1 || { st "ffmpeg thieu libvo_amrwbenc -> DUNG"; exit 1; }
if [ -f data_labels/v6/p4_hoc_kenh/manifest.json ]; then st "p4_hoc_kenh da co -> bo qua sinh"; else
st "sinh p4_hoc_kenh"
$PY -m experts.P4.sinh_dieu_kien_kenh --nguon hoc --n 1200 --seed 0 --ten p4_hoc_kenh --tien-to p4hk --jobs 24 > $L/sinh_hoc_kenh.log 2>&1 || { st "sinh loi"; exit 1; }
tail -1 $L/sinh_hoc_kenh.log | tee -a $L/run_kcombo.log
grep -q "loi bo qua: 0" data_labels/v6/p4_hoc_kenh/README.md || { st "co loi kenh bi bo qua -> DUNG"; exit 1; }
fi
$PY - <<'EOF' || exit 1
import json,collections
M=json.load(open("data_labels/v6/p4_hoc_kenh/manifest.json"))
c=collections.Counter(r["id"][:-len(r["src"])-1].split("_",1)[1] for r in M)
print("cfg:",dict(c)); assert len(c)==5 and len(set(c.values()))==1, c
EOF
$PY -m v6.data.kiem_bo data_labels/v6/p4_hoc_kenh/manifest.json --moi 2>&1 | tail -1 | tee -a $L/run_kcombo.log
$PY -m v6.data.lockbox check data_labels/v6/p4_hoc_kenh/manifest.json 2>&1 | grep -q '"ok": true' || { st "lockbox check KHONG ok -> DUNG"; exit 1; }
st "trich khung GPU $GPU"
CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=8 $PY experts/P4/trich_khung.py chay --bo p4_hoc_kenh --shard 0 --nshard 1 --threads 8 --gpu > $L/trich_p4_hoc_kenh_s0.log 2>&1 || { st "trich loi"; exit 1; }
$PY experts/P4/trich_khung.py gop --bo p4_hoc_kenh 2>&1 | tail -1 | tee -a $L/run_kcombo.log
N=$($PY -c "import json;print(len(json.load(open('data_labels/v6/p4_hoc_kenh/manifest.json'))))")
grep -q "^$N/$N" $L/run_kcombo.log || { st "gop thieu tep -> DUNG"; exit 1; }
st "cham_bo_moi kcombo"
export OMP_NUM_THREADS=8
bash .tmp_v6/wf/run_serial.sh $PY -X utf8 -m experts.P4.cham_bo_moi --ban kcombo --them-hoc p4_hoc_kenh --cham-nat --bo p4_dieukien p4_dieukien_kenh --jobs 32 > $L/cham_kcombo.log 2>&1 || { st "cham loi"; exit 1; }
tail -3 $L/cham_kcombo.log | tee -a $L/run_kcombo.log
st "ghep_thu + 3 dong"
bash .tmp_v6/wf/run_serial.sh $PY -m v6.product.ghep_thu --name p4_kcombo --col ghep=experts/P4/oof/kcombo.pkl:0 --col xoa=experts/P4/oof/kcombo.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025 > $L/ghepthu_kcombo.log 2>&1
bash .tmp_v6/wf/run_serial.sh $PY -X utf8 -B experts/P4/bao_3_dong.py --bound gt_p4_kcombo --out experts/P4/dem/bao_3_dong_p4_kcombo_ns3.md > $L/b3_kcombo.log 2>&1
st "T4.5"
$PY -X utf8 -m experts.P4.do_dieu_kien --tag kcombo_kenh --bo p4_dieukien_kenh --oof experts/P4/oof/kcombo.pkl experts/P4/oof/kcombo_p4_dieukien_kenh.pkl --rescore none > $L/dk_kcombo_kenh.log 2>&1
$PY -X utf8 -m experts.P4.do_dieu_kien --tag kcombo --bo p4_dieukien --oof experts/P4/oof/kcombo.pkl experts/P4/oof/kcombo_p4_dieukien.pkl --rescore none > $L/dk_kcombo.log 2>&1
grep "^| (" experts/P4/dem/bao_3_dong_p4_kcombo_ns3.md | tee -a $L/run_kcombo.log
grep "^|" experts/P4/dem/DIEU_KIEN_kcombo_kenh.md | tee -a $L/run_kcombo.log
grep "Nguong" experts/P4/dem/DIEU_KIEN_kcombo_kenh.md experts/P4/dem/DIEU_KIEN_kcombo.md | cut -c1-200 | tee -a $L/run_kcombo.log
st "HET"
