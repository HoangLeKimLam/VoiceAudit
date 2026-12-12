# 05/12 i8g (thu P0 05/12 muc 2: dau GHEP FT-4v chay INT8): nhu mt.sh nhung cay VA_i8g = ban sao chuoi i8du, nen boundary_oof_ft4v{,s1,s2}h_f* LIEN KET toi
#   ft4v*q (dau int8) cua VA_i8du -> cot ghep di qua dau int8; cot xoa lay h6w6b2m3 cua VA_i8du. Dung: . experts/P4/n1205/ft_i8/mt_i8g.sh <ten_job> || exit 1
# -> cd vao cay; PYTHONPATH = chot chan (.gac/sitecustomize.py: cam ghi ra ngoai cay); GAC_LOG = nhat ky tep KHO GOC bi doc; bien moi truong
#    nhu run_serial.sh (TMP / TORCH_HOME / XDG trong cay) nhung KHONG khoa (khoa run_serial chi tuan tu hoa job trong cay, khong doi ket qua).
M=/data/work/longvnm/local/VA_i8g
[ -f "$M/.gac/sitecustomize.py" ] || { echo "i8du: thieu cay $M"; return 1; }
cd "$M" || return 1
export PYTHONPATH="$M/.gac" GAC_LOG="$M/.gac/doc_${1:-tay}.log" HF_HOME=/data/work/longvnm/local/VoiceAudit_dl/.cache/hf HF_HUB_OFFLINE=1
export PYTHONIOENCODING=utf-8 TMP="$M/.tmp_v6/tmp" TEMP="$M/.tmp_v6/tmp" TORCH_HOME="$M/.cache/torch" XDG_CACHE_HOME="$M/.cache/xdg"
PY=".venv/bin/python -X utf8 -B -W ignore"; O=experts/P4/oof; C=experts/P4/cache; X=/data/work/longvnm/local/VoiceAudit_longvnm/experts/P4/dem/hang/xong
I8D=experts/P4/n1205/i8du
gt() { $PY -m v6.product.ghep_thu --name "$1" --col ghep="$2" --col xoa="$3" --f03 0.005 --freg 0.005 --fh 0.0025; }
