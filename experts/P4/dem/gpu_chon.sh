# P4 08/11: chon GPU theo luat nguoi dung — LAP DAY GPU 1 truoc, het VRAM moi sang GPU 0. Dung: source; G=$(gpu_chon <MiB can>)
# In ra chi so GPU (1 hoac 0) khi du VRAM trong; doi toi da ${GPU_DOI_PHUT:-120} phut, het thi in rong (= chay CPU).
gpu_chon() {
  local need=$1 t=0 f1 f0
  while [ $t -lt $(( ${GPU_DOI_PHUT:-120} * 2 )) ]; do
    f1=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1 2>/dev/null | tr -d ' '); f0=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 2>/dev/null | tr -d ' ')
    if [ "${f1:-0}" -ge "$need" ]; then echo 1; return; fi
    if [ "${f0:-0}" -ge "$need" ]; then echo 0; return; fi
    sleep 30; t=$((t + 1))
  done
  echo ""
}
