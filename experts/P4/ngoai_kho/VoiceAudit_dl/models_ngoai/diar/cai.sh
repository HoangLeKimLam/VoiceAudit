#!/usr/bin/env bash
# Cai 3 bo tach nguoi vao venv rieng (khong dung .venv cua kho). Log: cai_<ten>.log
B=/data/work/longvnm/local/VoiceAudit_dl/models_ngoai/diar; cd $B
export UV_CACHE_DIR=$B/.uvcache
( uv venv -q -p 3.10 v3d && git clone -q --depth 1 https://github.com/modelscope/3D-Speaker.git src_3d \
  && uv pip install -q -p v3d/bin/python torch==2.4.1 torchaudio==2.4.1 && uv pip install -q -p v3d/bin/python -r src_3d/requirements.txt \
  && uv pip install -q -p v3d/bin/python modelscope addict datasets==2.18.0 simplejson sortedcontainers && echo CAI_3D_XONG ) > cai_3d.log 2>&1 &
( uv venv -q -p 3.10 vdz && git clone -q --recurse-submodules --depth 1 https://github.com/BUTSpeechFIT/DiariZen.git src_dz \
  && uv pip install -q -p vdz/bin/python torch==2.1.1 torchaudio==2.1.1 torchvision==0.16.1 --index-url https://download.pytorch.org/whl/cu121 \
  && uv pip install -q -p vdz/bin/python -r src_dz/requirements.txt && uv pip install -q -p vdz/bin/python -e src_dz \
  && uv pip install -q -p vdz/bin/python -e src_dz/pyannote-audio && echo CAI_DZ_XONG ) > cai_dz.log 2>&1 &
( uv venv -q -p 3.11 vnemo && uv pip install -q -p vnemo/bin/python torch==2.5.1 torchaudio==2.5.1 && uv pip install -q -p vnemo/bin/python "nemo_toolkit[asr]" && echo CAI_NEMO_XONG ) > cai_nemo.log 2>&1 &
wait; echo HET
