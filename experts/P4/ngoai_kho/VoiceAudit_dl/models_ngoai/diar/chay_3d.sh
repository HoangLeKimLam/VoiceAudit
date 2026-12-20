#!/usr/bin/env bash
# 3D-Speaker (Apache-2.0; CAM++ tu ModelScope). Ghi out/3d_<rid>.rttm
B=/data/work/longvnm/local/VoiceAudit_dl/models_ngoai/diar; cd $B/src_3d
export MODELSCOPE_CACHE=$B/.mscache PYTHONPATH=$B/src_3d
mkdir -p $B/out3d; $B/v3d/bin/python speakerlab/bin/infer_diarization.py --wav $B/clip.list --out_dir $B/out3d --diable_progress_bar --nprocs 1 || exit 1
for f in $B/out3d/*.rttm; do r=$(basename $f .rttm); cp $f $B/out/3d_$r.rttm; done; echo HET3D
