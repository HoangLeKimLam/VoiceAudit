#!/usr/bin/env bash
# yt-dlp ban rieng cua agent (pydeps), gioi han CPU theo BRIEF_CAO §2
R=/data/work/longvnm/local/VoiceAudit_longvnm
PYTHONPATH=$R/experts/P4/cao_1113/cao_vi_hoithoai/pydeps OMP_NUM_THREADS=1 exec taskset -c 33-39 nice -n 10 $R/.venv/bin/python -m yt_dlp "$@"
