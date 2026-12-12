# -*- coding: utf-8 -*-
"""09/12 LEN7V (CONTEXT #557): LEN5V + gia thuyet MP3 44100/576/sin (bo 3: 48k/576, 44,1k/576, 44,1k/1024 sk; tep lay zg lon nhat). Cache rieng n1209_len7.
  trich --dev cuda ; cham --ten len7v ; tt --ten len7v --dev cuda"""
import os, sys
sys.argv, ARGV = sys.argv[:1], sys.argv
sys.path.insert(0, "/data/work/longvnm/local/VoiceAudit_longvnm/experts/P4/n1209/len5")
import len5 as L5  # noqa: E402
L = L5.L; L.HS["vi"] = ("48000/576/sin", "44100/576/sin", "44100/1024/sk"); L.CD = os.path.join(L.KHO, "experts/P4/cache/n1209_len7")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["trich", "cham", "tt"]); ap.add_argument("--dev", default="cuda"); ap.add_argument("--ten", default="len7v")
    a = ap.parse_args(ARGV[1:]); a.kappa = None; L.LG = "vi"; L5.L4.D = 12; L.QTH = 1.0; L.LOAI = L5.loai
    {"trich": L.trich, "cham": L.cham, "tt": L.tt_}[a.cmd](a)
