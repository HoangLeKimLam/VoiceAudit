import glob, time, numpy as np, soundfile as sf
from grid import *
B = "/data/work/longvnm/local/VoiceAudit_longvnm/data/natural_v6/hosts_en/ami/"
fs_ = sorted(glob.glob(B + "*.wav"))[:4]
C = {"raw": None,
     "aac16k_32": (["-c:a", "aac", "-b:a", "32k"], 16000, "m4a"),
     "aac44k_128": (["-c:a", "aac", "-b:a", "128k"], 44100, "m4a"),
     "opus48k_96": (["-c:a", "libopus", "-b:a", "96k", "-application", "audio"], 48000, "ogg"),
     "opus48k_32voip": (["-c:a", "libopus", "-b:a", "32k", "-application", "voip"], 48000, "ogg")}
t0 = time.time()
for f in fs_:
    x = sf.read(f, dtype="float32")[0][:16000 * 4]
    for c, a in C.items():
        y = x if a is None else codec(x, *a)
        r = {h: halves(y, h) for h in HYP}
        print(f.split("/")[-1][:22], c.ljust(15), " ".join(f"{h}:z{v[1]:.1f}/{v[3]:.1f} d{v[4]}" for h, v in r.items()), flush=True)
print("t", time.time() - t0)
