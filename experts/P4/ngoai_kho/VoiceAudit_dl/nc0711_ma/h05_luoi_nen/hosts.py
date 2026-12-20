import glob, numpy as np, soundfile as sf
from scipy.signal import lfilter
from grid import *
R = "/data/work/longvnm/local/VoiceAudit_longvnm/data/natural_v6/"
H = {"aac16": (1, 1, 1024, "kbd", False), "aac44": (441, 160, 1024, "kbd", False), "aac48": (3, 1, 1024, "kbd", False), "opus48": (3, 1, 960, "celt", True)}
def hv(x, u, d, N, kind, pre):
    s = resample_poly(x, u, d) if u != d else x
    if pre: s = lfilter([1, -0.85], [1], s)
    fs = 16000 * u // d; m = len(s) // 2 // N * N
    pa, za = peak(curve(s[:m], fs, N, kind, 200, 4000)); pb, zb = peak(curve(s[m:], fs, N, kind, 200, 4000))
    dd = abs(pa - pb) % N; return min(za, zb), min(dd, N - dd)
for src in ("hosts/celeb", "hosts/vox", "hosts/vss", "hosts_en/voxp", "hosts_en/edacc", "hosts_en/ami"):
    fs_ = sorted(glob.glob(R + src + "/*.wav"))[::150][:5]
    for f in fs_:
        x = sf.read(f, dtype="float32")[0]
        x = x[len(x) // 2 - 32000: len(x) // 2 + 32000] if len(x) > 64000 else x
        r = {h: hv(x, *v) for h, v in H.items()}
        print(src.split("/")[1], f.split("/")[-1][:28].ljust(28), " ".join(f"{h}:z{z:.1f} d{d}" for h, (z, d) in r.items()), flush=True)
