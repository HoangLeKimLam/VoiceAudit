import glob, numpy as np, soundfile as sf
from scipy.signal import lfilter
from grid import *
B = "/data/work/longvnm/local/VoiceAudit_longvnm/data/natural_v6/hosts_en/ami/"
def hv(sig, fs, N, kind, lo, hi, pre=False):
    if pre: sig = lfilter([1, -0.85], [1], sig)
    m = len(sig) // 2 // N * N
    pa, za = peak(curve(sig[:m], fs, N, kind, lo, hi)); pb, zb = peak(curve(sig[m:], fs, N, kind, lo, hi))
    d = abs(pa - pb) % N; return f"z{za:.1f}/{zb:.1f} d{min(d, N - d)}"
for f in sorted(glob.glob(B + "*.wav"))[:3]:
    x = sf.read(f, dtype="float32")[0][:16000 * 4]
    a128 = resample_poly(codec(x, ["-c:a", "aac", "-b:a", "128k"], 44100, "m4a"), 441, 160)
    out = ["aac128 kbd " + hv(a128, 44100, 1024, "kbd", 200, 7000), "raw kbd44 " + hv(resample_poly(x, 441, 160), 44100, 1024, "kbd", 200, 7000)]
    for br, app in (("64k", "audio"), ("24k", "audio"), ("24k", "voip")):
        o = resample_poly(codec(x, ["-c:a", "libopus", "-b:a", br, "-application", app], 48000, "ogg"), 3, 1)
        out.append(f"opus{br}{app[0]} c " + hv(o, 48000, 960, "celt", 200, 7000) + " cpre " + hv(o, 48000, 960, "celt", 200, 7000, True) + " sin " + hv(o, 48000, 960, "sine", 200, 7000))
    out.append("raw celt48 " + hv(resample_poly(x, 3, 1), 48000, 960, "celt", 200, 7000, True))
    print(f.split("/")[-1][:20], " | ".join(out), flush=True)
