import glob, os, subprocess, tempfile, numpy as np, soundfile as sf
from grid import *
B = "/data/work/longvnm/local/VoiceAudit_longvnm/data/natural_v6/hosts_en/ami/"
def enc_keep(x, args, rate, ext):
    with tempfile.TemporaryDirectory(dir=SCR) as t:
        a, b, c = (os.path.join(t, f) for f in ("a.wav", "b." + ext, "c.wav"))
        sf.write(a, x, 16000, subtype="PCM_16")
        subprocess.run([FF, "-v", "error", "-y", "-i", a, "-ar", str(rate), *args, b], check=True)
        subprocess.run([FF, "-v", "error", "-y", "-i", b, "-ac", "1", c], check=True)
        return sf.read(c, dtype="float32")[0]
for f in sorted(glob.glob(B + "*.wav"))[:2]:
    x = sf.read(f, dtype="float32")[0][:16000 * 4]
    for br in ("64k", "32k"):
        y44 = enc_keep(x, ["-c:a", "aac", "-b:a", br], 44100, "m4a")      # giai ma o 44,1k, chua ha mau
        y16 = resample_poly(y44, 160, 441).astype(np.float32)
        u44 = resample_poly(y16, 441, 160)
        out = []
        for kind in ("sine", "kbd"):
            for lab, sig, lo, hi in (("44raw_full", y44, 200, 15000), ("44raw_lo", y44, 200, 7000), ("rt16_lo", u44, 200, 7000), ("rt16_hi", u44, 3000, 7000)):
                m = len(sig) // 2 // 1024 * 1024
                pa, za = peak(curve(sig[:m], 44100, 1024, kind, lo, hi)); pb, zb = peak(curve(sig[m:], 44100, 1024, kind, lo, hi))
                d = abs(pa - pb) % 1024; d = min(d, 1024 - d)
                out.append(f"{kind[:3]}/{lab}:z{za:.1f}/{zb:.1f} d{d}")
        print(f.split("/")[-1][:20], br, " | ".join(out), flush=True)
