# NeMo Sortformer (streaming v2 / v1). Ghi out/<tag>_<rid>.rttm
import glob, os, sys, time, torch
from nemo.collections.asr.models import SortformerEncLabelModel
B = os.path.dirname(os.path.abspath(__file__)); mid = sys.argv[1]; tag = sys.argv[2]
m = SortformerEncLabelModel.from_pretrained(mid).eval().to("cuda"); t0 = time.time()
ws = sorted(glob.glob(f"{B}/clip/*.wav")); out = m.diarize(audio=ws, batch_size=1)
for w, segs in zip(ws, out):
    r = os.path.basename(w)[:-4]
    with open(f"{B}/out/{tag}_{r}.rttm", "w") as f:
        for s in segs:
            a, b, k = s.split() if isinstance(s, str) else s
            f.write(f"SPEAKER {r} 1 {float(a):.3f} {float(b) - float(a):.3f} <NA> <NA> {k} <NA> <NA>\n")
print("xong", f"{time.time() - t0:.0f}s", "VRAM", torch.cuda.max_memory_allocated() / 2**20)
