# DiariZen (code MIT, trong so BUT-FIT CC BY-NC 4.0 -> chi cong cu gan nhan noi bo). Ghi out/dz_<rid>.rttm
import glob, os, sys, time, torch
from diarizen.pipelines.inference import DiariZenPipeline
B = os.path.dirname(os.path.abspath(__file__)); mid = sys.argv[1] if len(sys.argv) > 1 else "BUT-FIT/diarizen-wavlm-large-s80-md"; tag = sys.argv[2] if len(sys.argv) > 2 else "dz"
p = DiariZenPipeline.from_pretrained(mid)
for a in ('segmentation_batch_size', 'embedding_batch_size'):
    if hasattr(p, a): setattr(p, a, 4)
if hasattr(p, '_segmentation'): p._segmentation.batch_size = 4
t0 = time.time()
for w in sorted(glob.glob(f"{B}/clip/*.wav")):
    r = os.path.basename(w)[:-4]; res = p(w, sess_name=r)
    with open(f"{B}/out/{tag}_{r}.rttm", "w") as f:
        for turn, _, spk in res.itertracks(yield_label=True):
            f.write(f"SPEAKER {r} 1 {turn.start:.3f} {turn.end - turn.start:.3f} <NA> <NA> {spk} <NA> <NA>\n")
    print(r, f"{time.time() - t0:.0f}s", flush=True)
print("VRAM", torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0)
