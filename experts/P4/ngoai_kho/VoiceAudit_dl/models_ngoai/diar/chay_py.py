# pyannote (gated; token o ~/.cache/huggingface/token). Ghi out/<tag>_<rid>.rttm
import glob, os, sys, time, torch
from pyannote.audio import Pipeline
B = os.path.dirname(os.path.abspath(__file__)); mid, tag = sys.argv[1], sys.argv[2]
tok = open(os.path.expanduser("~/.cache/huggingface/token")).read().strip()
try:
    p = Pipeline.from_pretrained(mid, token=tok)
except TypeError:
    p = Pipeline.from_pretrained(mid, use_auth_token=tok)
p.to(torch.device("cuda")); t0 = time.time()
for w in sorted(glob.glob(f"{B}/clip/*.wav")):
    r = os.path.basename(w)[:-4]
    import soundfile as sf; x, sr = sf.read(w, dtype='float32'); res = p({'waveform': torch.from_numpy(x)[None], 'sample_rate': sr})
    ann = getattr(res, "speaker_diarization", res)
    with open(f"{B}/out/{tag}_{r}.rttm", "w") as f:
        for turn, _, spk in ann.itertracks(yield_label=True):
            f.write(f"SPEAKER {r} 1 {turn.start:.3f} {turn.end - turn.start:.3f} <NA> <NA> {spk} <NA> <NA>\n")
    print(r, f"{time.time() - t0:.0f}s", flush=True)
print("VRAM", torch.cuda.max_memory_allocated() / 2**20)
