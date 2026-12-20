"""h09 tham do A: thoi gian CPU (2 luong) cho cac mo hinh tang hai, cua so ung vien vs ca tep."""
import os, time, copy, json
import numpy as np, torch
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
from transformers import AutoModelForAudioClassification, Wav2Vec2Model

def tm(f, x, rep=3):
    with torch.no_grad():
        f(x)
        ts = []
        for _ in range(rep):
            t = time.perf_counter(); f(x); ts.append(time.perf_counter() - t)
    return float(np.median(ts))

def trunc(m, L):
    m = copy.deepcopy(m); m.encoder.layers = m.encoder.layers[:L]; return m

def q8(m):
    return torch.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8)

R = {}
xl = AutoModelForAudioClassification.from_pretrained("Gustking/wav2vec2-large-xlsr-deepfake-audio-classification").wav2vec2.eval()
for L in (4, 8, 12):
    m = trunc(xl, L)
    for prec, mm in (("fp32", m), ("int8", q8(m))):
        for sec in (1.0, 2.0, 10.0):
            x = torch.randn(1, int(16000 * sec))
            dt = tm(lambda a: mm(a, output_hidden_states=True), x, rep=2 if sec > 5 else 3)
            R[f"xlsr_L{L}_{prec}_{sec:g}s"] = dt
            print(f"xlsr L{L} {prec} {sec:g}s: {dt:.3f}s  RTF={dt/sec:.3f}", flush=True)
# CNN feature encoder only (= cost floor of any wav2vec2-family stage on raw audio)
fe = xl.feature_extractor
for sec in (2.0, 10.0):
    x = torch.randn(1, int(16000 * sec))
    dt = tm(fe, x); R[f"xlsr_conv_{sec:g}s"] = dt; print(f"xlsr conv-only {sec:g}s: {dt:.3f}s RTF={dt/sec:.3f}", flush=True)
del xl
b = Wav2Vec2Model.from_pretrained("nguyenvulebinh/wav2vec2-base-vietnamese-250h").eval()
for L in (6, 12):
    m = q8(trunc(b, L))
    for sec in (2.0, 10.0):
        x = torch.randn(1, int(16000 * sec))
        dt = tm(lambda a: m(a), x); R[f"w2v2base_L{L}_int8_{sec:g}s"] = dt
        print(f"w2v2-base L{L} int8 {sec:g}s: {dt:.3f}s RTF={dt/sec:.3f}", flush=True)
# hoc sinh nho: CNN 1D tren log-mel 64 dai, ~0.4 M tham so (kich co cua mot dau chung cat)
import torchaudio
mel = torchaudio.transforms.MelSpectrogram(16000, n_fft=512, hop_length=160, n_mels=64)
cnn = torch.nn.Sequential(*[torch.nn.Sequential(torch.nn.Conv1d(64 if i == 0 else 128, 128, 5, padding=2), torch.nn.BatchNorm1d(128), torch.nn.ReLU()) for i in range(6)],
                          torch.nn.Conv1d(128, 2, 1)).eval()
print("cnn params", sum(p.numel() for p in cnn.parameters()))
for sec in (2.0, 10.0):
    x = torch.randn(1, int(16000 * sec))
    dt = tm(lambda a: cnn(torch.log(mel(a) + 1e-6)), x); R[f"cnn_mel_{sec:g}s"] = dt
    print(f"cnn-mel {sec:g}s: {dt:.4f}s RTF={dt/sec:.4f}", flush=True)
json.dump(R, open(os.path.join(os.path.dirname(__file__), "bench.json"), "w"), indent=1)
