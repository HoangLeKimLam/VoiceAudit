# h14 tham do buoc 1: chon tep that nguyen_ban natvi (goc, vi), loai moi tep cua goi_sua_tay (goc + nguon), loai lockbox; ASR Zipformer -> am tiet + moc
import json, os, random, sys, time
from collections import defaultdict
BASE = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, BASE)
import soundfile as sf
from experts.P4 import common as C
from experts.P4.claude_sua_tay import ZIP, tu_tu_token, GOI
from v6.data.lockbox import Guard

OUT = os.path.dirname(os.path.abspath(__file__))
N = int(sys.argv[1]) if len(sys.argv) > 1 else 80
bo = set()
for d in os.listdir(GOI):
    for s in ("goc", "nguon"):
        p = os.path.join(GOI, d, s)
        if os.path.isdir(p):
            bo |= {f[:-4] for f in os.listdir(p) if f.endswith(".wav")}
g = Guard(set_name="p4_suatay", allow_unknown_ids=True)
items = C.items_nat(keep=("lang", "source", "person", "speaker", "lockbox"))
by = defaultdict(list)
for i, v in items.items():
    m = v["meta"]
    if v["kind"] != "nguyen_ban" or v.get("cfg") != "goc" or not v.get("wav") or m.get("lang") != "vi" or i in bo or m.get("lockbox") or g.why({"id": i, "meta": m}) is not None:
        continue
    d = sf.info(v["wav"]).duration
    if 6.0 <= d <= 20.0:
        by[m.get("person")].append((i, v["wav"], m.get("source"), m.get("person"), v.get("fold")))
rng = random.Random(14)
ps = sorted(by); rng.shuffle(ps)
chon = []
for p in ps:                                   # toi da 2 tep / nguoi
    chon += sorted(by[p])[:2]
chon = chon[:N]
print(len(by), "nguoi;", len(chon), "tep; bo", len(bo), "tep goi_sua_tay", flush=True)
import sherpa_onnx
r = sherpa_onnx.OfflineRecognizer.from_transducer(encoder=f"{ZIP}/encoder-epoch-12-avg-8.onnx", decoder=f"{ZIP}/decoder-epoch-12-avg-8.onnx",
                                                  joiner=f"{ZIP}/joiner-epoch-12-avg-8.onnx", tokens=f"{ZIP}/tokens.txt", num_threads=2,
                                                  decoding_method="greedy_search")
out = {}
t0 = time.time(); tong = 0.0
for i, w, src, p, fo in chon:
    x, sr = sf.read(w, dtype="float32")
    st = r.create_stream(); st.accept_waveform(sr, x); r.decode_stream(st)
    out[i] = {"wav": w, "source": src, "person": p, "fold": fo, "dur": len(x) / sr, "tu": tu_tu_token(list(st.result.tokens), list(st.result.timestamps), len(x) / sr)}
    tong += len(x) / sr
print(f"ASR {len(out)} tep {tong:.0f} s am thanh trong {time.time()-t0:.0f} s", flush=True)
json.dump(out, open(os.path.join(OUT, "asr.json"), "w", encoding="utf-8"), ensure_ascii=False)
