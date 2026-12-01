# -*- coding: utf-8 -*-
"""P5 · chay cac may Zipformer (sherpa-onnx, CPU) tren CUNG bo cau voi kernel Kaggle va-p5-k-asr
(vox 900 + vivos 200 tu kaggle/va-p5-asr/meta.jsonl, gs2 = 300 cau dau sau xao Random(0) cua test-00000).
  nice -n 15 <envs/asr>/bin/python experts/P5/phan_tich/asr_sherpa.py --out <thu_muc> [--models a,b] [--threads 4]
Ra: <out>/pred_<may>.jsonl {set,id,hyp} (cham bang so_asr.py cung voi gold.jsonl cua kernel)."""
import argparse, io, json, os, random, time

import numpy as np
import soundfile as sf
import soxr

L = os.environ.get("P5_LOCAL", os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))
M = f"{L}/va_gen/models/asr"
GS2 = (f"{L}/va_cache/hub/datasets--doof-ferb--gigaspeech2_vie/snapshots/93424a9a23b720bfc4ebb88c2d90fa91e10c6bfa/"
       "data/test-00000-of-00005.parquet")
SR = 16000
MODELS = {  # ten: (thu_muc, encoder, decoder, joiner, tokens)
    "zf_vietasr70k": ("sherpa-onnx-zipformer-vi-2025-04-20", "encoder-epoch-12-avg-8.onnx",
                      "decoder-epoch-12-avg-8.onnx", "joiner-epoch-12-avg-8.onnx", "tokens.txt"),
    "zf_hynt30m": ("Zipformer-30M-RNNT-6000h", "encoder-epoch-20-avg-10.onnx", "decoder-epoch-20-avg-10.onnx",
                   "joiner-epoch-20-avg-10.onnx", "tokens.txt"),
    "gipformer68m": ("gipformer-68M-rnnt", "encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt"),
    "gipformer15_68m": ("gipformer1.5-68M-rnnt", "encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt"),
    "zf_gs2": ("icefall-asr-gigaspeech2-vi-zipformer", "exp/encoder-epoch-32-avg-10.onnx",
               "exp/decoder-epoch-32-avg-10.onnx", "exp/joiner-epoch-32-avg-10.onnx",
               "data/Vietnam_bpe_2000/tokens.txt"),
}


def mono16(y, sr):
    y = np.asarray(y, np.float32)
    y = y.mean(1) if y.ndim == 2 else y
    return (soxr.resample(y, sr, SR) if sr != SR else y).astype(np.float32)


def load_items():
    items = []
    root = f"{L}/kaggle/va-p5-asr"
    for m in map(json.loads, open(f"{root}/meta.jsonl", encoding="utf-8")):
        y, sr = sf.read(f"{root}/{m['path']}", dtype="float32")
        items.append((m["set"], m["id"], mono16(y, sr)))
    import pyarrow.parquet as pq
    tb = pq.read_table(GS2).to_pylist()
    random.Random(0).shuffle(tb)
    for i, r in enumerate(tb[:300]):
        y, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
        items.append(("gs2", f"gs2_{i:04d}", mono16(y, sr), r["transcription"]))
    return items


def ensure_tokens(d):
    """hynt chi co bpe.model -> sinh tokens.txt (piece id) nhu icefall."""
    p = f"{d}/tokens.txt"
    if not os.path.exists(p) and os.path.exists(f"{d}/bpe.model"):
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor(model_file=f"{d}/bpe.model")
        with open(p, "w", encoding="utf-8") as fh:
            for i in range(sp.get_piece_size()):
                fh.write(f"{sp.id_to_piece(i)} {i}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    import sherpa_onnx
    os.makedirs(a.out, exist_ok=True)
    items = load_items()
    # kiem cung bo cau voi kernel (gold gs2 phai trung)
    gk = f"{L}/kaggle/out_asr/k-asr/gold.jsonl"
    if os.path.exists(gk):
        G = {(g["set"], g["id"]): g["gold"] for g in map(json.loads, open(gk, encoding="utf-8"))}
        bad = sum(1 for it in items if it[0] == "gs2" and G.get((it[0], it[1])) != it[3])
        print("gs2 lech voi kernel:", bad, flush=True)
        assert bad == 0
    print("items", len(items), f"{sum(len(it[2]) for it in items) / SR / 3600:.2f} h", flush=True)
    for name in a.models.split(","):
        d, enc, dec, joi, tok = MODELS[name]
        d = f"{M}/{d}"
        ensure_tokens(d)
        rec = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=f"{d}/{enc}", decoder=f"{d}/{dec}", joiner=f"{d}/{joi}", tokens=f"{d}/{tok}",
            num_threads=a.threads, sample_rate=SR, feature_dim=80, decoding_method="greedy_search")
        t0 = time.time()
        hyps = []
        B = 16
        for i in range(0, len(items), B):
            ss = []
            for it in items[i:i + B]:
                s = rec.create_stream()
                s.accept_waveform(SR, it[2])
                ss.append(s)
            rec.decode_streams(ss)
            hyps += [s.result.text for s in ss]
        with open(f"{a.out}/pred_{name}.jsonl", "w", encoding="utf-8") as fh:
            for it, h in zip(items, hyps):
                fh.write(json.dumps({"set": it[0], "id": it[1], "hyp": h}, ensure_ascii=False) + "\n")
        print(f"== {name} {time.time() - t0:.0f}s · vd: {hyps[-1][:100]}", flush=True)


if __name__ == "__main__":
    main()
