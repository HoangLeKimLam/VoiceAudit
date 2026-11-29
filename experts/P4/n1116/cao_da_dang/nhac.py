# -*- coding: utf-8 -*-
"""cao_da_dang (chep tu cao_vi_dai, OUT theo CDD_LANG/CDD_OUT). Do nhac nen MANH HON bo loc P2 cho moi khuc nguon data/scrape/cao_vi_dai/wav/*.wav (GPU qua hang doi):
MIT/ast-finetuned-audioset-10-10-0.4593 (AudioSet, sigmoid) tren cua so 10 s buoc 5 s -> moi cua so p(Music), p(Singing),
p(Musical instrument), p(Speech). Ghi meta/nhac.jsonl (them; bo qua tep da do): trung binh, max, ty le cua so p(Music) >= 0,1 / 0,2 / 0,3 / 0,5.
Nguong gan co chon o tong_nhac.py (hieu chinh tren nguon Claude da nhin pho).
  python experts/P4/cao_1113/cao_vi_dai/nhac.py [--cpu]"""
import glob, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("HF_HOME", os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", "..", "VoiceAudit_dl", ".cache", "hf")))
os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, HERE)
from chung import OUT  # noqa: E402

M = "MIT/ast-finetuned-audioset-10-10-0.4593"
NHAN = ("Music", "Singing", "Musical instrument", "Speech")


def main():
    from transformers import ASTFeatureExtractor, ASTForAudioClassification
    dev = "cpu" if "--cpu" in sys.argv else "cuda:0"
    fe = ASTFeatureExtractor.from_pretrained(M)
    m = ASTForAudioClassification.from_pretrained(M).to(dev).eval()
    idx = {n: [i for i, l in m.config.id2label.items() if l == n][0] for n in NHAN}
    out = os.path.join(OUT, "meta", "nhac.jsonl")
    done = {json.loads(l)["file"] for l in open(out, encoding="utf-8")} if os.path.exists(out) else set()
    for p in sorted(glob.glob(os.path.join(OUT, "wav", "*.wav"))):
        f = os.path.basename(p)[:-4]
        if f in done:
            continue
        x, sr = sf.read(p, dtype="float32")
        wins = [x[i:i + 10 * sr] for i in range(0, max(1, len(x) - 10 * sr + 1), 5 * sr)]
        P = []
        for k in range(0, len(wins), 16):
            feat = fe(wins[k:k + 16], sampling_rate=sr, return_tensors="pt").input_values.to(dev)
            with torch.no_grad():
                P.append(torch.sigmoid(m(feat).logits).cpu().numpy())
        P = np.concatenate(P)
        mu = P[:, idx["Music"]]
        row = {"file": f, "n_cua_so": len(wins), "model": M,
               **{f"p_{n.split()[0].lower()}_tb": round(float(P[:, i].mean()), 4) for n, i in idx.items()},
               "p_music_max": round(float(mu.max()), 4), "p_singing_max": round(float(P[:, idx["Singing"]].max()), 4),
               **{f"ty_le_music_ge{t}": round(float((mu >= t).mean()), 4) for t in (0.1, 0.2, 0.3, 0.5)},
               "p_music_cua_so": [round(float(v), 3) for v in mu]}
        with open(out, "a", encoding="utf-8") as fo:
            fo.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f, row["p_music_tb"], row["p_music_max"], row["ty_le_music_ge0.3"], flush=True)
    if dev != "cpu":
        print("VRAM_DINH_MiB", round(torch.cuda.max_memory_reserved() / 2 ** 20), flush=True)


if __name__ == "__main__":
    main()
