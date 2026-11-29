# -*- coding: utf-8 -*-
"""Thu MOSS-Transcribe-Diarize-Vietnamese-6000h (hynt, CC BY-NC-SA 4.0; CHI la cong cu gan nhan ngoai goi nop) cho tach nguoi noi hoi thoai vi
(CONTEXT #275). Do tren DataHive (luot THAT tu 2 kenh stereo, data/scrape/cao_vi_hoithoai/xu_ly/dh_*.that.json), BO 000002 / 000006 (tap khoa).
So voi cach dang dung (ECAPA gom cum, xu_ly/dh_*.json["turns"]) tren CUNG cua so, cung cach anh xa nhan -> kenh theo trung lap lon nhat TRONG cua so.
  python experts/P4/n1115/moss_thu/thu.py --win 25 --max-s 600 [--smoke]"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

import numpy as np

MD = "/data/work/longvnm/local/VoiceAudit_dl/models_ngoai/moss_vi"
sys.path.insert(0, os.path.join(MD, "pylib"))
S = "/data/work/longvnm/local/VoiceAudit_longvnm/data/scrape/cao_vi_hoithoai"
OUT = "/data/work/longvnm/local/VoiceAudit_longvnm/experts/P4/n1115/moss_thu"
IDS = ("dh_vi_000001", "dh_vi_000003", "dh_vi_000004", "dh_vi_000005", "dh_vi_000007", "dh_vi_000008")   # bo 000002 / 000006 (tap khoa)
PROMPT = ("Transcribe the audio. For each segment, start with the timestamp and speaker ID ([S01], [S02], [S03], ...), "
          "then the spoken text, and end with the segment timestamp.")
ST = 0.02
RX = re.compile(r"\[(\d+(?:\.\d+)?)\]\[(S\d+)\](.*?)\[(\d+(?:\.\d+)?)\]", re.S)


def mat(turns, a, b):
    n = int(round((b - a) / ST)); out = {}
    for k, s, e in turns:
        s, e = max(s, a), min(e, b)
        if e > s:
            out.setdefault(k, np.zeros(n, bool))[int((s - a) / ST):int((e - a) / ST)] = True
    return out, n


def cham(T, U, a, b):
    A, n = mat(T, a, b); P, _ = mat(U, a, b)
    if len(A) == 0:
        return None
    one = np.zeros(n, bool)
    for v in A.values():
        one ^= v
    one &= sum(v.astype(int) for v in A.values()) == 1
    mp = {k: max(A, key=lambda c: (u & A[c]).sum()) for k, u in P.items()}
    ok = sum(((P[k] & A[mp[k]]) & one).sum() for k in P)
    phu = np.zeros(n, bool)
    for v in P.values():
        phu |= v
    chong_t = (sum(v.astype(int) for v in A.values()) >= 2).sum() / max(1, (sum(v.astype(int) for v in A.values()) >= 1).sum())
    chong_u = (sum(v.astype(int) for v in P.values()) >= 2).sum() / max(1, phu.sum()) if P else 0.0
    return dict(one=int(one.sum()), dung=int(ok), phu1=int((phu & one).sum()), nguoi_that=len(A), nguoi_uoc=len(P), chong_t=float(chong_t), chong_u=float(chong_u))


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--win", type=float, default=25.0); ap.add_argument("--max-s", type=float, default=600.0)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    import soundfile as sf
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoProcessor.from_pretrained(os.path.join(MD, "repo"), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(os.path.join(MD, "repo"), trust_remote_code=True, dtype=torch.bfloat16).to(dev).eval()
    msgs = [{"role": "user", "content": PROMPT}, {"role": "user", "content": [{"type": "audio"}]}]   # dinh dang 2 tin nhu test_manifest (moc sat hon)
    text = proc.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    rows, raw = [], {}; t0 = time.time(); tong_am = 0.0
    for rid in IDS[:1] if a.smoke else IDS:
        x, sr = sf.read(os.path.join(S, "wav", f"{rid}.wav"), dtype="float32"); assert sr == 16000
        x = x if x.ndim == 1 else x.mean(1)
        T = json.load(open(os.path.join(S, "xu_ly", f"{rid}.that.json")))["turns"]; U0 = json.load(open(os.path.join(S, "xu_ly", f"{rid}.json")))["turns"]
        dur = min(len(x) / sr, a.max_s); w0 = 0.0
        while w0 + 5 < dur and (not a.smoke or w0 < a.win * 2):
            w1 = min(w0 + a.win, dur); seg = x[int(w0 * sr):int(w1 * sr)]
            inp = proc(text=text, audio=seg, return_tensors="pt").to(dev)
            with torch.no_grad():
                g = model.generate(**inp, max_new_tokens=int(40 * a.win), do_sample=False)
            out = proc.tokenizer.decode(g[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
            U = [(f"m{k}", w0 + float(s), w0 + float(e)) for s, k, _, e in RX.findall(out)]
            raw[f"{rid}@{w0:.0f}"] = out
            r1, r2 = cham(T, U, w0, w1), cham(T, U0, w0, w1)
            if r1 and r2:
                rows.append({"id": rid, "w0": w0, "moss": r1, "ecapa": r2})
            tong_am += w1 - w0; w0 = w1
            if a.smoke:
                print(out[:600], "\n", r1, r2, flush=True)
        print(f"{rid}: xong, {time.time() - t0:.0f}s, am {tong_am:.0f}s", flush=True)
    vram = torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else 0
    L = [f"# Thử MOSS-Transcribe-Diarize-Vi (hynt) trên DataHive — cửa sổ {a.win:.0f} s, ≤ {a.max_s:.0f} s đầu mỗi cuộc gọi, {len(IDS) if not a.smoke else 1} cuộc (bỏ 000002 / 000006 tập khoá)", "",
         f"RTF ≈ {(time.time() - t0) / max(tong_am, 1):.3f}, VRAM đỉnh {vram:.0f} MiB. Ánh xạ nhãn → kênh thật theo trùng lặp lớn nhất **trong từng cửa sổ** (cho cả hai cách).", "",
         "| cuộc | khung 1 người thật | MOSS: đúng người | MOSS: phủ | ECAPA: đúng người | ECAPA: phủ | nói chồng thật | MOSS ước | ECAPA ước |", "|---|---|---|---|---|---|---|---|---|"]
    for rid in dict.fromkeys(r["id"] for r in rows):
        R = [r for r in rows if r["id"] == rid]; one = sum(r["moss"]["one"] for r in R)
        f = lambda k, q: sum(r[k][q] for r in R) / max(one, 1)  # noqa: E731
        ch = lambda k, q: np.mean([r[k][q] for r in R])  # noqa: E731
        L.append(f"| {rid} | {one} | {f('moss', 'dung'):.3f} | {f('moss', 'phu1'):.3f} | {f('ecapa', 'dung'):.3f} | {f('ecapa', 'phu1'):.3f} | {ch('moss', 'chong_t'):.3f} | {ch('moss', 'chong_u'):.3f} | {ch('ecapa', 'chong_u'):.3f} |")
    one = sum(r["moss"]["one"] for r in rows)
    L.append(f"| **tổng** | {one} | **{sum(r['moss']['dung'] for r in rows) / max(one, 1):.3f}** | {sum(r['moss']['phu1'] for r in rows) / max(one, 1):.3f} | "
             f"**{sum(r['ecapa']['dung'] for r in rows) / max(one, 1):.3f}** | {sum(r['ecapa']['phu1'] for r in rows) / max(one, 1):.3f} | | | |")
    s = "\n".join(L); print(s)
    tag = f"w{a.win:.0f}" + ("_smoke" if a.smoke else "")
    open(os.path.join(OUT, f"KQ_{tag}.md"), "w", encoding="utf-8").write(s + "\n")
    json.dump({"rows": rows, "raw": raw}, open(os.path.join(OUT, f"kq_{tag}.json"), "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
