# -*- coding: utf-8 -*-
"""Hàng 15: đo độc lập lượng lời trên tệp thật dev (luật chốt trước: NHAT_KY_P1 2.99 A).

Tập: mọi tệp accept của p1_tunhien_v1 fold 0–2 mà k1moi / SILa_0.5 / SILa_0.3 chặn «quá ít tiếng nói» + 20 đối chứng cả ba cùng nhận (seed 112).
  M1 = Brouhaha VAD (khung > 0,5), M2 = whisper-small mốc theo từ; cả hai nối khoảng nghỉ ≤ 0,5 s.
  «Ít lời đã xác nhận» khi CẢ M1 lẫn M2 < 2 s hoặc < 30 %.

  D:/venv_gpu/Scripts/python.exe -I experts/P1/coverage/do15_doclap_0112.py m1       → .tmp_v6/results/do15_m1_0112.jsonl
  D:/venv_gpu/Scripts/python.exe -I experts/P1/coverage/do15_doclap_0112.py m2       → .tmp_v6/results/do15_m2_0112.jsonl
  .venv/Scripts/python.exe experts/P1/coverage/do15_doclap_0112.py bang                → .tmp_v6/results/DO15_DOCLAP_0112.md
  .venv/Scripts/python.exe experts/P1/coverage/do15_doclap_0112.py selftest
"""
from __future__ import annotations

import json
import math
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
R = os.path.join(ROOT, ".tmp_v6", "results")
SRC = os.path.join(ROOT, "data_labels", "v6", "p1_tunhien_v1")
CAU_HINH = ("k1moi", "SILa_0.5", "SILa_0.3")
SR, NOI, MIN_S, MIN_PCT = 16000, 0.5, 2.0, 30.0
OUT = {k: os.path.join(R, f"do15_{k}_0112.jsonl") for k in ("m1", "m2")}


def doc(ch: str) -> dict:
    return {r["file"]: r for r in map(json.loads, open(os.path.join(R, f"q3011_that_{ch}.jsonl"), encoding="utf-8"))}


def quait(r: dict) -> bool:
    return r["mong_doi"] == "accept" and r["decision"] == "04" and any("quá ít tiếng nói" in x for x in r["reasons"])


def ds() -> list:
    """[(file, nhom)]; nhom = 'doi' (có cấu hình chặn quá ít) | 'dc' (đối chứng cả ba nhận)."""
    K = {c: doc(c) for c in CAU_HINH}
    files = sorted(K["k1moi"])
    assert all(sorted(K[c]) == files for c in CAU_HINH), "ba cấu hình khác tập tệp"
    doi = [f for f in files if any(quait(K[c][f]) for c in CAU_HINH)]
    nhan = [f for f in files if all(K[c][f]["mong_doi"] == "accept" and K[c][f]["decision"] != "04" for c in CAU_HINH)]
    dc = random.Random(112).sample(nhan, 20)
    return [(f, "doi") for f in doi] + [(f, "dc") for f in dc]


def noi(iv: list, gap: float = NOI) -> list:
    """Hợp các khoảng [a, b], nối khoảng nghỉ ≤ gap."""
    out = []
    for a, b in sorted(iv):
        if out and a - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def tong(iv: list, dur: float) -> dict:
    s = round(sum(b - a for a, b in iv), 2)
    return {"dur_s": round(dur, 2), "loi_s": s, "loi_pct": round(100 * s / max(dur, 1e-9), 1)}


def it_loi(d: dict) -> bool:
    return d["loi_s"] < MIN_S or d["loi_pct"] < MIN_PCT


def doc_wav(f: str, src: str = SRC):
    import numpy as np
    import soundfile as sf
    y, sr = sf.read(os.path.join(src, f), dtype="float32", always_2d=True)
    if sr != SR:
        raise SystemExit(f"{f}: sr={sr}, cần 16 kHz")
    return y.mean(1).astype(np.float32)


def m1(items: list | None = None, out: str = OUT["m1"], src: str = SRC) -> None:
    """items: [(file, nhom)], mặc định ds(); src: thư mục chứa tệp."""
    sys.stdout.reconfigure(encoding="utf-8")
    if os.path.exists(out):
        raise SystemExit(f"Đã có {out}")
    import numpy as np
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("không thấy cuda")
    torch.backends.cuda.matmul.allow_tf32 = False             # P1_QUY_TRINH §6
    torch.backends.cudnn.allow_tf32 = False
    from pyannote.audio import Inference, Model
    from pyannote.audio.core.model import Introspection
    from pyannote.audio.core.task import Problem, Resolution, Specifications
    from torch.torch_version import TorchVersion
    torch.serialization.add_safe_globals([TorchVersion, Specifications, Problem, Resolution, Introspection])
    bh = Inference(Model.from_pretrained("pyannote/brouhaha"), device=torch.device("cuda"))
    rows = []
    for f, nhom in (ds() if items is None else items):
        y = doc_wav(f, src)
        o = bh({"waveform": torch.from_numpy(y[None]), "sample_rate": SR})
        st, du = o.sliding_window.step, o.sliding_window.duration
        sp = np.asarray(o.data)[:, 0] > 0.5
        iv = noi([[i * st, i * st + du] for i in np.where(sp)[0]], 0.0)       # khung chồng nhau → hợp
        rows.append({"file": f, "nhom": nhom, **tong(noi(iv), len(y) / SR)})
        print(rows[-1], flush=True)
    open(out, "w", encoding="utf-8").writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def m2(items: list | None = None, out: str = OUT["m2"], src: str = SRC) -> None:
    if os.path.exists(out):
        raise SystemExit(f"Đã có {out}")
    import torch
    from transformers import pipeline
    dev = "cuda" if torch.cuda.is_available() else "cpu"          # 01/12: lượt CPU quá chậm (10/48 tệp / 11 phút) → chạy lại cả 48 tệp trên GPU
    torch.backends.cuda.matmul.allow_tf32 = False             # P1_QUY_TRINH §6
    torch.backends.cudnn.allow_tf32 = False
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-small", device=dev, chunk_length_s=30)
    rows = []
    for f, nhom in (ds() if items is None else items):
        y = doc_wav(f, src)
        o = asr({"raw": y, "sampling_rate": SR}, return_timestamps="word", generate_kwargs={"task": "transcribe"})
        dur = len(y) / SR
        iv = [[c["timestamp"][0], c["timestamp"][1] if c["timestamp"][1] is not None else dur] for c in o["chunks"]
              if c["timestamp"][0] is not None]
        rows.append({"file": f, "nhom": nhom, "thiet_bi": dev, "so_tu": len(iv), "chu": o["text"][:120], **tong(noi(iv), dur)})
        print(rows[-1], flush=True)
    open(out, "w", encoding="utf-8").writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def wilson(k: int, n: int) -> str:
    if n == 0:
        return f"{k}/0"
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f"{k}/{n} = {100 * p:.1f} % ({100 * max(0, c - h):.1f}–{100 * min(1, c + h):.1f})"


def gemini() -> dict:
    """file → dòng Gemini gói 15 (qua khoá; nghe sơ bộ)."""
    g = "F:/CODING/Voiceaudit_ai002/gemini"
    kq = {r["stt"]: r for r in map(json.loads, open(os.path.join(g, "KQ_NGHE15_3011.jsonl"), encoding="utf-8"))}
    khoa = json.load(open(os.path.join(R, "nghe15_khoa_3011.json"), encoding="utf-8"))
    out = {}
    for k in khoa:
        f = k["goc"].split("p1_tunhien_v1/", 1)[-1]
        if k["stt"] in kq:
            out[f] = {**kq[k["stt"]], "giay": k.get("giay"), "nhom_goi": k.get("nhom")}
    return out


def bang() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    M = {k: {r["file"]: r for r in map(json.loads, open(OUT[k], encoding="utf-8"))} for k in ("m1", "m2")}
    K = {c: doc(c) for c in CAU_HINH}
    G = gemini()
    D = ds()
    xn = {f: it_loi(M["m1"][f]) and it_loi(M["m2"][f]) for f, _ in D}
    dc = [f for f, n in D if n == "dc"]
    hong = sum(xn[f] for f in dc) > 2
    L = ["# Hàng 15: đo độc lập lượng lời trên tệp thật dev (luật 2.99 A; số chọn, fold 0–2)", "",
         f"- Tập: {sum(n == 'doi' for _, n in D)} tệp có cấu hình chặn «quá ít tiếng nói» + {len(dc)} đối chứng cả ba cùng nhận.",
         f"- **Kiểm phép đo:** đối chứng bị xác nhận «ít lời» {sum(xn[f] for f in dc)}/{len(dc)} → "
         f"{'**PHÉP ĐO HỎNG** (> 2/20), chỉ báo số' if hong else 'dùng được (≤ 2/20)'}", "",
         "| cấu hình | chặn «quá ít» (tệp accept) | xác nhận ít lời (chặn đúng) | **oan15 (cách P1)** |", "|---|---|---|---|"]
    oan = {}
    for c in CAU_HINH:
        bi = [f for f in K[c] if quait(K[c][f])]
        oan[c] = sum(not xn[f] for f in bi)
        L.append(f"| {c} | {len(bi)} | {len(bi) - oan[c]} | {oan[c]} |")
    n_acc = sum(r["mong_doi"] == "accept" for r in K["k1moi"].values())
    nhom = {c: sum(r["mong_doi"] == "accept" and r["decision"] == "04" for r in K[c].values()) for c in CAU_HINH}
    khac = nhom["k1moi"] - sum(quait(r) for r in K["k1moi"].values())                 # chặn vì lý do khác (giống nhau ở 3 cấu hình?)
    L += ["", "| cấu hình | chặn oan cách nhóm (mọi tệp accept bị 04) | chặn oan cách P1 (lý do khác theo 2.93 + oan15) |", "|---|---|---|"]
    for c in CAU_HINH:
        khac_c = nhom[c] - sum(quait(r) for r in K[c].values())
        L.append(f"| {c} | {wilson(nhom[c], n_acc)} | lý do khác {khac_c} tệp (số P1 của 2.93 cho k1moi: 7/657) + oan15 {oan[c]} |")
    L += ["", f"- Chặn vì lý do khác (không phải «quá ít»): k1moi {khac} tệp; xem cột trên cho hai cấu hình SILa.", "",
          "## Cổng 2.99 A", ""]
    for c in CAU_HINH[1:]:
        ok = (not hong) and oan[c] <= oan["k1moi"]
        L.append(f"- {c}: oan15 {oan[c]} so với k1moi {oan['k1moi']} → **{'ĐẠT' if ok else 'TRƯỢT'}** (còn kiểm tổng cách P1 ≤ 2 %)")
    L += ["", "## Từng tệp", "", "| tệp | nhóm | k1moi / SILa_0.5 / SILa_0.3 | M1 Brouhaha s (%) | M2 whisper s (%) | xác nhận ít lời | Gemini s (%) · nhạc / hát · tin |",
          "|---|---|---|---|---|---|---|"]
    for f, n in D:
        q = " / ".join("04q" if quait(K[c][f]) else ("04" if K[c][f]["decision"] == "04" else "nhận") for c in CAU_HINH)
        a, b = M["m1"][f], M["m2"][f]
        g = G.get(f)
        gs = "–" if g is None else f"{g.get('giay_loi')} ({g.get('ty_le_loi_pct')}) · {int(bool(g.get('co_nhac')))}/{int(bool(g.get('co_hat')))} · {g.get('tu_tin')}"
        L.append(f"| `{f}` | {n} | {q} | {a['loi_s']} ({a['loi_pct']}) | {b['loi_s']} ({b['loi_pct']}) | {'có' if xn[f] else 'không'} | {gs} |")
    gk = [(f, g) for f, g in G.items() if f in xn and g.get("giay_loi") is not None]
    khop = sum(((g["giay_loi"] < MIN_S) or (g.get("ty_le_loi_pct", 100) < MIN_PCT)) == xn[f] for f, g in gk)
    L += ["", f"- Gemini (nghe sơ bộ) khớp kết luận «xác nhận ít lời» của M1 ∧ M2: {khop}/{len(gk)} tệp có trong cả hai."]
    out = os.path.join(R, "DO15_DOCLAP_0112.md")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def selftest() -> None:
    assert noi([[0, 1], [1.4, 2], [3, 4]]) == [[0, 2], [3, 4]]
    assert tong([[0, 1.5]], 10)["loi_pct"] == 15.0
    assert it_loi({"loi_s": 1.9, "loi_pct": 90}) and it_loi({"loi_s": 5, "loi_pct": 29.9}) and not it_loi({"loi_s": 3, "loi_pct": 30})
    D = ds()
    assert len({f for f, _ in D}) == len(D) and sum(n == "dc" for _, n in D) == 20, len(D)
    print("selftest đạt ·", sum(n == "doi" for _, n in D), "tệp đích + 20 đối chứng")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"m1": m1, "m2": m2, "bang": bang, "selftest": selftest}[sys.argv[1]]()
