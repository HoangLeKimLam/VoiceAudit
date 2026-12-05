# -*- coding: utf-8 -*-
"""04/12 (P0 tra loi 04/12 §5 viec 4, huong (i)): UNG VIEN XOA TU KHOANG GIUA TU (can chinh ASR CTC) — buoc DINH GIA truoc khi xay.
Cau hoi: moi xoa tieng Viet «khong co ung vien» (cot xoa ung vien quanh moi < 0,02) co nam o khoang giua hai tu khong, va moi giay loi
that sinh bao nhieu khoang (= so ung vien them, ap luc vu oan)? Chua hoc gi, chua doi ung vien nao.
  trich --lang vi|en   (GPU) CTC wav2vec2 (vi: nguyenvulebinh/wav2vec2-base-vietnamese-250h; en: facebook/wav2vec2-base-960h) tren moi tep goc
                       natvi / naten (items_nat: bo lockbox) -> cache/n1204_khe/ctc_<lang>.pkl {id: (T, 2) f16 [p blank, p ranh tu '|'], argmax (T,) int16}
  phan_tich            (CPU) -> experts/P4/n1204/khe_asr/DINH_GIA_KHE.md
Khung CTC wav2vec2 = 20 ms (buoc 320 mau) nhu khung he thong."""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
from experts.P4 import common as C  # noqa: E402

CD = os.path.join(KHO, "experts", "P4", "cache", "n1204_khe")
MD = {"vi": "nguyenvulebinh/wav2vec2-base-vietnamese-250h", "en": "facebook/wav2vec2-base-960h"}
HUB = os.path.join(os.environ["HF_HOME"], "hub") if os.environ.get("HF_HOME") else None    # chot truoc items_nat (setup_env ghi de HF_HOME)
DT, SR = 0.02, 16000


def trich(a) -> None:
    import torch
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
    from experts.P4.n1111.m01_nen_vi.a1 import doc_wav
    dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.set_num_threads(2)
    pr = Wav2Vec2Processor.from_pretrained(MD[a.lang], cache_dir=HUB); m = Wav2Vec2ForCTC.from_pretrained(MD[a.lang], cache_dir=HUB).to(dev).eval()
    if dev == "cuda":
        m.half()
    tk = pr.tokenizer; blank, ws = tk.pad_token_id, tk.convert_tokens_to_ids(tk.word_delimiter_token)
    items = C.items_nat(); bo = "v6natvi" if a.lang == "vi" else "v6naten"
    ids = sorted(i for i, it in items.items() if it["set"] == bo and it["cfg"] == "goc" and it.get("wav"))[: a.lim or None]
    os.makedirs(CD, exist_ok=True); p = os.path.join(CD, f"ctc_{a.lang}.pkl"); out = pickle.load(open(p, "rb")) if os.path.exists(p) else {}
    t0, giay = time.time(), 0.0
    for n, i in enumerate(ids):
        if i in out:
            continue
        x = doc_wav(items[i]["wav"]); giay += len(x) / SR
        v = pr(x, sampling_rate=SR, return_tensors="pt").input_values.to(dev)
        with torch.no_grad():
            lg = m(v.half() if dev == "cuda" else v).logits[0].float()
        pb = torch.softmax(lg, -1)
        out[i] = {"P": torch.stack([pb[:, blank], pb[:, ws]], 1).cpu().numpy().astype(np.float16), "am": lg.argmax(-1).cpu().numpy().astype(np.int16),
                  "blank": blank, "ws": ws}
        if n % 500 == 0:
            print(f"  {n}/{len(ids)} tep, {giay / 3600:.2f} h am, {time.time() - t0:.0f} s", flush=True)
            pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    print(f"trich {a.lang}: {len(out)} tep, {giay / 3600:.2f} h am, {time.time() - t0:.0f} s -> {p}", flush=True)


def khe(am: np.ndarray, blank: int, ws: int, kmin: int) -> list:
    """[(dau, cuoi)] khung KHOANG GIUA HAI TU: doan blank / '|' giua hai khung ky tu, CO it nhat mot khung '|' (blank giua ky tu cung mot tu
    khong tinh), dai >= kmin; khong tinh dau / cuoi tep (ham thuan)."""
    ch = np.flatnonzero((am != blank) & (am != ws))
    return [(int(a_ + 1), int(b_ - 1)) for a_, b_ in zip(ch[:-1], ch[1:]) if b_ - a_ - 1 >= kmin and (am[a_ + 1:b_] == ws).any()]


def phan_tich(a) -> None:
    items = C.items_nat(); O = pickle.load(open(os.path.join(C.OOF_DIR, "h6w6b2m3_vft4v.pkl"), "rb"))
    L = ["# Định giá ứng viên xoá từ khoảng giữa từ (CTC) — 04/12", "",
         "Cột xoá ứng viên `h6w6b2m3_vft4v`; «không ứng viên» = max cột xoá trong ±0,5 s quanh mối < 0,02. Bỏ VSS (thước 04/12). "
         "Khoảng giữa từ = đoạn blank / `|` giữa hai khung ký tự CTC, dài ≥ k khung (20 ms). «Trúng» = mối nằm trong khoảng nới ± d ms.", ""]
    for lg in ("vi", "en"):
        p = os.path.join(CD, f"ctc_{lg}.pkl")
        if not os.path.exists(p):
            continue
        Cc = pickle.load(open(p, "rb")); bo = "v6natvi" if lg == "vi" else "v6naten"
        ids = [i for i in Cc if items[i]["set"] == bo and str(items[i]["meta"].get("source")) != "vss" and i in O]
        L += [f"## {lg} — {len(ids)} tệp gốc không VSS", "", "| k khung | nới d | mối xoá | không ứng viên | trúng khoảng: mọi mối | trúng: mối không ứng viên | khoảng / giây lời tệp thật | đỉnh cột xoá / giây tệp thật |",
              "|---|---|---|---|---|---|---|---|"]
        for k in (2, 3, 5):
            for d in (0, 100, 200):
                nm = nk = tm = tk = 0; nkhe = giay = ndinh = 0.0
                for i in ids:
                    c = Cc[i]; K = khe(c["am"].astype(int), c["blank"], c["ws"], k); c1 = np.asarray(O[i], np.float32)[:, 1]
                    if items[i]["real"]:
                        nkhe += len(K); giay += len(c["am"]) * DT; ndinh += sum(c1[t] == c1[max(0, t - 1):t + 2].max() for t in np.flatnonzero(c1 > 0.02))
                    for j in C.joints2(items[i]["meta"])[1]:
                        f = j / DT; nm += 1; w = c1[max(0, int(f) - 25):int(f) + 26]; khong = (w.max() if len(w) else 0) < 0.02; nk += khong
                        trung = any(s_ - d / 1000 / DT <= f <= e_ + 1 + d / 1000 / DT for s_, e_ in K); tm += trung; tk += trung and khong
                L.append(f"| {k} | {d} ms | {nm} | {nk} ({nk / max(nm, 1):.0%}) | {tm / max(nm, 1):.1%} | {tk / max(nk, 1):.1%} | {nkhe / max(giay, 1):.2f} | {ndinh / max(giay, 1):.2f} |")
        L.append("")
    ra = os.path.join(os.path.dirname(os.path.abspath(__file__)), "DINH_GIA_KHE.md"); open(ra, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["trich", "phan_tich"]); ap.add_argument("--lang", default="vi"); ap.add_argument("--lim", type=int, default=0)
    a = ap.parse_args(); {"trich": trich, "phan_tich": phan_tich}[a.cmd](a)
