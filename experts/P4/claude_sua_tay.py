# -*- coding: utf-8 -*-
"""P4 - T4.7 theo quy trinh SUA TAY, nguoi sua la Claude (P0 cho phep 07/11 theo loi nguoi dung). Nhan GHI DUNG: bo rieng p4_suatay_claude,
meta.source_edit = "claude_quy_trinh_tay" (khong phai "tay" = nguoi ngoai nhom). Chi de CHAM.
  asr : python -m experts.P4.claude_sua_tay asr [--lai-vi] [--goi <goi_sua_tay>]   -> <goi>/_claude/tu.json  {ten_wav: [[tu, dau, dau tu sau], ...]}
        (vi: VietASR Zipformer qua sherpa-onnx; en: whisper-small)
  ap  : python -m experts.P4.claude_sua_tay ap   [--goi ...]             doc <goi>/_claude/ke_hoach.json (Claude viet: moi tep mot thao tac)
        -> <goi>/_claude/da_sua/<goc>_claude_<kieu>.wav + .txt nhan Audacity, dung y thao tac Audacity:
           xoa  = Delete vung [mep phai tu truoc, mep trai tu sau] (cat cung, noi hai phan)
           thay = Delete vung tu bi thay + Paste doan tu (tep nguon / cung tep) vao cho do
           chen = Paste doan tu vao giua khe hai tu
           lam_muot = co: fade 10 ms hai mep moi noi (Effect -> Fade In / Fade Out tren vung nho)
  python -m experts.P4.claude_sua_tay selftest"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf

GOI = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "VoiceAudit_dl", "goi_sua_tay")
SR, FADE = 16000, 0.010
LANG = {f"n{n:02d}": ("vi" if n <= 4 else "en") for n in range(1, 9)}


def doc(goi: str) -> dict:
    """ten_wav -> duong dan, tren moi nXX/goc + nXX/nguon (ham thuan tren cay thu muc)."""
    return {f: os.path.join(goi, d, s, f) for d in sorted(LANG) if os.path.isdir(os.path.join(goi, d)) for s in ("goc", "nguon")
            for f in os.listdir(os.path.join(goi, d, s)) if f.endswith(".wav")}


ZIP = os.path.join(os.path.dirname(GOI), ".cache", "hf", "zipformer-vi-2025-04-20")   # VietASR Zipformer (sherpa-onnx), csukuangfj/sherpa-onnx-zipformer-vi-2025-04-20


def tu_tu_token(tokens: list, ts: list, dur: float) -> list:
    """token BPE (bat dau tu = ' ') + moc dau -> [[tu, dau, dau tu ke tiep]] (ham thuan)."""
    out = []
    for t, v in zip(tokens, ts):
        if t.startswith(" ") or not out:
            out.append([t.strip().lower(), float(v), None])
        else:
            out[-1][0] += t.lower()
    for k, w in enumerate(out):
        w[2] = out[k + 1][1] if k + 1 < len(out) else dur
    return [[w, round(a, 3), round(b, 3)] for w, a, b in out if w]


def asr(goi: str, lai_vi: bool = False) -> None:
    """vi: VietASR Zipformer (sherpa-onnx, CPU); en: whisper-small. Moc = dau moi tu (cuoi = dau tu ke tiep)."""
    tep = doc(goi)
    lang_of = {f: LANG[p.split(os.sep)[-3]] for f, p in tep.items()}
    out_p = os.path.join(goi, "_claude", "tu.json")
    out = json.load(open(out_p, encoding="utf-8")) if os.path.exists(out_p) else {}
    if lai_vi:
        out = {f: v for f, v in out.items() if lang_of.get(f) != "vi"}
    os.makedirs(os.path.dirname(out_p), exist_ok=True)
    import sherpa_onnx
    r = sherpa_onnx.OfflineRecognizer.from_transducer(encoder=f"{ZIP}/encoder-epoch-12-avg-8.onnx", decoder=f"{ZIP}/decoder-epoch-12-avg-8.onnx",
                                                      joiner=f"{ZIP}/joiner-epoch-12-avg-8.onnx", tokens=f"{ZIP}/tokens.txt", num_threads=8,
                                                      decoding_method="modified_beam_search")
    for f in sorted(x for x in tep if lang_of[x] == "vi" and x not in out):
        x, sr = sf.read(tep[f], dtype="float32")
        st = r.create_stream(); st.accept_waveform(sr, x); r.decode_stream(st)
        out[f] = tu_tu_token(list(st.result.tokens), list(st.result.timestamps), len(x) / sr)
    json.dump(out, open(out_p, "w", encoding="utf-8"), ensure_ascii=False)
    en = sorted(x for x in tep if lang_of[x] == "en" and x not in out)
    if en:
        import torch
        from transformers import pipeline
        asr_p = pipeline("automatic-speech-recognition", model="openai/whisper-small", device=0 if torch.cuda.is_available() else -1, chunk_length_s=30)
        for f in en:
            x, sr = sf.read(tep[f], dtype="float32")
            res = asr_p({"raw": x, "sampling_rate": sr}, return_timestamps="word", generate_kwargs={"language": "en", "task": "transcribe"})
            ws = [[c["text"].strip(), float(c["timestamp"][0])] for c in res["chunks"] if c["text"].strip()]
            out[f] = [[w, round(a, 3), round(ws[k + 1][1] if k + 1 < len(ws) else len(x) / sr, 3)] for k, (w, a) in enumerate(ws)]
        json.dump(out, open(out_p, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"{len(out)} tep co moc tu -> {out_p}")


def bien(x: np.ndarray, words: list, k: int) -> float:
    """ranh gioi TRUOC tu k (1..n-1), nhu nguoi nhin dang song: cho RMS 10 ms nho nhat trong [dau_k - 0,25 s, dau_k + 0,04 s],
    khong lui qua dau tu k-1 + 0,06 s (ham thuan tren x)."""
    a = max(words[k - 1][1] + 0.06, words[k][1] - 0.25)
    b = max(a + 0.02, words[k][1] + 0.04)
    h = int(0.010 * SR)
    ia, ib = int(a * SR), min(len(x) - h, int(b * SR))
    if ib <= ia:
        return words[k][1]
    e = [float(np.mean(x[i:i + h] ** 2)) for i in range(ia, ib, h // 2)]
    return (ia + int(np.argmin(e)) * (h // 2) + h // 2) / SR


def fade(y: np.ndarray, vao: bool, ra: bool) -> np.ndarray:
    n = min(len(y) // 2, int(FADE * SR))
    y = y.copy()
    if n and vao:
        y[:n] *= np.linspace(0, 1, n, dtype=np.float32)
    if n and ra:
        y[-n:] *= np.linspace(1, 0, n, dtype=np.float32)
    return y


def ap_mot(x: np.ndarray, kieu: str, a: float, b: float, donor: np.ndarray | None, muot: bool) -> tuple[np.ndarray, float, float]:
    """mot thao tac Audacity tren x: xoa [a, b] / thay [a, b] bang donor / chen donor tai a (= b). Tra (y, moc_dau, moc_cuoi) tren tep da sua (ham thuan)."""
    ia, ib = int(round(a * SR)), int(round(b * SR))
    trai, phai = x[:ia], x[ib:]
    if kieu == "xoa":
        if muot:
            trai, phai = fade(trai, False, True), fade(phai, True, False)
        return np.concatenate([trai, phai]), a, a
    d = fade(donor, True, True) if muot else donor
    if muot:
        trai, phai = fade(trai, False, True), fade(phai, True, False)
    return np.concatenate([trai, d, phai]), a, a + len(d) / SR


def ap(goi: str) -> None:
    """ke_hoach.json: [{goc, kieu, i, j, nguon, k, l, muot}] — chi so TU (0-based) trong tu.json: xoa / thay tu i..j cua goc; chen: truoc tu i;
    doan dan = tu k..l cua `nguon` (id tep nguon hoac "cung_tep"). Ranh gioi = bien() (cho lang truoc tu)."""
    tep = doc(goi)
    tu = json.load(open(os.path.join(goi, "_claude", "tu.json"), encoding="utf-8"))
    plan = json.load(open(os.path.join(goi, "_claude", "ke_hoach.json"), encoding="utf-8"))
    ra = os.path.join(goi, "_claude", "da_sua")
    os.makedirs(ra, exist_ok=True)
    ok = 0
    for p in plan:
        g = p["goc"] + ".wav"
        x, _ = sf.read(tep[g], dtype="float32")
        w = tu[g]
        i, j = p["i"], p.get("j", p["i"])
        assert 1 <= i and (p["kieu"] == "chen" or j <= len(w) - 2), p          # khong sua tu dau / cuoi tep
        a = bien(x, w, i)
        b = a if p["kieu"] == "chen" else bien(x, w, j + 1)
        cu = " ".join(t[0] for t in w[i:j + 1]) if p["kieu"] != "chen" else ""
        donor, moi = None, ""
        if p["kieu"] != "xoa":
            src = p["goc"] if p["nguon"] == "cung_tep" else p["nguon"]
            dx, _ = sf.read(tep[src + ".wav"], dtype="float32")
            dw = tu[src + ".wav"]
            k, l = p["k"], p.get("l", p["k"])
            na = bien(dx, dw, k) if k >= 1 else max(0.0, dw[0][1] - 0.05)
            nb = bien(dx, dw, l + 1) if l + 1 < len(dw) else min(len(dx) / SR, dw[l][2])
            donor = dx[int(round(na * SR)):int(round(nb * SR))]
            moi = " ".join(t[0] for t in dw[k:l + 1])
            if not 0.1 <= len(donor) / SR <= 5.0:
                print("BO (doan dan ngoai 0,1-5 s):", p); continue
        y, s0, e0 = ap_mot(x, p["kieu"], a, b, donor, p["muot"])
        stem = f"{p['goc']}_claude_{p['kieu']}"
        sf.write(os.path.join(ra, stem + ".wav"), y, SR, subtype="PCM_16")
        chu = {"xoa": f"xoa|{cu}", "thay": f"thay|{cu}|{moi}|{p.get('nguon', '')}", "chen": f"chen|{moi}|{p.get('nguon', '')}"}[p["kieu"]]
        open(os.path.join(ra, stem + ".txt"), "w", encoding="utf-8").write(f"{s0:.6f}\t{e0:.6f}\t{chu}\n")
        ok += 1
    print(f"{ok}/{len(plan)} tep da sua -> {ra}")


def selftest() -> None:
    x = np.arange(SR * 2, dtype=np.float32)
    y, s, e = ap_mot(x, "xoa", 0.5, 1.0, None, False)
    assert len(y) == SR * 1.5 and s == e == 0.5 and y[8000] == x[16000]
    d = np.ones(1600, np.float32)
    y, s, e = ap_mot(x, "thay", 0.5, 1.0, d, False)
    assert len(y) == SR * 2 - 8000 + 1600
    assert abs(e - s - 0.1) < 1e-9 and y[8000] == 1
    y, s, e = ap_mot(x, "chen", 1.0, 1.0, d, True)
    assert len(y) == SR * 2 + 1600 and y[16000] == 0 and y[16800] == 1     # fade vao doan chen
    w = tu_tu_token([" THÌ", " ĐÓ", " DO", "S", "IN"], [0.0, 0.3, 0.6, 0.7, 0.8], 1.5)
    assert w == [["thì", 0.0, 0.3], ["đó", 0.3, 0.6], ["dosin", 0.6, 1.5]], w
    z = np.ones(SR * 2, np.float32); z[int(0.40 * SR):int(0.45 * SR)] = 0            # khe lang 0,40-0,45 s truoc tu bat dau 0,5 s
    assert 0.40 <= bien(z, [["a", 0.0, 0.5], ["b", 0.5, 1.0]], 1) <= 0.45
    print("claude_sua_tay selftest dat")


if __name__ == "__main__":
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("buoc", choices=["asr", "ap", "selftest"])
    ap_.add_argument("--goi", default=GOI)
    ap_.add_argument("--lai-vi", dest="lai_vi", action="store_true", help="chay lai ASR tieng Viet (Zipformer) de len ban cu")
    a = ap_.parse_args()
    {"asr": lambda: asr(a.goi, a.lai_vi), "ap": lambda: ap(a.goi), "selftest": selftest}[a.buoc]()
