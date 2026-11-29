# -*- coding: utf-8 -*-
"""k04_kenh (10/11): ngan hang kenh ung dung RIENG cho tap HOC + sinh truoc mot ban kenh cho moi tep goc natvi / naten (moi fold).
Bo cham p4_dieukien_kenh (v6.phone.channels, KHONG dung o day):
  zalo = NS2+AGC -> AAC32@16k · goi = NS2+AGC -> opus_voip24 -> mat goi 2 % -> AAC64@44,1k · volte = NS1 -> AMR-WB 12,65 -> AAC128@16k · whatsapp = HPF80 -> opus_voip16.
Ngan hang nay: NS muc 1 / 3 (KHONG BAO GIO 2), AGC ngau nhien, AAC 20/24/40/48, opus_voip 12/20/32, AMR-WB 8,85/15,85/23,85, mat goi 0,5-5 %,
HPF 100-200 Hz, on mau 1/f^b 15-35 dB truoc NS (khong dung tep MUSAN cua bo cham), RNG crc32(id) ^ 0x04. Moc giu (channels.align).
  PATH=<ffmpeg_tinh>:$PATH .venv/bin/python experts/P4/n1011/k04_kenh/kenh_k04.py sinh [--limit N] [--out DIR] [--ids tep_id]
  .venv/bin/python experts/P4/n1011/k04_kenh/kenh_k04.py selftest"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import time
import zlib

import numpy as np
import soundfile as sf

SR = 16000
KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
HT = os.environ.get("P4_HE_THONG", "/data/work/longvnm/local/VoiceAudit_dl/he_thong_p1")
OUT = os.path.join(KHO, "experts", "P4", "cache", "n1011_k04_kenh", "kenh")
KIND = re.compile(r"^(ghep|xoa|nguyen_ban|da_)")                      # tep co moi 03 + am that; nen_* / giong_* / doi_giong giu vang nhu FT-4v
_sp = importlib.util.spec_from_file_location("p4_channels", os.path.join(KHO, "v6", "phone", "channels.py"))
CH = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(CH)


def on_mau(n: int, rng: np.random.Generator) -> np.ndarray:
    """on 1/f^b, b ~ U(0, 2) (trang -> nau)."""
    f = np.fft.rfftfreq(n, 1 / SR)
    s = (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))) / np.maximum(f, 20) ** (rng.uniform(0, 2) / 2)
    z = np.fft.irfft(s, n).astype(np.float32)
    return z / (z.std() + 1e-9)


def chuoi(rng: np.random.Generator) -> list:
    """buoc theo dinh dang channels.CONFIGS (+ ("on", snr)) — ham thuan theo rng."""
    st = [("on", float(rng.uniform(15, 35)))] if rng.random() < 0.5 else []
    st.append(("webrtc", int(rng.choice([1, 3])), bool(rng.random() < 0.6)) if rng.random() < 0.85 else ("hpf", float(rng.uniform(100, 200))))
    h = int(rng.integers(4))
    if h == 0:                                                         # kieu tin nhan (zalo-like)
        st.append(("codec", "aac", int(rng.choice([20, 24, 40, 48])), 16000))
    elif h == 1:                                                       # kieu goi app roi ghi lai
        st += [("codec", "opus_voip", int(rng.choice([12, 20, 32])), 16000), ("loss", float(rng.uniform(0.005, 0.05)))]
        if rng.random() < 0.7:
            st.append(("codec", "aac", int(rng.choice([48, 96])), 44100))
    elif h == 2:                                                       # kieu VoLTE ghi cuoc goi
        st.append(("codec", "amrwb", float(rng.choice([8.85, 15.85, 23.85])), 16000))
        if rng.random() < 0.7:
            st.append(("codec", "aac", int(rng.choice([64, 96])), 16000))
    else:                                                              # kieu WhatsApp / Telegram
        st.append(("codec", "opus_voip", int(rng.choice([12, 20, 32])), 16000))
    return st


def ap(y: np.ndarray, st: list, rng: np.random.Generator) -> np.ndarray:
    z = np.asarray(y, np.float32)
    for s in st:
        if s[0] == "on":
            nz = on_mau(len(z), rng)
            z = z + nz * np.sqrt((z ** 2).mean() / 10 ** (s[1] / 10))
        elif s[0] == "webrtc":
            z = CH.webrtc(z, s[1], s[2])
        elif s[0] == "hpf":
            z = CH.hpf(z, s[1])
        elif s[0] == "codec":
            z = CH.codec(z, s[1], s[2], s[3])
        elif s[0] == "loss":
            z, _ = CH.packet_loss(z, s[1], rng)
    z = np.asarray(z, np.float32)[:len(y)]
    z = np.pad(z, (0, len(y) - len(z)))
    pk = float(np.abs(z).max()) if len(z) else 0.0
    return (z / pk * 0.999 if pk > 0.999 else z).astype(np.float32)


def nguon() -> list:
    """(id, wav) natvi / naten cfg goc, KIND, khong lockbox / ngoai_pham_vi — moi fold (fold != k chon luc hoc)."""
    out = []
    for s in ("natvi", "naten"):
        for e in json.load(open(os.path.join(HT, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            m = e["meta"]
            if e["cfg"] == "goc" and e.get("wav") and KIND.match(e["kind"]) and not m.get("lockbox") and not m.get("ngoai_pham_vi"):
                out.append((e["id"], os.path.normpath(os.path.join(HT, "data_labels", "realistic_v4", e["wav"]))))
    return sorted(out)


def sinh(limit: int, out: str, ids: str = "") -> None:
    os.makedirs(out, exist_ok=True)
    src = nguon()
    if ids:                                                            # smoke: dung cac id cua tap hoc da lay mau
        keep = set(open(ids, encoding="utf-8").read().split())
        src = [s for s in src if s[0] in keep]
    if limit:
        src = src[::max(1, len(src) // limit)][:limit]
    idx_p = os.path.join(out, "chuoi.jsonl")
    xong = set()
    if os.path.exists(idx_p):
        xong = {json.loads(l)["id"] for l in open(idx_p, encoding="utf-8")}
    t0, loi = time.time(), 0
    print(f"k04 sinh {len(src)} tep ({len(xong)} da co) -> {out}", flush=True)
    with open(idx_p, "a", encoding="utf-8") as fi:
        for k, (i, w) in enumerate(src):
            if i in xong:
                continue
            rng = np.random.default_rng(zlib.crc32(i.encode()) ^ 0x04)
            try:
                y, sr = sf.read(w, dtype="float32")
                y = y.mean(1) if y.ndim > 1 else y
                assert sr == SR
                st = chuoi(rng)
                sf.write(os.path.join(out, i + ".flac"), ap(y, st, rng), SR, subtype="PCM_16")
                fi.write(json.dumps({"id": i, "chuoi": st}) + "\n"); fi.flush()
            except Exception as ex:                                    # noqa: BLE001  mot tep hong khong dung ca luot
                loi += 1
                print(f"  bo {i}: {type(ex).__name__} {str(ex)[:120]}", flush=True)
            if (k + 1) % 250 == 0:
                print(f"  {k + 1}/{len(src)} ({(time.time() - t0) / 60:.1f} phut, loi {loi})", flush=True)
    n = sum(1 for _ in open(idx_p, encoding="utf-8"))
    print(f"k04 sinh xong: {n} ban kenh, loi {loi}, {(time.time() - t0) / 60:.1f} phut", flush=True)
    if loi > 0.02 * max(len(src), 1):
        sys.exit(1)


def selftest() -> None:
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(300):
        st = chuoi(rng)
        for s in st:
            assert not (s[0] == "webrtc" and s[1] == 2), s                       # khong trung muc NS cua bo cham
            assert s[0] != "codec" or (s[1], s[2]) not in {("aac", 32), ("opus_voip", 24), ("opus_voip", 16), ("amrwb", 12.65), ("aac", 128)}, s
            seen.add(s[0])
    assert seen == {"on", "webrtc", "hpf", "codec", "loss"}, seen
    assert chuoi(np.random.default_rng(5)) == chuoi(np.random.default_rng(5))
    x = np.zeros(2 * SR, np.float32); x[SR] = 0.5; x += 0.01 * np.random.default_rng(1).standard_normal(2 * SR).astype(np.float32)
    z = ap(x, [("hpf", 150.0), ("on", 30.0)], np.random.default_rng(2))
    assert z.shape == x.shape and abs(int(np.argmax(np.abs(z))) - SR) <= 2      # moc khong lech
    print(f"kenh_k04 selftest dat ({len(nguon())} tep nguon)")


if __name__ == "__main__":
    import argparse
    a = argparse.ArgumentParser()
    a.add_argument("buoc", choices=["sinh", "selftest"])
    a.add_argument("--limit", type=int, default=0)
    a.add_argument("--out", default=OUT)
    a.add_argument("--ids", default="")
    a = a.parse_args()
    selftest() if a.buoc == "selftest" else sinh(a.limit, a.out, a.ids)
