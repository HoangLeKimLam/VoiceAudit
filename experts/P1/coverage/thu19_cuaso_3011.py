# -*- coding: utf-8 -*-
"""Hàng 19, ứng viên SPKsw: nhúng theo CỬA SỔ TRƯỢT ngắn trên vùng lời (thay đoạn «(cửa sổ 10 s, người cục bộ) ≥ 1 s» của SPK).
Lý do (chan_doan19_3011): tệp 5–6 người chỉ ra trung vị 3 đoạn → trần đếm 1/24 và 0/24, gom cụm nào cũng không vượt.
Luật chốt TRƯỚC khi xem số (NHAT_KY 2.56):
  cửa sổ W ∈ {1.0, 1.5} s, bước W/2; giữ cửa sổ có ≥ 50 % khung một-người (seg 3.0 lớp 1–3; sửa 30/11 vì mặt nạ K1 chỉ phủ ~19 % khung → 0 cửa sổ), ≤ 10 % khung chồng (lớp ≥ 4), không quá nửa số 0;
  AHC average cosine, t ∈ 0.20..0.85 bước 0.05; chỉ đếm cụm có ≥ m cửa sổ, m ∈ {1, 2, 3}; cận dưới «chồng > 10 % → ≥ 2» giữ như SPK.
  Chọn: đúng nhiều nhất trên p1_nguoi_v1; hoà → t lớn hơn, rồi m lớn hơn. Tệp bị chặn vì lý do khác tính sai ở mọi cấu hình (như chon19).
  luu <wes|ecapa> <W>   : một lượt K1, lưu nhúng cửa sổ → RES/q3011_sw19_<emb>_<W>.pkl
  quet <wes|ecapa> <W>  : quét (t, m), in bảng theo ca, ghi RES/q3011_sw19_<emb>_<W>.json
"""
from __future__ import annotations

import collections
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import uv_3011 as V  # noqa: E402

T_LUOI = [float(x) for x in np.round(np.arange(0.20, 0.86, 0.05), 2)]
M_LUOI = (1, 2, 3)

# CAM++ (3D-Speaker, Apache-2.0) bản ONNX của sherpa-onnx; tải 30/11 (NHAT_KY 2.58). Tên emb không được có «_» (SPKsw_<emb>_...).
CAMPP = {"camen": "3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx",
         "camzh": "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx",
         "camzhen": "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"}


class _Campp:
    """fbank Kaldi 80 chiều trên mẫu [−1, 1] (metadata normalize_samples = 1), trừ trung bình toàn đoạn (global-mean)."""

    def __init__(self, ten: str):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.s = ort.InferenceSession(os.path.join(V.MODELS, "campplus", CAMPP[ten]), so, providers=["CPUExecutionProvider"])

    def embed_utterance(self, y):
        import torch
        import torchaudio.compliance.kaldi as kaldi
        fb = kaldi.fbank(torch.from_numpy(np.asarray(y, np.float32))[None], num_mel_bins=80, dither=0.0, sample_frequency=16000)
        return self.s.run(None, {"x": (fb - fb.mean(0)).numpy()[None]})[0][0]


_nhung_goc = V._nhung


def _nhung(emb: str):
    if emb not in CAMPP:
        return _nhung_goc(emb)
    k = ("enc", emb)
    if k not in V._MEMO:
        V._MEMO[k] = _Campp(emb)
    return V._MEMO[k]


V._nhung = _nhung


def cua_so(y, mask, emb: str, W: float, win: float = 0.03) -> tuple:
    """(ma trận nhúng các cửa sổ hợp lệ, tỉ lệ chồng toàn tệp)."""
    y, mask = np.asarray(y, np.float32), np.asarray(mask, bool)
    cls = V.seg_logits(y).argmax(-1).ravel()                     # khung 270 mẫu, nối các cửa sổ 10 s (xấp xỉ như doan_mot_nguoi)
    n, fn = int(W * 16000), int(win * 16000)
    E = []
    for s in range(0, len(y) - n + 1, n // 2):
        # mặt nạ K1 (mask) chỉ phủ ~19 % khung ở tệp nói liên tục → lọc theo seg 3.0: lớp 1–3 = đúng một người
        o = cls[s // V.SEG_HOP:(s + n) // V.SEG_HOP]
        g = y[s:s + n]
        if len(o) == 0 or ((o >= 1) & (o <= 3)).mean() < 0.5 or (o >= 4).mean() > 0.10 or np.mean(np.abs(g) < 3e-5) > 0.5:
            continue
        E.append(V._nhung(emb).embed_utterance(g))
    tot = cls[:int(len(y) / V.SEG_HOP) + 1]
    return np.array(E), float((tot >= 4).sum() / max(1, (tot > 0).sum()))


def dem(E: np.ndarray, ov: float, t: float, m: int) -> int:
    from scipy.cluster.hierarchy import fcluster, linkage
    n = 1
    if len(E) >= 2:
        lab = fcluster(linkage(E, method="average", metric="cosine"), t=t, criterion="distance")
        n = sum(c >= m for c in collections.Counter(lab).values())
    return max(1, n, 2 if ov > V.SPK_OV_LB else 1)


def _ten(emb: str, W: float, duoi: str) -> str:
    return os.path.join(V.RES, f"q3011_sw19_{emb}_{W}.{duoi}")


def luu(emb: str, W: float) -> None:
    from vaudit.k1 import REASON
    k1 = V._chuan_bi()
    d = os.path.join(V.V6, "p1_nguoi_v1")
    cases = json.load(open(os.path.join(d, "cases.json"), encoding="utf-8"))
    go = V.U.ap(f"SPK{emb}_0.5", k1, V.DEV)                     # cùng trạng thái K1 như chon19
    goc, goi, rows = k1.count_speakers, [], []
    try:
        def ghi(y, mask, win=0.03):
            goi.append(cua_so(y, mask, emb, W, win))
            return goc(y, mask, win)
        ghi.last = None
        k1.count_speakers = ghi
        for i, c in enumerate(cases):
            n0 = len(goi)
            r = k1.check(os.path.join(d, c["file"]), extended=False, events=False)
            rows.append({**c, "goi": goi[n0:], "khac": [x for x in r["reasons"] if REASON["qua_4_nguoi"] not in x]})
            if i % 25 == 0:
                print(i, len(cases), c["file"], flush=True)
    finally:
        k1.count_speakers = goc
        go()
    pickle.dump(rows, open(_ten(emb, W, "pkl"), "wb"))
    print("đã lưu", _ten(emb, W, "pkl"), len(rows))


def quet(emb: str, W: float) -> dict:
    rows = pickle.load(open(_ten(emb, W, "pkl"), "rb"))
    kq = {}
    for t in T_LUOI:
        for m in M_LUOI:
            dung = collections.Counter()
            for r in rows:
                if r["khac"] or not r["goi"]:
                    continue
                n = max(dem(E, ov, t, m) for E, ov in r["goi"])
                dung[r["ca"]] += {"accept": n == 1, "canh_bao": 2 <= n <= 4, "04": n > 4}[r["mong_doi"]]
            kq[f"{t}_{m}"] = dict(dung)
    best = max(kq, key=lambda k: (sum(kq[k].values()), float(k.split("_")[0]), int(k.split("_")[1])))
    so_cs = [sum(len(E) for E, _ in r["goi"]) for r in rows]
    out = {"emb": emb, "W": W, "n": len(rows), "chon": best, "dung_chon": sum(kq[best].values()), "theo_ca_chon": kq[best],
           "cua_so_moi_tep_trung_vi": float(np.median(so_cs)), "theo_cau_hinh": kq}
    json.dump(out, open(_ten(emb, W, "json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return out


def soi(f: str) -> None:
    """In thống kê lọc cửa sổ trên một tệp (kiểm phân bố đầu ra)."""
    k1 = V._chuan_bi()
    goc = k1.count_speakers

    def ghi(y, mask, win=0.03):
        y, mask = np.asarray(y, np.float32), np.asarray(mask, bool)
        cls = V.seg_logits(y).argmax(-1).ravel()
        print("len y", len(y), "len mask", len(mask), "mask dtype/mean", mask.dtype, round(float(mask.mean()), 3), "win", win,
              "len cls", len(cls), "lớp", dict(collections.Counter(cls.tolist())))
        n, fn = 24000, int(win * 16000)
        for s in range(0, len(y) - n + 1, n // 2):
            m, o = mask[s // fn:(s + n) // fn], cls[s // V.SEG_HOP:(s + n) // V.SEG_HOP]
            print(f"  {s / 16000:5.2f}s lời {m.mean() if len(m) else -1:.2f} chồng {(o >= 4).mean() if len(o) else -1:.2f}"
                  f" số0 {np.mean(np.abs(y[s:s + n]) < 3e-5):.2f}")
        return goc(y, mask, win)
    ghi.last = None
    k1.count_speakers = ghi
    try:
        k1.check(f, extended=False, events=False)
    finally:
        k1.count_speakers = goc


def selftest() -> None:
    a, b = np.eye(4)[0], np.eye(4)[1]
    E = np.array([a, a + 0.01, b, b + 0.01, b - 0.01])
    assert dem(E, 0.0, 0.3, 1) == 2 and dem(E, 0.0, 0.3, 3) == 1 and dem(E[:1], 0.0, 0.3, 1) == 1 and dem(E[:1], 0.2, 0.3, 1) == 2
    print("thu19_cuaso selftest đạt")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    a = sys.argv[1:]
    if a[0] == "selftest":
        selftest()
    elif a[0] == "soi":
        soi(a[1])
    elif a[0] == "luu":
        luu(a[1], float(a[2]))
    elif a[0] == "quet":
        o = quet(a[1], float(a[2]))
        print(json.dumps({k: v for k, v in o.items() if k != "theo_cau_hinh"}, ensure_ascii=False))
    else:
        raise SystemExit(__doc__)
