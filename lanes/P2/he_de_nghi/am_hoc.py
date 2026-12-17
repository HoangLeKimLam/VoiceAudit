# -*- coding: utf-8 -*-
"""P2 (17/12, THAM DO) — SO DO AM THANH MOI cho cong 01: nen on trong khoang lang, do deu cua nen, vet codec, do phang pho, buoc nhay nen.
Cau hoi: them cac so do nay vao diem kenh thi cong tach that / sua tot hon tren 47 nhom kenh en chua thay khong?
Goi du lieu P2 khong co am thanh natvi / naten -> CHI hoc va do tren ghi am ngoai doi; ket qua chi tra loi «co tin hieu them khong», chua phai cong nop duoc.
Moi bien the hoc tren bo cao cu khong giu rieng (fold khac), do tren 47 nhom moi; hieu ghep cap, lay mau lai theo nhom kenh.

  PYTHONPATH="$PWD/.cache/gpu_lib" bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/he_de_nghi/am_hoc.py
  .venv/Scripts/python.exe lanes/P2/he_de_nghi/am_hoc.py selftest"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(BASE, "lanes", "P2", "cong01"))
import numpy as np  # noqa: E402

import cong_v2 as CV  # noqa: E402

HC, MP = CV.HC, CV.MP
OUT_MD = os.path.join(HERE, "KET_QUA_AM_HOC.md")
CACHE = os.path.join(HC.CACHE, "p2_am_hoc.npz")
SR, N_FFT, HOP, N_BANG = 16000, 512, 160, 16
LANG_TI = 0.2               # 20 % khung nho nhat = «khoang lang»
DOAN_S = 1.0                # do deu nen: so nen giua cac doan 1 s
N_BOOT = 2000
MUC = 0.05
NHAY = 6 + 4 * N_BANG + 3    # vi tri «nhay nen lon nhat» trong vector
EPS = 10 ** -7.8            # san = muc nhieu luong tu 16 bit: khoang lang SO khong keo lech phep do nen
PHIEN_BAN = "2"             # doi khi sua dac_trung: cache cu bi bo
BUOC_HZ = 8                 # so bin (250 Hz) moi ben khi tim bac cat pho cua codec


def pho(x: np.ndarray, thiet_bi: str):
    """Cong suat STFT (khung, bin) dB, tren GPU neu co."""
    import torch
    t = torch.tensor(x, dtype=torch.float32, device=thiet_bi)
    S = torch.stft(t, N_FFT, HOP, window=torch.hann_window(N_FFT, device=thiet_bi), center=False, return_complex=True).abs() ** 2
    return S.T


def dac_trung(x: np.ndarray, thiet_bi: str = "cpu") -> np.ndarray:
    """Vector so do am thanh (tuong doi so voi muc trung binh tep) cua mot tin hieu mono 16 kHz. Ham thuan."""
    import torch
    x = np.asarray(x, np.float32)
    if len(x) < SR:
        x = np.pad(x, (0, SR - len(x)))
    P = pho(x, thiet_bi)
    db = 10 * torch.log10(P + EPS)
    bien = np.unique(np.round(np.geomspace(2, N_FFT // 2 + 1, N_BANG + 1)).astype(int))
    B = torch.stack([10 * torch.log10(P[:, a:b].mean(1) + EPS) for a, b in zip(bien[:-1], bien[1:])], 1)          # (khung, bang)
    e = 10 * torch.log10(P.mean(1) + EPS)
    thu_tu = torch.argsort(e)
    lang_ = thu_tu[:max(5, int(LANG_TI * len(e)))]
    tb = e.mean()
    q = torch.quantile(e, torch.tensor([0.01, 0.05, 0.2, 0.5, 0.8, 0.99], device=e.device)) - tb
    nen = B[lang_]
    phang = lambda Z: (torch.log(Z + EPS).mean(1) - torch.log(Z.mean(1) + EPS))                                    # noqa: E731
    n = int(DOAN_S * SR / HOP)
    k = max(1, len(e) // n)
    san = torch.stack([torch.quantile(B[i * n:(i + 1) * n], 0.1, dim=0) for i in range(k)])                        # nen tung doan 1 s
    nhay = (san[1:] - san[:-1]).abs().mean(1) if k > 1 else torch.zeros(1, device=e.device)
    thong_luong = (db[1:] - db[:-1]).abs().mean(1)
    tren = torch.quantile(db, 0.95, dim=0)                                                                         # pho bien tren
    bac = tren.unfold(0, BUOC_HZ, 1).mean(1)
    bac = (bac[:-BUOC_HZ] - bac[BUOC_HZ:])[len(tren) // 4:]                                                        # bac tut tren 2 kHz: vet cat cua codec
    so = torch.cat([q, nen.mean(0) - tb, nen.std(0), B.mean(0) - tb, san.std(0) if k > 1 else torch.zeros_like(B[0])])
    don = [float(phang(P[lang_]).mean()), float(phang(P[lang_]).std()), float(phang(P).mean()), float(nhay.max()), float(nhay.median()),
           float(torch.quantile(thong_luong, 0.999) - thong_luong.median()), float(thong_luong[lang_[lang_ < len(thong_luong)]].mean()),
           float(bac.max()), float(bac.argmax()) / len(bac), float((tren[-2 * BUOC_HZ:]).mean() - tb),
           float((db < tb - 70).float().mean()), float((db[lang_] < tb - 70).float().mean()), float((e > 10 * np.log10(EPS) + 1).float().mean())]
    return np.nan_to_num(np.concatenate([so.cpu().numpy(), don]).astype(np.float32))


def duong_am(cac_bo: set[str]) -> dict[str, str]:
    """{id: duong dan} cua moi tep CO am thanh tren dia."""
    from v6 import common as C
    out = {}
    for bo in cac_bo:
        with open(os.path.join(BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8") as fh:
            out.update({e["id"]: C.abs_wav(e["wav"]) for e in json.load(fh)})
    return {i: p for i, p in out.items() if os.path.exists(p)}


def trich(teps: list, duong: dict[str, str]) -> np.ndarray:
    import soundfile as sf
    import torch
    ids = [t.id for t in teps]
    if os.path.exists(CACHE):
        z = np.load(CACHE)
        z = {**z, "pb": z["pb"] if "pb" in z.files else ""}
        co = {str(i): v for i, v in zip(z["ids"], z["X"])}
        if str(z["pb"]) == PHIEN_BAN and set(ids) <= set(co):
            return np.stack([co[i] for i in ids])
    if not torch.cuda.is_available():
        raise SystemExit("khong thay GPU: dat PYTHONPATH=.cache/gpu_lib")
    X, t0 = [], time.time()
    for n, t in enumerate(teps, 1):
        x, sr = sf.read(duong[t.id], dtype="float32", always_2d=True)
        if sr != SR:
            raise ValueError(f"{t.id}: {sr} Hz")
        X.append(dac_trung(x[:, 0], "cuda"))
        if n % 1000 == 0:
            print(f"  {n}/{len(teps)} · {(time.time() - t0) / n:.3f} s/tep", flush=True)
    np.savez(CACHE + ".tmp.npz", ids=np.array(ids), X=np.stack(X), pb=PHIEN_BAN)
    os.replace(CACHE + ".tmp.npz", CACHE)
    return np.stack(X)


def oof_ngoai(X: np.ndarray, ng: CV.Ngoai) -> np.ndarray:
    """Logit tren ngoai doi; fold k hoc tren bo cu fold != k."""
    s = np.zeros(len(X), np.float32)
    for k in range(5):
        a, b = ~ng.moi & (ng.fold != k), ng.fold == k
        w = HC.trong_so(ng.y[a], ng.lang[a])
        s[b] = np.mean([HC.hoc_du_doan(X[a], ng.y[a], w, X[b], X.shape[1], CV.KIEU, sd) for sd in HC.SEEDS], 0)
    return s


def bat_o(y: np.ndarray, s: np.ndarray, muc: float = MUC) -> float:
    """Ti le sua vuot phan vi 1 - muc cua tep that (tren chinh tap do). Ham thuan."""
    return float((s[y == 1] > np.quantile(s[y == 0], 1 - muc)).mean())


def hieu(y, nhom, a, b, ham) -> tuple[float, float, float]:
    """ham(a) - ham(b), khoang 95 % lay mau lai theo nhom kenh."""
    g = defaultdict(list)
    for i, n in enumerate(nhom):
        g[n].append(i)
    keys, rng, bs = sorted(g), random.Random(0), []
    for _ in range(N_BOOT):
        ix = np.array([i for _ in keys for i in g[keys[rng.randrange(len(keys))]]])
        if len(set(y[ix])) == 2:
            bs.append(ham(y[ix], a[ix]) - ham(y[ix], b[ix]))
    return ham(y, a) - ham(y, b), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def chay() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    import giu_rieng as GR
    MP.TAGS = {**MP.TAGS, CV.TAG_EN: ("p2x_caoen",), CV.TAG_SUA: ("p2x_caoensua",)}
    teps = [t for t in MP.nap_cao()[0] if t.bo in CV.BO_CU + CV.BO_MOI]
    duong = duong_am({t.bo for t in teps})
    ng = CV.nap_ngoai([t for t in teps if t.id in duong], GR.la_giu_rieng)
    A = trich(ng.teps, duong)
    S = {"điểm kênh": oof_ngoai(ng.X, ng), "số đo âm thanh": oof_ngoai(A, ng), "cả hai": oof_ngoai(np.concatenate([ng.X, A], 1), ng)}
    tap = {"47 nhóm en mới": ng.moi & (ng.lang == "en"), "cào cũ vi (ngoài fold)": ~ng.moi & (ng.lang == "vi"), "cào cũ en (ngoài fold)": ~ng.moi & (ng.lang == "en")}
    nhom = np.array([t.nhom for t in ng.teps])
    auc = lambda y, s: HC.auc(y, s)                                                                                 # noqa: E731
    f3 = lambda v: CV.phay(f"{v:.3f}")                                                                              # noqa: E731
    L = ["# Số đo âm thanh mới cho cổng 01 — THĂM DÒ", "",
         "Sinh bởi `lanes/P2/he_de_nghi/am_hoc.py`. Ba biến thể cùng mạng, cùng dữ liệu học (chỉ bộ cào cũ, fold khác; không có âm thanh natvi / naten), "
         f"chỉ khác đầu vào: 28 đặc trưng điểm kênh, {A.shape[1]} số đo âm thanh, hoặc cả hai.",
         "Bản sửa của tập học và của 47 nhóm làm bằng cùng bộ công cụ P2, nên số tuyệt đối lạc quan với công cụ lạ.", "Cột «bắt ở 5 % báo nhầm» đặt ngưỡng trên chính tệp thật của tập đo, chỉ dùng để so ba biến thể. Biến thể «điểm kênh» ở đây yếu hơn cổng v1 thật vì không học tập tự nhiên.",
         "Bản đầu của các số đo bị khoảng lặng số kéo lệch và đo sai vết codec; đây là lượt chạy sau khi sửa theo soát mã (không chỉnh theo kết quả).", "",
         "| Tập đo | Tệp thật / sửa | " + " | ".join(f"AUC {k}" for k in S) + " | " + " | ".join(f"Bắt ở 5 % báo nhầm: {k}" for k in S) + " |", "|---|---|" + "---|" * 6]
    for ten, m in tap.items():
        y = ng.y[m]
        L.append(f"| {ten} | {int((y == 0).sum())} / {int(y.sum())} | " + " | ".join(f3(auc(y, s[m])) for s in S.values()) + " | " + " | ".join(CV.phay(f"{100 * bat_o(y, s[m]):.1f} %") for s in S.values()) + " |")
    L += ["", "Hiệu «cả hai» − «điểm kênh» (khoảng 95 % theo nhóm kênh):", "", "| Tập đo | AUC | Bắt ở 5 % báo nhầm (điểm %) |", "|---|---|---|"]
    for ten, m in tap.items():
        a, b = (hieu(ng.y[m], nhom[m], S["cả hai"][m], S["điểm kênh"][m], h) for h in (auc, bat_o))
        L.append(CV.phay(f"| {ten} | {a[0]:+.3f} ({a[1]:+.3f} … {a[2]:+.3f}) | {100 * b[0]:+.1f} ({100 * b[1]:+.1f} … {100 * b[2]:+.1f}) |"))
    from bat_sua_en import LOAI
    m = tap["47 nhóm en mới"]
    loai = np.array([t.kind for t in ng.teps])
    L += ["", "AUC theo loại sửa trên 47 nhóm mới (so với toàn bộ tệp thật của tập):", "", "| Loại | " + " | ".join(S) + " |", "|---|" + "---|" * len(S)]
    for k in LOAI:
        c = m & ((ng.y == 0) | (loai == k))
        L.append(f"| {k} ({int((ng.y[c] == 1).sum())}) | " + " | ".join(f3(auc(ng.y[c], s[c])) for s in S.values()) + " |")
    with open(OUT_MD, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L + [""]))
    print("\n".join(L))


def selftest() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.01, 4 * SR).astype(np.float32)
    a = dac_trung(x)
    assert np.isfinite(a).all() and a.shape == dac_trung(np.zeros(100)).shape
    b = x.copy()
    b[2 * SR:] *= 0.05
    assert dac_trung(b)[NHAY] > a[NHAY] + 5                                       # nhay nen lon nhat tang khi nua sau nho han
    assert bat_o(np.array([0] * 20 + [1] * 4), np.array(list(range(20)) + [0, 30, 30, 30.0])) == 0.75
    y = np.array([0, 1] * 20)
    assert hieu(y, np.arange(40) // 4, y.astype(float), y.astype(float), HC.auc) == (0.0, 0.0, 0.0)
    print("am_hoc selftest dat")


if __name__ == "__main__":
    selftest() if sys.argv[1:] == ["selftest"] else chay()
