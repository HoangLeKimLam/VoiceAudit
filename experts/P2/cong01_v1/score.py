# -*- coding: utf-8 -*-
"""Cong 01 ban 1 (P2) — xac suat ca tep «co dau vet sua» (02 / 03) tu diem kenh va dau ca tep cua san pham.

Chi can numpy (khong torch, khong mang); chay CPU. Trong so hoc tren GPU fp32 (lanes/P2/cong01/dong_goi.py).

Dau vao (ctx, khong can wav — cong chi doc diem da co cua san pham):
  * mot kenh am thanh: {"pb": (T, 6), "pr": (T, 6), "head": {"nen", "giong", "ttsf"}}  hoac {"P": (T, 6), "head": ...}
    cot 6 kenh: ghep, xoa | den, voi, spl, ttsr (H3); P = pb[:, :2] noi pr[:, 2:] (giong Ctx9 / scores.npz e2e).
  * nhieu kenh am thanh: {"kenh": [<mot kenh>, ...]} -> lay max tung dac trung (nhu luc hoc).
  * "lang": "vi" | "en" (bat buoc, nguong rieng tung ngon ngu).
  * "fold": 0..4 (tuy chon) = crc32(nguoi / nhom kenh) % 5, dinh tuyen giong san pham; khong co -> trung binh 5 mo hinh fold.
Ra: {"cong01": p, "nguong": t, "qua_cong": p < t}. Luat P0 (cau 8): qua_cong va nhan 02 / 03 -> 01, bo dong; nhan 04 giu nguyen.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "weights", "cong01_c.npz")
NGUONG = os.path.join(HERE, "weights", "nguong.json")
EPS = 1e-4
DT = 0.02
N_KENH = 6
N_DAC_TRUNG = 4 * N_KENH + 1 + 3
NGON_NGU = ("vi", "en")


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, np.float32), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def dac_trung_kenh(P: np.ndarray, hp: np.ndarray) -> np.ndarray:
    """P (T, 6) diem khung, hp (3,) dau ca tep [nen, giong, ttsf] -> (28,). Phai trung lanes/P2/cong01/hoc_cong.py (tests kiem)."""
    k = max(1, int(0.25 / DT))
    srt = np.sort(P, 0)[::-1]
    return np.concatenate([logit(srt[0]), logit(srt[:k].mean(0)), logit(np.median(P, 0)), (P > 0.5).mean(0),
                           [np.log(max(len(P), 1) * DT)], logit(hp)]).astype(np.float32)


def _mot_kenh(c: dict) -> np.ndarray:
    if "P" in c:
        P = np.asarray(c["P"], np.float32)
    else:
        P = np.concatenate([np.asarray(c["pb"], np.float32)[:, :2], np.asarray(c["pr"], np.float32)[:, 2:]], 1)
    if P.ndim != 2 or P.shape[1] != N_KENH or len(P) == 0:
        raise ValueError(f"diem khung phai co dang (T>0, {N_KENH}), nhan {P.shape}")
    h = c["head"]
    hp = np.array([h["nen"], h["giong"], h.get("ttsf", 0.0)], np.float32)
    if not (np.isfinite(P).all() and np.isfinite(hp).all()):
        raise ValueError("diem khung / dau ca tep co NaN hoac vo cuc")
    return dac_trung_kenh(P, hp)


def dac_trung(ctx: dict) -> np.ndarray:
    """ctx -> vector (28,); nhieu kenh am thanh -> max tung dac trung. Thieu truong -> ValueError."""
    kenh = ctx["kenh"] if "kenh" in ctx else [ctx]
    if not kenh:
        raise ValueError("ctx['kenh'] rong")
    try:
        return np.max(np.stack([_mot_kenh(c) for c in kenh]), 0)
    except KeyError as e:
        raise ValueError(f"ctx thieu truong {e} (can pb + pr hoac P, va head{{nen, giong[, ttsf]}})") from e


def chuan_ngon_ngu(lang) -> str:
    """'vi' / 'VI' / 'vi-VN' -> 'vi'. Ham thuan."""
    return str(lang).strip().lower()[:2]


def _gelu(x: np.ndarray) -> np.ndarray:
    try:
        from scipy.special import erf
    except ImportError:                                                     # scipy khong bat buoc
        erf = np.vectorize(math.erf, otypes=[np.float64])
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


class Cong01:
    """Nap trong so mot lan. W[(fold, seed)] = (mu, sd, W1, b1, W2, b2); mang: Linear(28, 64) -> GELU -> Linear(64, 1)."""

    def __init__(self, weights: str = WEIGHTS, nguong: str | None = NGUONG):
        """nguong=None: chi nap trong so (dung khi dong goi, truoc khi co nguong.json); score() khi do bao loi."""
        z = np.load(weights)
        self.folds = sorted({int(k.split("_")[0][1:]) for k in z.files})
        self.seeds = sorted({int(k.split("_")[1][1:]) for k in z.files})
        self.W = {(f, s): tuple(z[f"f{f}_s{s}_{n}"].astype(np.float64) for n in ("mu", "sd", "W1", "b1", "W2", "b2"))
                  for f in self.folds for s in self.seeds}
        self.nguong = {}
        if nguong is not None:
            with open(nguong, encoding="utf-8") as fh:
                self.nguong = json.load(fh)                                 # {"vi": {"0": t, ..., "tat_ca": t}, "en": {...}}

    def logit_fold(self, X: np.ndarray, fold: int) -> np.ndarray:
        """X (N, 28) -> logit trung binh cac hat giong cua mo hinh fold `fold` (hoc tren fold != fold)."""
        out = []
        for s in self.seeds:
            mu, sd, W1, b1, W2, b2 = self.W[(fold, s)]
            h = _gelu(((np.asarray(X, np.float64) - mu) / sd) @ W1.T + b1)
            out.append((h @ W2.T + b2)[:, 0])
        return np.mean(out, 0)

    def xac_suat(self, X: np.ndarray, fold: int | None) -> np.ndarray:
        if fold is None:
            lg = np.mean([self.logit_fold(X, f) for f in self.folds], 0)
        else:
            if fold not in self.folds:
                raise ValueError(f"fold {fold} khong co trong {self.folds}")
            lg = self.logit_fold(X, fold)
        return 1.0 / (1.0 + np.exp(-lg))

    def nguong_cua(self, lang: str, fold: int | None) -> float:
        if lang not in self.nguong:
            raise ValueError(f"lang phai la mot trong {sorted(self.nguong)}, nhan {lang!r}")
        khoa = "tat_ca" if fold is None else str(fold)
        if khoa not in self.nguong[lang]:
            raise ValueError(f"fold phai la mot trong {self.folds} hoac None, nhan {fold!r}")
        return float(self.nguong[lang][khoa])

    def score(self, ctx: dict) -> dict:
        """fold: nen luon dua (dinh tuyen nhu san pham). fold=None: trung binh 5 mo hinh + nguong 'tat_ca' — xap xi,
        ti le tep that bi bao khong con dung 10 % (xem card.json 'nguong_khong_fold')."""
        if "lang" not in ctx:
            raise ValueError("ctx thieu 'lang'")
        fold = ctx.get("fold")
        fold = None if fold is None else int(fold)
        t = self.nguong_cua(chuan_ngon_ngu(ctx["lang"]), fold)
        p = float(self.xac_suat(dac_trung(ctx)[None], fold)[0])
        return {"cong01": p, "nguong": t, "qua_cong": p < t}


_MAC_DINH: Cong01 | None = None


def score(wav, ctx: dict) -> dict:
    """Giao dien goi chuyen gia (CHUNG §4): (wav, ctx) -> {dau: p}. wav khong dung (co the None)."""
    global _MAC_DINH
    if _MAC_DINH is None:
        _MAC_DINH = Cong01()
    return _MAC_DINH.score(ctx)
