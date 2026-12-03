# -*- coding: utf-8 -*-
"""Dau hieu cho ho so (K9, P1) cua cong 01: moi dau hieu co so do + phan vi so voi tep that cung ngon ngu.

Kho that: weights/kho_that.json = phan vi 0..100 tren tep that tu nhien natvi / naten goc (khong K1 04), diem OOF.
Dung: signs(ctx) hoac signs(ctx, score_out) voi ctx nhu score.py.
"""
from __future__ import annotations

import importlib.util
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KHO = os.path.join(HERE, "weights", "kho_that.json")
TEN_KENH = ("ghep", "xoa", "den", "voi", "spl", "ttsr")
COT_MAX, COT_TI_LE = 0, 18                      # vi tri trong vector 28 chieu cua score.dac_trung_kenh

_CACHE: dict = {}


def _score_mod():
    """Nap score.py CUA GOI NAY theo duong dan (khong dung ten 'score' chung voi goi chuyen gia khac)."""
    if "score" not in _CACHE:
        spec = importlib.util.spec_from_file_location("p2_cong01_v1_score", os.path.join(HERE, "score.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _CACHE["score"] = mod
    return _CACHE["score"]


def _kho() -> dict:
    if "kho" not in _CACHE:
        with open(KHO, encoding="utf-8") as fh:
            _CACHE["kho"] = json.load(fh)
    return _CACHE["kho"]


def phan_vi(gia_tri: float, moc: list[float], muc: list[float]) -> float:
    """Phan vi (0..100) cua gia_tri trong phan bo cho boi cac moc phan vi (muc[j] ung moc[j]). Ham thuan.
    Gia tri trung voi nhieu moc (phan bo co khoi lon, vd ti le khung = 0) -> hang giua cua cac moc trung;
    giua hai moc khac nhau -> noi suy tuyen tinh."""
    xp = np.maximum.accumulate(np.asarray(moc, np.float64))
    fp = np.asarray(muc, np.float64)
    lo, hi = np.searchsorted(xp, gia_tri, "left"), np.searchsorted(xp, gia_tri, "right")
    if hi - lo >= 2:
        return float((fp[lo] + fp[hi - 1]) / 2)
    return float(np.interp(gia_tri, xp, fp))


def signs(ctx: dict, score_out: dict | None = None) -> list[dict]:
    SC = _score_mod()
    kho = _kho()
    lg = SC.chuan_ngon_ngu(ctx.get("lang", ""))
    if lg not in kho:
        raise ValueError(f"lang phai la vi / en, nhan {ctx.get('lang')!r}")
    K, muc = kho[lg], kho["muc"]
    out = score_out or SC.score(None, ctx)
    x = SC.dac_trung(ctx)
    p_max = 1.0 / (1.0 + np.exp(-x[COT_MAX:COT_MAX + 6]))
    pv_max = np.array([phan_vi(float(x[COT_MAX + c]), K[f"max_{k}"], muc) for c, k in enumerate(TEN_KENH)])
    c = int(np.lexsort((x[COT_MAX:COT_MAX + 6], pv_max))[-1])       # phan vi cao nhat; hoa thi diem tho cao nhat
    ti_le = float(x[COT_TI_LE + c])
    return [
        {"ma": "cong01_diem", "mo_ta": "xac suat ca tep co dau vet sua (cong 01)", "gia_tri": round(out["cong01"], 4),
         "nguong": round(out["nguong"], 4), "phan_vi_tep_that": round(phan_vi(out["cong01"], K["cong01"], muc), 1)},
        {"ma": "cong01_kenh_noi_nhat", "mo_ta": f"diem khung cao nhat cua kenh {TEN_KENH[c]} (kenh bat thuong nhat so voi tep that)",
         "kenh": TEN_KENH[c], "gia_tri": round(float(p_max[c]), 4), "phan_vi_tep_that": round(float(pv_max[c]), 1)},
        {"ma": "cong01_ti_le_khung", "mo_ta": f"ti le khung > 0,5 cua kenh {TEN_KENH[c]}", "kenh": TEN_KENH[c],
         "gia_tri": round(ti_le, 4), "phan_vi_tep_that": round(phan_vi(ti_le, K[f"ti_le_khung_{TEN_KENH[c]}"], muc), 1)},
    ]
