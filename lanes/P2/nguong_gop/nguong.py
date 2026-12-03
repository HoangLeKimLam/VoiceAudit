# -*- coding: utf-8 -*-
"""Ham thuan cho phep thu «nguong gop» (P0 cau 2, 01/12): dat nguong 6 kenh (ghep, xoa, khu on doan, doi giong doan, khu on ca tep,
doi giong ca tep) tren quan the tep that TU NHIEN + tep that NGOAI DOI (cao), cung luat phan vi, fold khac.

  chuan_hoa_do_dai : diem lon nhat cua tep that cao -> diem tuong duong o do dai tham chieu (nghich dao lencal.adjust), de gop vao quan the
                     dat nguong ma san pham van ap lencal len nguong luc giai ma (s >= adjust(t, dur) <=> chuan_hoa(s, dur) >= t).
  giai_ma          : nhu Product.decode (pipeline.py) nhung diem dau ca tep lay tu scores.npz (khong chay lai XLS-R).
  nhan_kenh        : ticket.to_ticket_rows_full + channel_label (luat ho so: cat mep, chong lan, <= 2 dong / khuc, xac suat ca tep >= 0,6 /
                     vung xam 0,4-0,6 khi hp co gia tri; hp None = luat diem tho >= nguong).
Kiem: python lanes/P2/nguong_gop/nguong.py selftest"""
from __future__ import annotations

import math
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, BASE)
import numpy as np  # noqa: E402

DT = 0.02
KHOA = {"ghep": "b0", "xoa": "b1", "den": "r0", "voi": "r1", "nen": "h0", "giong": "h1"}       # kenh -> khoa cua Ctx9.th
NGAN = {"ghep": "f03", "xoa": "f03", "den": "freg", "voi": "freg", "nen": "fh", "giong": "fh"}  # kenh -> ten ngan sach
DOAN = ("ghep", "xoa", "den", "voi")
DAU = ("nen", "giong")
VUNG = (("den", 0, "02_nen_cuc_bo"), ("voi", 1, "02_giong_cuc_bo"), ("spl", 2, "03_ghep_giong_that"), ("ttsr", 3, "03_chen_giong_may"))
DAU_L2 = (("nen", "02_nen_toan_cuc"), ("giong", "02_giong_toan_cuc"), ("ttsf", "03_chen_giong_may"))
EPS = 1e-6


def logit(p: float) -> float:
    p = min(max(float(p), EPS), 1 - EPS)
    return math.log(p / (1 - p))


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def chuan_hoa_do_dai(s: float, kenh: str, dur: float, prm: dict | None, d_ref: float, hai_chieu: bool) -> float:
    """Diem s cua tep dai dur -> t sao cho lencal.adjust({kenh: t}, dur)[kenh] == s (nghich dao, chia doi tren thang logit).
    Kenh khong dieu chinh (dau ca tep, khong co sigma) hoac dur khong lam doi nguong -> giu nguyen s."""
    from v6.product import lencal as LC
    if kenh not in LC.SEG_CH or prm is None or dur is None or dur <= 0 or dur == d_ref or (dur < d_ref and not hai_chieu):
        return float(s)
    sig = prm.get("sigma") if isinstance(prm, dict) else prm
    if not sig or sig <= 0:
        return float(s)
    r, dich = dur / d_ref, logit(s)
    lo, hi = -40.0, 40.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if LC.shift_logit(mid, r, prm) < dich:
            lo = mid
        else:
            hi = mid
    return sigmoid((lo + hi) / 2)


def theo_do_dai(T: dict, lang: str, fold: int, dur: float, cal: dict | None) -> dict:
    """Nguong da dieu chinh theo do dai nhu Product.len_thr (khong co bo hieu chinh -> giu nguyen)."""
    if cal is None:
        return dict(T)
    from v6.product import lencal as LC
    if dur == cal["d_ref"] or (dur < cal["d_ref"] and not cal.get("two_sided")):
        return dict(T)
    return LC.adjust(T, float(dur), LC.sigma_for(cal, lang, None if fold is None or fold < 0 else int(fold)), cal["d_ref"], bool(cal.get("two_sided")))


def LC_sigma(cal: dict, lang: str, fold: int | None) -> dict:
    """{kenh: {sigma, xi, u}} cua lencal cho (ngon ngu, fold) nhu Product.len_thr (fold < 0 / None -> 'all')."""
    from v6.product import lencal as LC
    return LC.sigma_for(cal, lang, None if fold is None or fold < 0 else int(fold))


def giai_ma(pb: np.ndarray, pr: np.ndarray, head: dict, T: dict) -> list:
    """Dong cua mot kenh, dung thu tu cua Product.decode (params F: khong typed / snap)."""
    from v6.boundary import detect as D
    from v6.boundary import fusion as F
    from v6.boundary.rowmerge import merge
    rows = D.decode_file(pb, (T["ghep"], T["xoa"]), len(pb) * DT)
    for r in rows:
        r.update(kind="segment", nm=r["margin"] + (T["ghep"] if r["via"] == "ranh_gioi_ghep" else T["xoa"]))
    use = [(k, c, lv) for k, c, lv in VUNG if k in T and 2 + c < pr.shape[1]]
    regs = F.decode_regions([pr[:, 2 + c] for _, c, _ in use], [T[k] for k, _, _ in use], tuple(lv for _, _, lv in use)) if use else []
    rows = merge(rows, regs)
    for key, level in DAU_L2:
        if key in head and key in T and head[key] >= T[key]:
            rows = merge(rows, [{"level2": level, "kind": "global", "p": head[key], "nm": head[key] - T[key]}])
    rows, _ = F.cap_rows(rows)
    return rows


def nhan_kenh(rows: list, dur: float, pb: np.ndarray, pr: np.ndarray, head: dict, T: dict, hp: dict | None) -> tuple[str, list]:
    """(nhan kenh theo luat ho so, cap 2 cua cac dong giu lai)."""
    from v6.product import ticket as TK
    det = {"T": T, "head": head, "pb": pb, "pr": pr}
    tr = TK.to_ticket_rows_full(rows, dur, det, hp)
    return TK.channel_label(tr["rows"], tr["grey"]), [r["level2"] for r in tr["rows"]]


def nhan_tep(nhan_cac_kenh: list[str]) -> str:
    """03 > 02 > 04 > 01 (nhu ticket.file_label)."""
    return next((x for x in ("03", "02", "04") if x in nhan_cac_kenh), "01")


def xac_suat_dau(calib: dict | None, head: dict, lang: str) -> dict | None:
    """Nhu Product.head_probs: khoa khong co / khong tin cay -> None."""
    if calib is None:
        return None
    from v6.product import calib as CB
    out = {}
    for k, v in head.items():
        try:
            out[k] = None if CB.issue_of(calib, k, lang) else CB.apply(calib, k, v, lang=lang)
        except KeyError:
            out[k] = None
    return out


def phan_vi(gia_tri: list[float], q: float) -> float:
    return float(np.quantile(np.asarray(gia_tri, float), 1 - q))


def selftest() -> None:
    from v6.product import lencal as LC
    for prm in ({"sigma": 0.8, "xi": 0.0, "u": 1.0}, {"sigma": 0.6, "xi": 0.15, "u": 0.5}):
        for dur in (3.0, 25.0, 300.0):
            t = 0.83
            s = LC.adjust({"den": t}, dur, {"den": prm}, 10.0, True)["den"]
            assert abs(chuan_hoa_do_dai(s, "den", dur, prm, 10.0, True) - t) < 1e-6, (prm, dur)
    assert chuan_hoa_do_dai(0.7, "nen", 300.0, {"sigma": 1.0}, 10.0, True) == 0.7              # dau ca tep khong dieu chinh
    assert chuan_hoa_do_dai(0.7, "den", 5.0, {"sigma": 1.0}, 10.0, False) == 0.7               # mot chieu: tep ngan giu nguyen
    assert nhan_tep(["01", "04"]) == "04" and nhan_tep(["04", "02"]) == "02" and nhan_tep(["02", "03"]) == "03" and nhan_tep(["01"]) == "01"
    assert abs(phan_vi([0, 1, 2, 3, 4], 0.25) - 3.0) < 1e-9
    pb = np.zeros((500, 6), np.float32)
    pr = np.zeros((500, 6), np.float32)
    T = {"ghep": 0.9, "xoa": 0.9, "den": 0.5, "voi": 0.5, "nen": 0.8, "giong": 0.8}
    assert giai_ma(pb, pr, {"nen": 0.1, "giong": 0.1}, T) == []
    rows = giai_ma(pb, pr, {"nen": 0.95, "giong": 0.1}, T)
    assert [r["level2"] for r in rows] == ["02_nen_toan_cuc"]
    lab, l2 = nhan_kenh(rows, 10.0, pb, pr, {"nen": 0.95, "giong": 0.1}, T, None)
    assert lab == "02" and l2 == ["02_nen_toan_cuc"]
    lab, _ = nhan_kenh(rows, 10.0, pb, pr, {"nen": 0.95, "giong": 0.1}, T, {"nen": 0.5, "giong": 0.1})     # xac suat 0,5 -> vung xam
    assert lab == "04"
    pr2 = pr.copy()
    pr2[200:300, 2] = 0.99
    assert "02_nen_cuc_bo" in [r["level2"] for r in giai_ma(pb, pr2, {"nen": 0.1, "giong": 0.1}, T)]
    print("nguong selftest dat")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        selftest()
