# -*- coding: utf-8 -*-
"""m04_xoa_dulieu (11/11): ham dung chung cho FT-4v pilot «buoc 0 + B» (lanes/P4/nghien_cuu_1111/m04_xoa_dulieu.md §6).
  - lang_run: khoang lang (nguong_lang cua e2_sua_thuoc, khung 10 ms) chua thoi diem t, hoac None neu t nam trong loi.
  - o_yeu: tep natvi / naten co moi xoa thuoc O YEU (fade >= 20 ms | muc ky | moi trong lang) -> lap x3 trong tap hoc (buoc 0).
  - an_nhan: B — gan -1 (ignore) cho khung nen (y == 0) cua khoang lang chua moi xoa, ngoai +-60 ms (POS_R).
  python experts/P4/n1111/m04_xoa_dulieu/m04lib.py   -> selftest"""
import numpy as np

SR, DT, POS_R = 16000, 0.02, 0.06


def db10(x: np.ndarray) -> np.ndarray:
    h = SR // 100
    f = x[:len(x) // h * h].reshape(-1, h)
    return 10 * np.log10(np.mean(f.astype(np.float64) ** 2, 1) + 1e-12)


def nguong_lang(e: np.ndarray) -> float:                       # = e2_sua_thuoc.nguong_lang
    p5, p95 = np.percentile(e, 5), np.percentile(e, 95)
    return float(p5 + max(6.0, 0.35 * (p95 - p5)))


def lang_run(e: np.ndarray, thr: float, t: float):
    j = int(t * 100)
    if not 0 <= j < len(e) or e[j] >= thr:
        return None
    a = b = j
    while a > 0 and e[a - 1] < thr:
        a -= 1
    while b < len(e) - 1 and e[b + 1] < thr:
        b += 1
    return a / 100, (b + 1) / 100


def xoa_edits(meta: dict) -> list:
    return [e for e in meta.get("edits", []) if e.get("sub") == "cat_bo" and e.get("joint") is not None]


def phan_tich(x: np.ndarray, meta: dict, kind: str) -> tuple[bool, list]:
    """(o_yeu, [khoang lang (a, b, joint) cua cac moi xoa nam trong lang])."""
    e = db10(x); thr = nguong_lang(e)
    yeu, runs = "_ky" in kind, []
    for ed in xoa_edits(meta):
        r = lang_run(e, thr, float(ed["joint"]))
        if (ed.get("fade_ms") or 0) >= 20 or r is not None:
            yeu = True
        if r is not None:
            runs.append((r[0], r[1], float(ed["joint"])))
    return yeu, runs


def an_nhan(y: np.ndarray, runs: list) -> int:
    """sua y tai cho; tra so khung da gan -1."""
    t = (np.arange(len(y)) + 0.5) * DT
    n = 0
    for a, b, j in runs:
        m = (t >= a) & (t <= b) & (np.abs(t - j) > POS_R) & (y == 0)
        y[m] = -1; n += int(m.sum())
    return n


def selftest() -> None:
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(3 * SR) * 0.3).astype(np.float32)
    x[SR:SR + SR // 2] *= 0.001                                    # lang 1,0-1,5 s
    meta = {"edits": [{"sub": "cat_bo", "joint": 1.2, "fade_ms": 0}]}
    yeu, runs = phan_tich(x, meta, "xoa_loi")
    assert yeu and len(runs) == 1 and abs(runs[0][0] - 1.0) < 0.02 and abs(runs[0][1] - 1.5) < 0.02, runs
    y = np.zeros(150, np.int8); y[np.abs((np.arange(150) + 0.5) * DT - 1.2) <= POS_R] = 2
    n = an_nhan(y, runs)
    assert n > 15 and (y == 2).sum() == 6 and y[int(1.2 / DT)] == 2 and y[int(0.9 / DT)] == 0 and y[int(1.4 / DT)] == -1
    yeu2, runs2 = phan_tich(x, {"edits": [{"sub": "cat_bo", "joint": 2.2, "fade_ms": 5}]}, "xoa_loi")
    assert not yeu2 and not runs2                                  # moi trong loi, fade 5, khong ky -> khong yeu
    assert phan_tich(x, {"edits": [{"sub": "cat_bo", "joint": 2.2, "fade_ms": 20}]}, "xoa_loi")[0]
    assert phan_tich(x, {"edits": [{"sub": "cat_bo", "joint": 2.2, "fade_ms": 0}]}, "xoa_loi_ky")[0]
    print("m04lib selftest dat")


if __name__ == "__main__":
    selftest()
