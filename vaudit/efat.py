# -*- coding: utf-8 -*-
"""K1 · hàng 16 «Loại âm thanh» (nhạc / hát → 04) và hàng 17 «Kiểu nói» (hát / la hét → cảnh báo) bằng EfficientAT mn10_as (AudioSet,
MIT, Florian Schmid, github.com/fschmid56/EfficientAT @a425fdc) đóng băng + hồi quy logistic (NHAT_KY_P1 2.131–2.133, thư P0 03/12).
  - Mạng: TorchScript (experts/P1/coverage/xuat_efat_ts.py), không cần torchvision / mã EfficientAT lúc chạy.
  - Mel: chép phần eval của models/preprocess.py (AugmentMelSTFT, MIT) — chỉ torch + torchaudio.
  - Cửa sổ 10 s ở 32 kHz, tối đa 6, rải đều PHỦ hết tệp (⌈n / w⌉; loai16_efat._cua_so sau sửa 2.131).
  - Hàng 16 (L16m): trung bình theo cửa sổ của P(lớp) từ LR 4 lớp loi / doc / hat / nhac; P(hat) + P(nhac) > t → 04.
  - Hàng 17: LR nhị phân (chuẩn hoá + logistic) trên trung bình đặc trưng 960 chiều theo cửa sổ; điểm > t_lr → cảnh báo.
Tệp mô hình: <BASE>/.tmp_research/models/efficientat-mn10_as-ts/{mn10_as.ts.pt, loai16_lr.npz, kieunoi17_lr.npz}. Tắt bằng VA_K1_EFAT=0.
"""
from __future__ import annotations

import os

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.join(BASE, ".tmp_research", "models", "efficientat-mn10_as-ts")
FILES = ("mn10_as.ts.pt", "loai16_lr.npz", "kieunoi17_lr.npz")
SR, SR_NET, WIN_S, MAX_WIN = 16000, 32000, 10.0, 6
_C: dict = {}


def available() -> bool:
    return os.environ.get("VA_K1_EFAT", "1") != "0" and all(os.path.exists(os.path.join(DIR, f)) for f in FILES)


def _nap():
    if "m" not in _C:                                     # nạp đủ rồi mới gán một lần: nạp hỏng giữa chừng không để _C dở dang
        import torch
        import torchaudio
        mb, _ = torchaudio.compliance.kaldi.get_mel_banks(128, 1024, SR_NET, 0.0, SR_NET // 2 - 1000, vtln_low=100.0, vtln_high=-500.0,
                                                          vtln_warp_factor=1.0)
        _C.update({"mel": (torch.nn.functional.pad(mb, (0, 1)), torch.hann_window(800, periodic=False)),
                   "l16": dict(np.load(os.path.join(DIR, FILES[1]))), "k17": dict(np.load(os.path.join(DIR, FILES[2]))),
                   "m": torch.jit.load(os.path.join(DIR, FILES[0]), map_location="cpu").eval()})
    return _C


def mel(x32: np.ndarray):
    """(1, 1, 128, T) như AugmentMelSTFT.eval() của EfficientAT (n_fft 1024, cửa sổ 800, bước 320, fmin 0, fmax 15 kHz)."""
    import torch
    mb, win = _nap()["mel"]
    x = torch.nn.functional.conv1d(torch.from_numpy(np.asarray(x32, np.float32))[None, None], torch.tensor([[[-0.97, 1.0]]])).squeeze(1)
    s = torch.view_as_real(torch.stft(x, 1024, hop_length=320, win_length=800, center=True, normalized=False, window=win, return_complex=True))
    return ((torch.matmul(mb, (s ** 2).sum(-1)) + 1e-5).log() + 4.5).div(5.0).unsqueeze(0)


def cua_so(n: int, sr: int, k: int = MAX_WIN) -> list:
    w = int(WIN_S * sr)
    if n <= w:
        return [0]
    return sorted({int(s) for s in np.linspace(0, n - w, min(k, -(-n // w)))})


def dac_trung(y16: np.ndarray) -> np.ndarray:
    """(số cửa sổ, 960) đặc trưng EfficientAT của tín hiệu mono 16 kHz (nâng lên 32 kHz như lúc train)."""
    import soxr
    import torch
    c = _nap()
    x = soxr.resample(np.nan_to_num(np.asarray(y16, np.float32), nan=0.0, posinf=0.0, neginf=0.0), SR, SR_NET).astype(np.float32)
    w = int(WIN_S * SR_NET)
    with torch.no_grad():
        return np.stack([c["m"](mel(x[s:s + w]))[1][0].numpy() for s in cua_so(len(x), SR_NET)])


def diem(F: np.ndarray) -> dict:
    """{p_hat_nhac, p_loai: {lớp: p}, k17} từ đặc trưng theo cửa sổ (hàm thuần, test không cần mô hình)."""
    c = _C if "l16" in _C else _nap()
    a, b = c["l16"], c["k17"]
    z = ((F - a["mu"]) / a["sd"]) @ a["coef"].T + a["b"]
    e = np.exp(z - z.max(1, keepdims=True))
    p = (e / e.sum(1, keepdims=True)).mean(0)
    lop = {str(n): float(v) for n, v in zip(a["lop"], p)}
    zk = float(((F.mean(0) - b["mean"]) / b["scale"]) @ b["coef"] + b["b"])
    return {"p_loai": lop, "p_hat_nhac": lop["hat"] + lop["nhac"], "k17": float(1.0 / (1.0 + np.exp(-zk)))}


def quyet(d: dict, co_ly_do: bool) -> tuple:
    """(measures, warnings, reasons): 04 khi P(hát + nhạc) > t16 và chưa có lý do 04; nếu không 04 thì cảnh báo kiểu nói khi k17 > t17."""
    from .k1 import WARN, reason
    c = _C if "l16" in _C else _nap()
    t16, t17 = float(c["l16"]["t"]), float(c["k17"]["t"])
    M = {"loai16": {k: round(v, 3) for k, v in d["p_loai"].items()}, "kieu_noi_diem": round(d["k17"], 3)}
    if not co_ly_do and d["p_hat_nhac"] > t16:
        return M, [], [reason("khong_phai_loi_noi", f"nhạc / bài hát (EfficientAT: P(hát + nhạc) = {d['p_hat_nhac']:.2f})")]
    if not co_ly_do and d["k17"] > t17:
        return {**M, "kieu_noi_chi_tiet": "hát / la hét (EfficientAT)"}, [WARN["kieu_noi"]], []
    return M, [], []


def assess(y16: np.ndarray, co_ly_do: bool = False) -> tuple:
    return quyet(diem(dac_trung(y16)), co_ly_do)


# ------------------------------------------------------------------ test: python -m vaudit.efat test
def _gia() -> dict:
    """Tham số giả 2 chiều (thay _C khi test hàm thuần): LR 4 lớp hệ số 0 → P đều 0,25; hàng 17 điểm = sigmoid(chiều 0)."""
    z = np.zeros
    return {"l16": {"mu": z(2), "sd": np.ones(2), "coef": z((4, 2)), "b": z(4), "lop": np.array(["loi", "doc", "hat", "nhac"]), "t": 0.65},
            "k17": {"mean": z(2), "scale": np.ones(2), "coef": np.array([1.0, 0.0]), "b": 0.0, "t": 0.1}}


def test_cua_so() -> None:
    assert cua_so(100, 10) == [0] and cua_so(1000, 10, 3) == [0, 450, 900]
    assert cua_so(150, 10) == [0, 50] and cua_so(250, 10) == [0, 75, 150] and len(cua_so(10 ** 6, 10)) == MAX_WIN


def test_diem_quyet() -> None:
    from .k1 import REASON, WARN
    cu = dict(_C)
    try:
        _C.update(_gia())
        d = diem(np.array([[2.0, 5.0], [0.0, -5.0]]))
        assert abs(d["p_hat_nhac"] - 0.5) < 1e-9 and abs(d["k17"] - 1 / (1 + np.exp(-1.0))) < 1e-9, d
        hat = {"p_loai": {"loi": 0.1, "doc": 0.1, "hat": 0.4, "nhac": 0.4}, "p_hat_nhac": 0.8, "k17": 0.9}
        M, W, R = quyet(hat, False)
        assert W == [] and len(R) == 1 and REASON["khong_phai_loi_noi"] in R[0] and M["loai16"]["hat"] == 0.4, (W, R)
        assert quyet(hat, True)[1:] == ([], [])                                    # đã có lý do 04: không thêm gì
        M, W, R = quyet({**hat, "p_hat_nhac": 0.65}, False)                         # đúng ngưỡng: không chặn (> t)
        assert R == [] and W == [WARN["kieu_noi"]] and "hát" in M["kieu_noi_chi_tiet"]
        assert quyet({**hat, "p_hat_nhac": 0.2, "k17": 0.1}, False)[1:] == ([], [])
    finally:
        _C.clear()
        _C.update(cu)


def test_events_gop() -> None:
    """events.assess: bỏ cảnh báo kiểu nói AST, gộp số đo EfficientAT; EfficientAT lỗi → giữ nguyên 04 / cảnh báo của AST + efat_loi."""
    from . import efat as me, events as ev
    from .k1 import REASON, WARN
    nhom = {g: [0.0] for g in ("music", "sing", "whisper", "shout", "tvradio", "synth", "child", "speech")}
    cu = (ev.scores, me.assess, me.available)
    try:
        me.available = lambda: True
        ev.scores = lambda y: {**nhom, "speech": [0.9], "whisper": [0.9]}                 # AST: cảnh báo thì thầm
        me.assess = lambda y, co: ({"loai16": {"hat": 0.1}, "kieu_noi_diem": 0.01}, [], [])
        M, W, R = ev.assess(np.zeros(SR))
        assert W == [] and R == [] and "kieu_noi_chi_tiet" not in M and M["bo_do_16_17"] == "EfficientAT" and "loai16" in M, (M, W)
        ev.scores = lambda y: {**nhom, "music": [0.9]}                                    # AST: 04 nhạc
        me.assess = lambda y, co: (_ for _ in ()).throw(RuntimeError("hỏng"))
        M, W, R = ev.assess(np.zeros(SR))
        assert len(R) == 1 and REASON["khong_phai_loi_noi"] in R[0] and "efat_loi" in M and M["bo_do_16_17"].startswith("AST"), (M, R)
        ev.scores = lambda y: {**nhom, "speech": [0.9], "shout": [0.9]}
        me.available = lambda: False
        M, W, R = ev.assess(np.zeros(SR))
        assert W == [WARN["kieu_noi"]] and M["bo_do_16_17"].startswith("AST"), (M, W)     # thiếu mô hình: AST như cũ
    finally:
        ev.scores, me.assess, me.available = cu


def test_mo_hinh() -> None:
    if not available():
        print("    (bỏ qua: chưa có tệp mô hình trong", DIR, ")")
        return
    assert tuple(mel(np.zeros(SR_NET, np.float32)).shape) == (1, 1, 128, 100)        # tiền nhấn bớt 1 mẫu → 1 + 31999 // 320
    y = 0.05 * np.random.default_rng(0).standard_normal(25 * SR).astype(np.float32)
    F = dac_trung(y)
    assert F.shape == (3, 960) and np.isfinite(F).all()
    M, W, R = assess(y)
    assert set(M) >= {"loai16", "kieu_noi_diem"} and abs(sum(M["loai16"].values()) - 1) < 0.01


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    if BASE not in sys.path:
        sys.path.insert(0, BASE)
    from vaudit import efat as _m                                                   # chạy test qua gói (import tương đối .k1)
    tests = [v for k, v in vars(_m).items() if k.startswith("test_") and callable(v)]
    hong = 0
    for fn in tests:
        try:
            fn()
            print("  ok  ", fn.__name__)
        except Exception as e:  # noqa: BLE001
            hong += 1
            print("  FAIL", fn.__name__, type(e).__name__, e)
    print(f"{len(tests) - hong}/{len(tests)} test đạt")
    sys.exit(1 if hong else 0)
