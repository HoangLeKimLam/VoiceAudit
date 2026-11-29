"""Chạy chấm với ứng viên S1b (NHAT_KY 2.45) và M12 (2.44) mà không sửa ung_vien_k1.py / cham_chung.py / ung_vien_m12.py (đang được làn khác dùng).
S1b: như S1 nhưng chỉ bật khi mặt nạ cắt đỉnh phủ > 1 % số mẫu (ngưỡng cảnh báo «cắt đỉnh» có sẵn của K1).

  D:/venv_k1gpu/Scripts/python.exe experts/P1/coverage/chay_uv.py t1|that|p1set <uv>      (K1_GPU=1)
  .venv/Scripts/python.exe experts/P1/coverage/chay_uv.py selftest
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ung_vien_k1 as U  # noqa: E402
import ung_vien_m12 as M  # noqa: E402  (đăng ký M12: U.ap = M.ap)

_AP = U.ap
NGUONG_S1B = 0.01                                      # = k1: c > 0.01 → cảnh báo «cắt đỉnh»


def speakers_s1b(k1, goc):
    s1 = U.speakers_s1(k1, goc)

    def count_speakers(y, mask, win=0.03):
        return s1(y, mask, win) if U.mat_na_cat(y).mean() > NGUONG_S1B else goc(y, mask, win)
    count_speakers.enc = getattr(goc, "enc", None)
    return count_speakers


def analyse_v4b(k1, goc):
    """V4b (NHAT_KY 2.47): như V4 nhưng khung VAD pyannote chỉ được cộng khi khung đó cũng qua mặt nạ năng lượng của K1
    (V4 cộng cả khung VAD không có tiếng → thả sai `tiengnoi_1.4s`). Chỉ tăng số giây, chỉ khi sắp chặn «quá ít tiếng nói»."""
    import numpy as np
    from thu_vad import to_grid, v1_frames

    def analyse_channel(y, dur, *a, **kw):
        m, w, r = goc(y, dur, *a, **kw)
        s = m.get("tieng_noi_s", 0.0)
        if s < 2 or s < 0.3 * dur:
            sp_a = k1.asr_speech_mask(y)
            sp_e = k1.speech_mask(k1.frame_db(y))[0]
            e = np.zeros(len(sp_a), bool)
            e[:min(len(sp_e), len(sp_a))] = sp_e[:len(sp_a)]
            u = sp_a | (to_grid(v1_frames(y), len(sp_a)) & e)
            m["tieng_noi_s"] = round(max(s, float(u.sum() * 0.03)), 1)
            m["tieng_noi_do"] = "ctc ∪ (VAD pyannote ∩ năng lượng) (V4b)"
        return m, w, r
    return analyse_channel


_PK = {"v": 1.0}


def b4(k1):
    """B4 (NHAT_KY 2.47): như bandwidth_hz đã cài (B2) nhưng phần «chạm toàn thang» của mặt nạ đo trên BIÊN ĐỘ GỐC của tệp.
    check() chuẩn hoá đỉnh > 1 về 0,999 trước khi đo, nên ngưỡng tuyệt đối 0,999 áp sau khi đổi thang bỏ sót mẫu cắt (ồn đẩy đỉnh lên 1,003).
    Trả (decode vá: ghi đỉnh gốc của lần giải mã 16 kHz, bandwidth_hz vá)."""
    import numpy as np
    dec0 = k1.decode

    def decode(path, channels, sr=k1.SR):
        x = dec0(path, channels, sr)
        if sr == k1.SR and x is not None and x.size:
            _PK["v"] = float(np.nanmax(np.abs(np.clip(np.nan_to_num(x), -1e4, 1e4))))
        return x

    def bandwidth_hz(y, full=None):                    # full: tham số của bản đã cài (29/11); bản vá tự tính từ _PK
        n, k = 1024, len(y) // 1024
        if k >= 4:
            s = min(1.0, 0.999 / _PK["v"]) if _PK["v"] > 0 else 1.0
            cm = k1.clip_mask(y) | (np.abs(np.asarray(y)) >= k1.CLIP_FULL * s - 1e-6)
            if cm.any():
                sach = ~cm[:k * n].reshape(k, n).any(1)
                if sach.sum() >= 4:
                    y = np.asarray(y)[:k * n].reshape(k, n)[sach].ravel()
        return k1._bandwidth_ltas(y)
    return decode, bandwidth_hz


def ap(ten: str, k1, dev: str = "cpu"):
    if ten == "B4":
        cu = (k1.decode, k1.bandwidth_hz)
        k1.decode, k1.bandwidth_hz = b4(k1)

        def go():
            k1.decode, k1.bandwidth_hz = cu
        return go
    if ten.startswith("k1moi"):                        # mã thật sau khi cài (không vá), tag riêng để so khớp với bản vá (luật 3.8)
        return _AP("goc", k1, dev)
    phan = ten.split("+")
    rieng = [p for p in phan if p in ("S1b", "V4b")]
    if not rieng:
        return _AP(ten, k1, dev)
    go1 = _AP("+".join(p for p in phan if p not in rieng) or "goc", k1, dev)
    cu = (k1.count_speakers, k1.analyse_channel)
    if "S1b" in rieng:
        k1.count_speakers = speakers_s1b(k1, cu[0])
    if "V4b" in rieng:
        k1.analyse_channel = analyse_v4b(k1, cu[1])

    def go():
        k1.count_speakers, k1.analyse_channel = cu
        go1()
    return go


U.ap = ap


def selftest() -> None:
    import numpy as np
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
    from vaudit import k1
    goi = []
    goc = lambda y, m, win=0.03: goi.append(int(np.asarray(m).sum())) or 1  # noqa: E731
    f = speakers_s1b(k1, goc)
    rng = np.random.default_rng(0)
    y = 0.3 * rng.standard_normal(8 * k1.SR)
    m = np.ones(len(y) // int(0.03 * k1.SR), bool)
    y1 = y / np.max(np.abs(y))                         # chuẩn hoá đỉnh 1,0: vài mẫu toàn thang, < 1 % → không bỏ cửa sổ nào
    f(y1, m)
    yc = np.clip(y * 4, -0.5, 0.5)                     # cắt đỉnh nặng > 1 % → bỏ cửa sổ
    f(yc, m)
    assert goi[0] == m.sum() and goi[1] < m.sum(), goi
    go = ap("S1b", k1)
    assert k1.count_speakers.__name__ == "count_speakers" and k1.count_speakers.__module__ == __name__
    go()
    assert k1.count_speakers.__module__ == "vaudit.k1"
    # V4b: 1 s có tiếng + 9 s số 0; VAD giả bật cả tệp → V4 sẽ đếm 10 s, V4b chỉ được cộng phần có năng lượng (≈ 1 s)
    import thu_vad
    cu = (thu_vad.v1_frames, k1.asr_speech_mask)
    try:
        thu_vad.v1_frames = lambda y: np.ones(int(len(y) / k1.SR / thu_vad.STEP) + 1, bool)
        k1.asr_speech_mask = lambda y, win=0.03: np.zeros(len(y) // int(win * k1.SR), bool)
        z = np.zeros(10 * k1.SR, np.float32)
        t = np.arange(k1.SR) / k1.SR
        z[:k1.SR] = 0.1 * rng.standard_normal(k1.SR) * (np.sin(2 * np.pi * 4 * t) > 0) + 1e-4 * rng.standard_normal(k1.SR)   # bật / tắt 4 Hz
        m, _, _ = analyse_v4b(k1, lambda y, dur, *a, **kw: ({"tieng_noi_s": 0.0}, [], []))(z, 10.0)
        assert 0.3 <= m["tieng_noi_s"] <= 1.1, m
    finally:
        thu_vad.v1_frames, k1.asr_speech_mask = cu
    # B4: băng hẹp (< 3,8 kHz) + 8 mẫu đơn chạm 1,0 + ồn trắng −80 dBFS (đỉnh > 1, mọi mẫu cắt vẫn ≥ 0,999 ở biên độ gốc)
    # → check() chuẩn hoá về 0,999 → ngưỡng tuyệt đối của B2 mất mẫu cắt, B4 (ngưỡng theo biên độ gốc) vẫn thấy
    from scipy.signal import butter, sosfilt
    nb = sosfilt(butter(10, 3800, fs=k1.SR, output="sos"), rng.standard_normal(8 * k1.SR))
    nb = 0.5 * nb / np.max(np.abs(nb))
    for s in range(k1.SR // 2, 8 * k1.SR, k1.SR):
        nb[s] = 1.0
    x = nb + 1e-4 * rng.standard_normal(len(nb))
    yn = (x * (0.999 / np.max(np.abs(x)))).astype(np.float32)
    _PK["v"] = float(np.max(np.abs(x)))
    assert (np.abs(yn) >= k1.CLIP_FULL).sum() <= 1                    # lỗi tái hiện: ngưỡng tuyệt đối chỉ còn bắt mẫu đỉnh, sót 7/8 mẫu cắt
    assert k1.narrowband(b4(k1)[1](yn)), b4(k1)[1](yn)
    full = k1.CLIP_FULL * min(1.0, 0.999 / _PK["v"])                  # B4 đã cài vào k1.py: cùng công thức với check()
    assert k1.narrowband(k1.bandwidth_hz(yn, full)) and k1.bandwidth_hz(yn, full) == b4(k1)[1](yn), (k1.bandwidth_hz(yn, full), b4(k1)[1](yn))
    go = ap("V4b+S1b", k1)
    assert k1.analyse_channel.__module__ == __name__
    go()
    assert k1.analyse_channel.__module__ == "vaudit.k1" and k1.count_speakers.__module__ == "vaudit.k1"
    print("chay_uv selftest đạt")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    c = sys.argv[1]
    if c == "selftest":
        selftest()
    elif c == "p1set":
        import cham_p1set
        cham_p1set.run(sys.argv[2])
    elif c == "e2e":                                   # chay_uv.py e2e <uv> <cờ e2e_test…>  (CPU như sản phẩm)
        import runpy
        from vaudit import k1
        U.ap(sys.argv[2], k1, "cpu")
        print(f"K1 đã vá theo {sys.argv[2]}", flush=True)
        sys.argv = ["e2e_test"] + sys.argv[3:]
        runpy.run_module("v6.product.e2e_test", run_name="__main__")
    else:
        import cham_chung as CC
        {"t1": CC.t1, "that": CC.that}[c](sys.argv[2])
