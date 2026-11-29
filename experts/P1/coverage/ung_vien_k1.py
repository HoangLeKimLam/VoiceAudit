"""Ứng viên sửa K1 cho chấm chung (f:/CODING/Voiceaudit_ai002/CHAM_CHUNG_P1_2611.md). Chỉ vá hàm khi chạy chấm, KHÔNG sửa vaudit/k1.py.
Cấu hình đóng băng theo NHAT_KY_ANTIGRAVITY_P1 lượt 15–16 (mã gốc: scratch/exp_2611/exp1_dsp_cluster.py của Antigravity), chép lại ở đây:
  B1   dải tần: «vách» trung vị 3–3,5 kHz trừ trung vị dải 4,5–8 kHz ≥ 20 dB VÀ dải cao phẳng ≤ 6 dB → băng hẹp (bw = 4 500 Hz)
  C12  cắt đỉnh: C1 (tệp không nén: có bình nguyên thì đếm mọi mẫu chạm 0,998 × đỉnh) + C2 (Opus: frac 0,85 thay 0,9)
  D1   mất tín hiệu tệp nén: khung 10 ms thấp hơn min(p75 lời − 40 dB, −50 dBFS Opus / −68 dBFS khác), dài > 0,1 s
  N2   số người: cắt cosine 0,38, cụm ≥ max(3, 10 %) (Resemblyzer như cũ)
  ECAPA số người: nhúng speechbrain ECAPA (VoxCeleb), cắt 0,75, cụm ≥ max(2, 10 %) — cấu hình lượt 16, ĐÃ tăng chặn oan v2 dev
`ap(ten)` vá k1 và trả hàm gỡ vá.
"""
from __future__ import annotations

import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ECAPA_DIR = os.path.join(ROOT, ".tmp_research", "models", "speechbrain-spkrec-ecapa-voxceleb")
_CODEC = {"v": ""}                     # mã hoá của tệp đang chấm (ghi khi k1.probe chạy)


def bw_b1(k1, y, drop_db=20.0, flat_db=6.0, goc=None):
    bw = (goc or k1.bandwidth_hz)(y)
    if not np.isfinite(bw) or bw <= k1.BW_MIN_HZ:
        return bw
    n = 1024
    k = len(y) // n
    if k < 4:
        return bw
    S = np.abs(np.fft.rfft(y[:k * n].reshape(k, n) * np.hanning(n), axis=1)) ** 2
    ltas = 10 * np.log10(S.mean(0) + 1e-20)
    f = np.fft.rfftfreq(n, 1 / k1.SR)
    m_mid = float(np.median(ltas[(f >= 3000) & (f <= 3500)]))
    hi = [float(np.median(ltas[(f >= a) & (f < b)])) for a, b in zip(range(4500, 8000, 250), range(4750, 8001, 250))]
    return 4500.0 if m_mid - float(np.median(hi)) >= drop_db and max(hi) - min(hi) <= flat_db else bw


def mat_na_cat(y) -> np.ndarray:
    """Mẫu cắt đỉnh: (a) bình nguyên (cùng tiêu chí k1.clip_share: ≥ 0,998 × đỉnh mỗi cực, ≥ 2 mẫu liền) HOẶC (b) chạm toàn thang |y| ≥ 0,999
    (mẫu ĐƠN bị kẹp khi nâng mẫu / ghi PCM16: G.711 `p1k1vi_06` có 28 mẫu như vậy, 0 bình nguyên — chẩn đoán 27/11)."""
    y = np.asarray(y)
    m = np.abs(y) >= 0.999
    if len(y) < 2:
        return m
    hi, lo = float(np.max(y)), float(np.min(y))
    for on, c in ((hi > 0.05, y >= 0.998 * hi), (lo < -0.05, y <= 0.998 * lo)):
        if on:
            nb = np.zeros(len(c), bool)
            nb[1:] |= c[:-1]
            nb[:-1] |= c[1:]
            m |= c & nb
    return m


def bw_b2(k1, y, goc):
    """B2 (đề xuất 27/11 #2): đo dải tần như k1 nhưng bỏ khung 1 024 mẫu có mẫu cắt đỉnh (cắt đỉnh rải nhiễu phẳng lên 4,5–8 kHz)."""
    n, cm = 1024, mat_na_cat(y)
    k = len(y) // n
    if k < 4 or not cm.any():
        return goc(y)
    sach = ~cm[:k * n].reshape(k, n).any(1)
    if sach.sum() < 4:
        return goc(y)
    return goc(np.asarray(y)[:k * n].reshape(k, n)[sach].ravel())       # ponytail: nối các khung sạch; mép nối làm phổ hơi loang, khung 1 024 mẫu nên ảnh hưởng nhỏ


def speakers_s1(k1, goc):
    """S1 (đề xuất 27/11 #1): như k1.count_speakers nhưng bỏ cửa sổ 1,6 s có mẫu cắt đỉnh trước khi nhúng giọng."""
    def count_speakers(y, mask, win=0.03):
        cm = mat_na_cat(y)
        if not cm.any():
            return goc(y, mask, win)
        W, H, fn = int(1.6 * k1.SR), int(0.8 * k1.SR), int(win * k1.SR)
        m2 = np.asarray(mask).copy()
        bo = 0
        for s in range(0, max(1, len(y) - W), H):
            if cm[s:s + W].any():
                m2[s // fn:(s + W) // fn] = False           # mặt nạ lời < 0,6 → hàm gốc bỏ qua cửa sổ này
                bo += 1
        r = goc(y, m2, win)
        st = getattr(count_speakers, "last", None)          # hàm gốc ghi .last qua tên toàn cục k1.count_speakers = chính hàm vá này
        if st:
            count_speakers.last = {**st, "bo_vi_cat_dinh": bo}
        return r
    count_speakers.enc = getattr(goc, "enc", None)
    return count_speakers


_BW_KENH: dict = {}


def channels_b3(k1, goc):
    """B3 (đề xuất 27/11 #3): tệp hai micro cùng cảnh → ghi dải tần tốt nhất của hai kênh để analyse_channel chỉ chặn khi cả hai hẹp."""
    def _channels(x, M, W, R):
        chans, ci = goc(x, M, W, R)
        _BW_KENH["max"] = max(k1.bandwidth_hz(np.asarray(c, np.float32)) for c in chans) if len(chans) == 2 else None
        return chans, ci
    return _channels


def analyse_b3(k1, goc):
    def analyse_channel(y, dur, *a, **kw):
        m, w, r = goc(y, dur, *a, **kw)
        mx = _BW_KENH.get("max")
        if mx is not None and not k1.narrowband(mx) and any("băng hẹp" in x for x in r):
            r = [x for x in r if "băng hẹp" not in x]
            m["bang_hep_bo_qua"] = f"kênh kia đạt {mx:.0f} Hz (B3)"
        return m, w, r
    return analyse_channel


def clip_c1(k1, y):
    if not len(y):
        return 0.0
    hi, lo = float(np.max(y)), float(np.min(y))
    s = 0.0
    for cond in (y >= 0.998 * hi if hi > 0.05 else None, y <= 0.998 * lo if lo < -0.05 else None):
        if cond is None:
            continue
        p, tot = k1._plateau(cond), float(np.mean(cond))
        s += tot if (tot > 0 and p / tot >= 0.5) else p
    return s


def clip_lossy_frac(k1, y, frac):
    s = 0.0
    for v in (y[y > 0], -y[y < 0]):
        if len(v) >= 100 and float(v.max()) > 0.05:
            s += float(np.count_nonzero(v >= frac * np.percentile(v, k1.LOSSY_CLIP_Q))) / len(y)
    return max(0.0, s - k1.LOSSY_CLIP_BIAS)


def drop_d1(k1, y, sp, lossy, drop_rel=40.0, floor_opus=-50.0, floor_other=-68.0, goc=None):
    if not lossy:
        return (goc or k1.dropouts)(y, sp, lossy)
    SR = k1.SR
    nw, nh = int(0.01 * SR), int(0.005 * SR)
    k = (len(y) - nw) // nh + 1
    if k < 4:
        return []
    idx = np.arange(nw)[None, :] + np.arange(k)[:, None] * nh
    rms = 10 * np.log10((y[idx].astype(np.float64) ** 2).mean(1) + 1e-12)
    valid = rms[rms > -60.0]
    sp_db = float(np.percentile(valid, 75)) if len(valid) >= 10 else -25.0
    z = rms < min(sp_db - drop_rel, floor_opus if _CODEC["v"] == "opus" else floor_other)
    if not z.any():
        return []
    d = np.diff(np.r_[0, z.astype(np.int8), 0])
    fn, runs = int(0.03 * SR), []
    for i0, i1 in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        a, b = i0 * nh, (i1 - 1) * nh + nw
        if b - a > 0.1 * SR and 0.3 * SR < a and b < len(y) - 0.3 * SR and sp[:a // fn].any() and sp[b // fn + 1:].any():
            runs.append((round(a / SR, 2), round(b / SR, 2)))
    return runs


def dem_cum(E, t, min_win, min_frac):
    from scipy.cluster.hierarchy import fcluster, linkage
    if len(E) < 2:
        return 1
    lab = fcluster(linkage(E, method="average", metric="cosine"), t=t, criterion="distance")
    return max(1, sum((lab == c).sum() >= max(min_win, min_frac * len(lab)) for c in set(lab)))


class _Ecapa:
    """Giả giao diện resemblyzer.VoiceEncoder.embed_utterance bằng ECAPA speechbrain."""

    def __init__(self, dev: str):
        import torch
        from speechbrain.inference.speaker import EncoderClassifier
        self.m = EncoderClassifier.from_hparams(source=ECAPA_DIR, savedir=ECAPA_DIR, run_opts={"device": dev})
        self.torch, self.dev = torch, dev

    def embed_utterance(self, y):
        with self.torch.no_grad():
            e = self.m.encode_batch(self.torch.from_numpy(np.asarray(y, np.float32))[None].to(self.dev))
        return e[0, 0].cpu().numpy()


def _speakers(k1, t, min_win, min_frac, enc=None):
    """Bản count_speakers với luật cụm / bộ nhúng khác; giữ nguyên cửa sổ 1,6 s, bỏ cửa sổ số 0, .last như bản gốc."""
    def count_speakers(y, mask, win=0.03):
        e = count_speakers.enc = getattr(count_speakers, "enc", None) or enc
        if e is None:
            from resemblyzer import VoiceEncoder
            e = count_speakers.enc = VoiceEncoder("cpu", verbose=False)
        SR = k1.SR
        W, H, fn = int(1.6 * SR), int(0.8 * SR), int(win * SR)
        embs, n_zero = [], 0
        for s in range(0, max(1, len(y) - W), H):
            fr = mask[s // fn:(s + W) // fn]
            if len(fr) and fr.mean() >= 0.6:
                if np.mean(np.abs(y[s:s + W]) < 3e-5) < k1.SPK_ZERO_SHARE:
                    embs.append(e.embed_utterance(y[s:s + W].astype(np.float32)))
                else:
                    n_zero += 1
        count_speakers.last = {"cua_so": len(embs) + n_zero, "bo_vi_so_0": n_zero}
        return 1 if len(embs) < 2 else dem_cum(np.array(embs), t, min_win, min_frac)
    return count_speakers


def _v4(k1, goc):
    """V4 (NHAT_KY 2.34b): khi sắp chặn «quá ít tiếng nói», số giây lời = |ctc ∪ VAD pyannote|, không lọc năng lượng. Chỉ tăng số giây."""
    from thu_vad import to_grid, v1_frames

    def analyse_channel(y, dur, *a, **kw):
        m, w, r = goc(y, dur, *a, **kw)
        s = m.get("tieng_noi_s", 0.0)
        if s < 2 or s < 0.3 * dur:
            sp_a = k1.asr_speech_mask(y)
            u = sp_a | to_grid(v1_frames(y), len(sp_a))
            m["tieng_noi_s"] = round(max(s, float(u.sum() * 0.03)), 1)
            m["tieng_noi_do"] = "ctc ∪ VAD pyannote (V4)"
        return m, w, r
    return analyse_channel


def ap(ten: str, k1, dev: str = "cpu"):
    """Vá k1 theo ứng viên `ten`; trả hàm gỡ vá. ten = goc | B1 | C12 | D1 | N2 | ECAPA | V4, hoặc ghép bằng «+» (ví dụ ECAPA+C12+V4)."""
    if "+" in ten:
        gos = [ap(t, k1, dev) for t in ten.split("+")]
        return lambda: [g() for g in reversed(gos)]
    cu = {n: getattr(k1, n) for n in ("bandwidth_hz", "clip_share", "clip_share_lossy", "dropouts", "count_speakers", "probe", "analyse_channel",
                                      "_channels")}

    def probe(path):
        r = cu["probe"](path)
        _CODEC["v"] = (r[0].get("codec_name", "") if r else "")
        return r
    k1.probe = probe
    if ten == "B1":
        k1.bandwidth_hz = lambda y: bw_b1(k1, y, goc=cu["bandwidth_hz"])
    elif ten == "C12":
        k1.clip_share = lambda y: clip_c1(k1, y)
        k1.clip_share_lossy = lambda y: clip_lossy_frac(k1, y, 0.85 if _CODEC["v"] == "opus" else k1.LOSSY_CLIP_FRAC)
    elif ten == "D1":
        k1.dropouts = lambda y, sp, lossy, win=0.03: drop_d1(k1, y, sp, lossy, goc=cu["dropouts"])
    elif ten == "N2":
        k1.count_speakers = _speakers(k1, 0.38, 3, 0.10, enc=getattr(cu["count_speakers"], "enc", None))
    elif ten == "ECAPA":
        k1.count_speakers = _speakers(k1, 0.75, 2, 0.10, enc=_Ecapa(dev))
    elif ten == "V4":
        k1.analyse_channel = _v4(k1, cu["analyse_channel"])
    elif ten == "S1":
        k1.count_speakers = speakers_s1(k1, cu["count_speakers"])
    elif ten == "B2":
        k1.bandwidth_hz = lambda y: bw_b2(k1, y, cu["bandwidth_hz"])
    elif ten == "B3":
        k1._channels = channels_b3(k1, cu["_channels"])
        k1.analyse_channel = analyse_b3(k1, cu["analyse_channel"])
    elif ten != "goc":
        raise ValueError(ten)

    def go():
        for n, f in cu.items():
            setattr(k1, n, f)
    return go


def selftest() -> None:
    import sys
    sys.path.insert(0, ROOT)
    from vaudit import k1
    rng = np.random.default_rng(0)
    t = np.arange(3 * k1.SR) / k1.SR
    y = (0.3 * np.sin(2 * np.pi * 300 * t) + 0.01 * rng.standard_normal(len(t))).astype(np.float32)
    assert clip_c1(k1, y) < 0.01
    yc = np.clip(y * 3, -0.5, 0.5)
    assert clip_c1(k1, yc) > 0.05, clip_c1(k1, yc)
    E = np.r_[np.tile([1.0, 0, 0], (5, 1)), np.tile([0, 1.0, 0], (5, 1))] + 0.01 * rng.standard_normal((10, 3))
    assert dem_cum(E, 0.38, 3, 0.10) == 2 and dem_cum(E[:6], 0.38, 3, 0.10) == 1
    go = ap("B1", k1)
    assert k1.bandwidth_hz is not None
    go()
    assert k1.bandwidth_hz.__name__ == "bandwidth_hz"
    # B2: tín hiệu băng hẹp (< 4 kHz) + vài chỗ cắt đỉnh → k1 gốc đo rộng, B2 đo hẹp
    from scipy.signal import butter, sosfilt
    nb = sosfilt(butter(10, 3800, fs=k1.SR, output="sos"), rng.standard_normal(8 * k1.SR)) * (1 + np.sin(2 * np.pi * 3 * np.arange(8 * k1.SR) / k1.SR))
    nb = (0.3 * nb / np.max(np.abs(nb))).astype(np.float32)
    nc = nb.copy()
    for s in range(k1.SR, 7 * k1.SR, k1.SR):
        nc[s:s + 8] = 0.3                                   # 6 chỗ cắt, mỗi chỗ 8 mẫu bình nguyên ở đỉnh
    assert mat_na_cat(nc).sum() >= 40 and not mat_na_cat(nb).any()
    b0, b2 = k1.bandwidth_hz(nc), bw_b2(k1, nc, k1.bandwidth_hz)
    assert k1.narrowband(b2) and b2 <= k1.bandwidth_hz(nb) + 250, (b0, b2)
    assert bw_b2(k1, nb, k1.bandwidth_hz) == k1.bandwidth_hz(nb)
    # S1: cửa sổ có cắt đỉnh bị loại khỏi mặt nạ
    calls = []
    g = lambda y, m, win=0.03: calls.append(np.asarray(m).sum()) or 1  # noqa: E731
    sc = speakers_s1(k1, g)
    sc(nc, np.ones(len(nc) // int(0.03 * k1.SR), bool))
    sc(nb, np.ones(len(nb) // int(0.03 * k1.SR), bool))
    assert calls[0] < calls[1], calls
    # S1 qua k1 thật: analyse_channel đọc .last["cua_so"] (lỗi 28/11: KeyError khi tệp có cắt đỉnh)
    go = ap("S1", k1)
    for sig in (nc, nb):
        k1.count_speakers.last = None
        k1.count_speakers(sig, np.ones(len(sig) // int(0.03 * k1.SR), bool))
        st = k1.count_speakers.last
        assert st is None or "cua_so" in st, st
    go()
    # B3 + ghép: vá rồi gỡ trả lại đúng hàm gốc
    o = (k1._channels, k1.analyse_channel, k1.bandwidth_hz, k1.count_speakers)
    go = ap("S1+B2+B3", k1)
    assert k1._channels is not o[0] and k1.analyse_channel is not o[1]
    go()
    assert (k1._channels, k1.analyse_channel, k1.bandwidth_hz, k1.count_speakers) == o
    print("ung_vien_k1 selftest đạt")


if __name__ == "__main__":
    selftest()
