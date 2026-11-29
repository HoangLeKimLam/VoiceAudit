# -*- coding: utf-8 -*-
"""DataHive (CC BY 4.0, hf datahiveai/vietnamese-conversations-sample, ban tai san o VoiceAudit_dl/e4_ngoai/raw/datahive): tep STEREO,
moi kenh mot nguoi -> luot noi THAT tu nang luong tung kenh (khong can tach nguoi). Dung de (1) lam tep hoi thoai mono (tron 2 kenh),
(2) hieu chinh bo tach nguoi phan_nguoi.py: so luot / noi chong uoc luong tren ban tron vs that.
  luot_that(xs) -> turns [(kenh, s, e)] ; calib: python experts/P4/cao_1113/cao_vi_hoithoai/datahive_that.py calib <file.mp3> <t0> <dur>"""
import subprocess
import sys

import numpy as np

SR = 16000
STEP = 0.02


def doc_stereo(path: str, t0: float = 0.0, dur: float | None = None) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-threads", "1", "-ss", str(t0)] + (["-t", str(dur)] if dur else []) + \
          ["-i", path, "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32).reshape(-1, 2).T.copy()


def hoat_dong(x: np.ndarray, gap: float = 0.1, mn: float = 0.15) -> np.ndarray:
    """khung 20 ms co tieng cua MOT kenh: dB > max(-50, san p10 + 15); lap khe < gap, bo doan < mn (ham thuan). gap 0,1 s: chong / tong khop overlap_percent cua DataHive (7,2 vs 7,5 %; 10,5 vs 8,8; 12,8 vs 15)."""
    n = int(STEP * SR)
    f = x[: len(x) // n * n].reshape(-1, n)
    db = 10 * np.log10((f ** 2).mean(1) + 1e-10)
    a = db > max(-50.0, np.percentile(db, 10) + 15.0)
    a = _dong(a, int(gap / STEP), True)
    return _dong(a, int(mn / STEP), False)


def _dong(a: np.ndarray, k: int, fill_gaps: bool) -> np.ndarray:
    """lap khe False ngan hon k (fill_gaps) hoac bo doan True ngan hon k."""
    a = a.copy()
    v = not fill_gaps
    i = 0
    while i < len(a):
        if a[i] == v:
            j = i
            while j < len(a) and a[j] == v:
                j += 1
            if j - i < k and (not fill_gaps or (i > 0 and j < len(a))):
                a[i:j] = not v
            i = j
        else:
            i += 1
    return a


def luot_that(xs: np.ndarray):
    out = []
    for c, x in enumerate(xs):
        a = np.concatenate([[False], hoat_dong(x), [False]])
        d = np.flatnonzero(np.diff(a.astype(int)))
        out += [(f"kenh{c}", round(s * STEP, 3), round(e * STEP, 3)) for s, e in zip(d[::2], d[1::2])]
    return sorted(out, key=lambda t: t[1])


def do_chong_np(turns, dur: float):
    """(khung >= 2 kenh, khung >= 1 kenh), luoi STEP (ham thuan; ban sao do_chong cua phan_nguoi, khong keo pyannote)."""
    n = int(dur / STEP) + 1
    act = {}
    for k, s, e in turns:
        act.setdefault(k, np.zeros(n, bool))[int(s / STEP):int(e / STEP)] = True
    tot = np.sum(list(act.values()), axis=0)
    return int((tot >= 2).sum()), int((tot >= 1).sum())


def selftest():
    a = np.array([1, 1, 0, 1, 1, 0, 0, 0, 1], bool)
    assert _dong(a, 2, True).tolist() == [1, 1, 1, 1, 1, 0, 0, 0, 1]
    assert _dong(a, 2, False).tolist() == [1, 1, 0, 1, 1, 0, 0, 0, 0]
    print("datahive_that selftest dat")


if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        selftest()
    elif sys.argv[1] == "chuan_bi":      # mono tron 2 kenh -> wav/dh_<ten>.wav + luot that -> xu_ly/dh_<ten>.that.json
        import glob
        import json
        import os
        import soundfile as sf
        S = "/data/work/longvnm/local/VoiceAudit_longvnm/data/scrape/cao_vi_hoithoai"
        os.makedirs(f"{S}/xu_ly", exist_ok=True)
        for f in sorted(glob.glob("/data/work/longvnm/local/VoiceAudit_dl/e4_ngoai/raw/datahive/vi_*.mp3")):
            ten = "dh_" + os.path.basename(f)[:-4]
            xs = doc_stereo(f, 0.0, 40 * 60)
            sf.write(f"{S}/wav/{ten}.wav", xs.mean(0), SR, subtype="PCM_16")
            t = luot_that(xs)
            json.dump({"turns": t, "nguon": f, "cach": "nang luong tung kenh stereo (datahive_that.hoat_dong)"}, open(f"{S}/xu_ly/{ten}.that.json", "w"))
            o, sp = do_chong_np(t, xs.shape[1] / SR)
            print(ten, f"{xs.shape[1] / SR:.0f}s", len(t), "luot", f"chong {o / max(sp, 1):.3f}", flush=True)
    else:
        sys.path.insert(0, "/data/work/longvnm/local/VoiceAudit_longvnm/experts/P4/cao_1113/cao_vi_hoithoai")
        from phan_nguoi import diarize, do_chong
        xs = doc_stereo(sys.argv[2], float(sys.argv[3]), float(sys.argv[4]))
        dur = xs.shape[1] / SR
        t = luot_that(xs)
        o, s = do_chong(t, dur)
        print(f"THAT: {len(t)} luot, chong {o / max(s, 1):.3f}")
        turns, (o2, s2) = diarize(xs.mean(0))
        print(f"UOC : {len(turns)} luot, {len({x[0] for x in turns})} nguoi, chong {o2 / max(s2, 1):.3f}")
        # do khop: nhan uoc luong -> kenh that theo trung thoi gian nhieu nhat, ty le khung dung nguoi (chi khung 1 nguoi that)
        n = int(dur / STEP) + 1
        A = {k: np.zeros(n, bool) for k in ("kenh0", "kenh1")}
        for k, a, b in t:
            A[k][int(a / STEP):int(b / STEP)] = True
        U = {}
        for k, a, b in turns:
            U.setdefault(k, np.zeros(n, bool))[int(a / STEP):int(b / STEP)] = True
        mp = {k: max(A, key=lambda c: (u & A[c]).sum()) for k, u in U.items()}
        one = A["kenh0"] ^ A["kenh1"]
        ok = sum(((U[k] & A[mp[k]]) & one).sum() for k in U)
        print(f"khop nguoi tren khung 1 nguoi: {ok / max(one.sum(), 1):.3f}; anh xa {mp}")
