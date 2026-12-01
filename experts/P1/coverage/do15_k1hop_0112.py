# -*- coding: utf-8 -*-
"""Hàng 15: mô phỏng sửa bước hợp «năng lượng ∩ AST» của K1 (vaudit/k1.py:427) trên dev — luật chốt trước NHAT_KY_P1 2.115.
Chép đúng đường k1.check tới dòng «quá ít tiếng nói»; lưu mảng mỗi kênh khi CTC < ngưỡng (K1 mới vào bước hợp), rồi tính lại theo ứng viên.

  .venv/Scripts/python.exe experts/P1/coverage/do15_k1hop_0112.py do t1x      → .tmp_v6/k1hop15/t1x.jsonl + t1x/*.npz   (CPU, chạy nền)
  .venv/Scripts/python.exe experts/P1/coverage/do15_k1hop_0112.py do that     → .tmp_v6/k1hop15/that.jsonl + that/*.npz
  .venv/Scripts/python.exe experts/P1/coverage/do15_k1hop_0112.py bang         → .tmp_v6/results/DO15_K1HOP_0112.md
  .venv/Scripts/python.exe experts/P1/coverage/do15_k1hop_0112.py selftest
Cần HF_HOME=F:/hf_cache, HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1, PYTHONIOENCODING=utf-8, ffmpeg trong PATH (như k1).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import do15_doclap_0112 as D  # noqa: E402
import mo_phong15A_0112 as A  # noqa: E402

sys.path.insert(0, D.ROOT)
from vaudit import k1  # noqa: E402

KHO = os.path.join(D.ROOT, ".tmp_v6", "k1hop15")
SRC = {"t1x": os.path.join(D.ROOT, "data_labels", "v6", "k1axes", "p1_v1"), "that": D.SRC}
W, UV = 0.03, ("goc", "san65", "san60", "noi05")


def ds(bo: str) -> list:
    return sorted(A.t1x("k1moi")) if bo == "t1x" else sorted(D.doc("k1moi"))


def _chuan(x: np.ndarray, dur: float):
    """Như k1.check sau decode: bỏ NaN, chuẩn đỉnh, bỏ DC, tin độ dài giải mã khi lệch. None = K1 trả 04 sớm."""
    bad = ~np.isfinite(x)
    if bad.any():
        if bad.mean() > 0.01:
            return None
        x = np.where(bad, 0.0, x).astype(np.float32)
    x = np.clip(x, -1e4, 1e4)
    pk = float(np.max(np.abs(x))) if x.size else 0.0
    if pk > 1.0:
        x = (x * (0.999 / pk)).astype(np.float32)
    dc = x.mean(0)
    if np.any(np.abs(dc) > 1e-3):
        x = (x - dc).astype(np.float32)
    dur_dec = len(x) / k1.SR
    if not dur or abs(dur_dec - dur) > 0.5:
        dur = dur_dec
        if dur < 3 or dur > 600:
            return None
    return x, dur


def nap(path: str):
    """(dur, [kênh]) như k1.check; None nếu K1 trả 04 trước khi xét dòng «quá ít»."""
    ext = os.path.splitext(path)[1].lower()
    pr = k1.probe(path) if os.path.getsize(path) > 0 else None
    if ext not in k1.FORMATS or pr is None:
        return None
    st, fm = pr
    codec, ch, sr = st.get("codec_name", ""), int(st.get("channels", 0) or 0), int(st.get("sample_rate", 0) or 0)
    try:
        dur = float(fm.get("duration") or st.get("duration") or 0)
    except (TypeError, ValueError):
        dur = 0.0
    bits = int(st.get("bits_per_raw_sample") or 0) or int(st.get("bits_per_sample") or 0)
    pcm = codec.startswith("pcm_") or codec in k1.LOSSLESS
    if (codec in k1.PCM_LOW_BITS or (pcm and 0 < bits < 16) or codec not in k1.CODECS or 0 < sr < k1.SR or ch < 1 or sr <= 0
            or ch > 2 or (dur and (dur < 3 or dur > 600))):
        return None
    x = k1.decode(path, ch)
    c = None if x is None or len(x) == 0 else _chuan(x, dur)
    if c is None:
        return None
    R: list = []
    chans, _ = k1._channels(c[0], {}, [], R)
    return None if R else (c[1], [np.asarray(y, np.float32) for y in chans])


def do_kenh(y: np.ndarray, dur: float) -> tuple:
    """(bản ghi kênh, mảng hoặc None). Mảng chỉ có khi CTC < ngưỡng (k1.py:427 mới vào bước hợp)."""
    db = k1.frame_db(y)
    sp_a = k1.asr_speech_mask(y)
    ctc = float(sp_a.sum() * W)
    c = {"ctc_s": ctc}
    if not (ctc < 2 or ctc < 0.3 * dur):
        return c, None
    k = min(len(db), len(sp_a))
    try:
        ast = np.asarray(k1.ast_speech_frames(y, k), np.float32)
    except Exception as ex:             # noqa: BLE001  như K1: AST hỏng thì giữ số CTC (vẫn chặn), ghi lỗi
        c["ast_loi"] = f"{type(ex).__name__}: {str(ex)[:120]}"
        return c, None
    return c, {"db": db.astype(np.float32), "sp_a": sp_a, "ast": ast}


def lap(m: np.ndarray, n: int) -> np.ndarray:
    """Nối khoảng False ≤ n khung nằm giữa hai đoạn True."""
    m = m.copy()
    d = np.diff(np.r_[0, m.astype(np.int8), 0])
    s, e = np.where(d == 1)[0], np.where(d == -1)[0]
    for a, b in zip(e[:-1], s[1:]):
        if b - a <= n:
            m[a:b] = True
    return m


def san(db: np.ndarray, c: float) -> np.ndarray:
    """Mặt nạ năng lượng với sàn = phân vị 10 của khung > c dBFS (dưới 10 % khung thì như k1.speech_mask)."""
    ok = db > c
    if ok.mean() < 0.1:
        return k1.speech_mask(db)[0]
    return (db > np.percentile(db[ok], 10) + 10) & (db > -60)


def loi_s(c: dict, z, uv: str) -> float:
    """tieng_noi_s của một kênh theo ứng viên, làm tròn 0,1 như k1.py:434. z = mảng (dict / npz) hoặc None."""
    if z is None:                       # CTC đủ (K1 không vào bước hợp; noi05 chỉ nối thêm) hoặc AST lỗi
        return round(c["ctc_s"], 1)
    db, sp_a, ast = z["db"], z["sp_a"], z["ast"]
    if uv == "noi05":
        return round(float(lap(sp_a, int(round(0.5 / W))).sum() * W), 1)
    k = len(ast)
    sp_e = k1.speech_mask(db)[0] if uv == "goc" else san(db, -65.0 if uv == "san65" else -60.0)
    u = sp_a[:k] | (sp_e[:k] & (ast > k1.AST_SPEECH_THR))
    return round(max(c["ctc_s"], float(u.sum() * W)), 1)


def qua_it(dur: float, kenh: list, uv: str) -> bool:
    """kenh: [(bản ghi, mảng)]. Như k1.check: kênh nhiều lời nhất < 2 s hoặc < 30 %."""
    best = max(loi_s(c, z, uv) for c, z in kenh)
    return best < 2 or best < 0.3 * dur


def do(bo: str) -> None:
    idx = os.path.join(KHO, f"{bo}.jsonl")
    os.makedirs(os.path.join(KHO, bo), exist_ok=True)
    xong = {json.loads(s)["file"] for s in open(idx, encoding="utf-8")} if os.path.exists(idx) else set()
    todo = [f for f in ds(bo) if f not in xong]
    print(f"{bo}: {len(todo)} tệp cần đo", flush=True)
    with open(idx, "a", encoding="utf-8") as fo:
        for i, f in enumerate(todo):
            r = nap(os.path.join(SRC[bo], f))
            rec = {"file": f, "xet": r is not None}
            if r is not None:
                rec["dur"], rec["kenh"] = r[0], []
                for j, y in enumerate(r[1]):
                    c, z = do_kenh(y, r[0])
                    if z is not None:
                        c["mang"] = f"{bo}/{hashlib.md5(f.encode('utf-8')).hexdigest()[:16]}_{j}.npz"
                        np.savez_compressed(os.path.join(KHO, c["mang"]), **z)
                    rec["kenh"].append(c)
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fo.flush()
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(todo)}", flush=True)


def selftest() -> None:
    for bo in SRC:
        miss = [f for f in ds(bo) if not os.path.exists(os.path.join(SRC[bo], f))]
        assert not miss, (bo, miss[:3])
    m = np.array([1, 0, 0, 1, 0, 0, 0, 0, 1], bool)
    assert lap(m, 2).tolist() == [1, 1, 1, 1, 0, 0, 0, 0, 1] and lap(np.zeros(3, bool), 5).sum() == 0
    K = A.t1x("k1moi")
    for f in ("tinhieu.tiengnoi_20pct__p1k1en_09.wav", "tinhieu.tiengnoi_20pct__p1k1vi_01.wav", "tinhieu.tiengnoi_20pct__p1k1en_07.wav"):
        dur, chans = nap(os.path.join(SRC["t1x"], f))
        kenh = [do_kenh(y, dur) for y in chans]
        q = {uv: qua_it(dur, kenh, uv) for uv in UV}
        assert q["goc"] == A.co_qi(K[f]), (f, q, K[f]["reasons"])
        print("selftest", f, {uv: [loi_s(c, z, uv) for c, z in kenh] for uv in UV}, q)
    print("selftest ok", {bo: len(ds(bo)) for bo in SRC})


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1] == "do":
        do(sys.argv[2])
    else:
        {"selftest": selftest}[sys.argv[1]]()
