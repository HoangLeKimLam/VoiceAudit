# -*- coding: utf-8 -*-
"""DNSMOS P.835 (SIG / BAK / OVRL) cho NHAT_KY 2.71 (B4 của Gemini, hàng 13 / 14). Chỉ làm THƯỚC ĐO, không cài vào sản phẩm.

Tính đúng như `DNSMOS/dnsmos_local.py` của microsoft/DNS-Challenge, commit 785ab122 (bản P.835 thường, KHÔNG «cá nhân hoá»):
  cửa sổ 9,01 s, hop 1 s, lặp tệp ngắn cho đủ 9,01 s, đa thức P.835 trên từng cửa sổ rồi trung bình.
  Giữ NGUYÊN lỗi làm tròn của repo: `int((idx + 9.01) * fs)` cho 144159 mẫu (< 144160) từ hop thứ 8 trở đi, và repo bỏ các cửa sổ đó
  (`continue`), nên tệp dài chỉ dùng hop 0–6; báo ở cột `hops`.
Mô hình: .tmp_research/models/dnsmos/sig_bak_ovr.onnx (xem SOURCE.md cùng thư mục: CC BY 4.0, mã MIT). onnxruntime CPU, 1 luồng.
Nhớ đệm: .tmp_v6/results/q3011_dnsmos_<bộ>.jsonl, chạy tiếp được (bỏ qua tệp đã có, bỏ dòng hỏng cuối).

  .venv/Scripts/python.exe D:/VoiceAudit/experts/P1/build_cond/dnsmos_3011.py selftest
  .venv/Scripts/python.exe D:/VoiceAudit/experts/P1/build_cond/dnsmos_3011.py run <p1_dieukien_v4|p1_dieukien_v5|p1_tunhien_v1> [k n]   (n tiến trình song song, mảnh k)
  ... merge <bộ>  (gộp mảnh vào tệp chính)
"""
from __future__ import annotations

import json
import os
import sys
import time
import zlib

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
MODEL = os.path.join(ROOT, ".tmp_research", "models", "dnsmos", "sig_bak_ovr.onnx")
V6 = os.path.join(ROOT, "data_labels", "v6")
RES = os.path.join(ROOT, ".tmp_v6", "results")
SR, INPUT_LENGTH = 16000, 9.01
# đa thức P.835 thường (is_personalized_MOS = False) của dnsmos_local.py
P_SIG = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
P_BAK = np.poly1d([-0.13166888, 1.60915514, -0.39604546])
P_OVR = np.poly1d([-0.06766283, 1.11546468, 0.04602535])


def phien():
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    return ort.InferenceSession(MODEL, sess_options=so, providers=["CPUExecutionProvider"])


def chia_cua_so(audio: np.ndarray) -> tuple[np.ndarray, list]:
    """Như dnsmos_local.ComputeScore.__call__: lặp cho đủ 9,01 s; trả (audio đã lặp, các cửa sổ không bị bỏ)."""
    fs = SR
    len_samples = int(INPUT_LENGTH * fs)
    while len(audio) < len_samples:
        audio = np.append(audio, audio)
    num_hops = int(np.floor(len(audio) / fs) - INPUT_LENGTH) + 1
    segs = []
    for idx in range(num_hops):
        seg = audio[int(idx * fs): int((idx + INPUT_LENGTH) * fs)]
        if len(seg) < len_samples:
            continue
        segs.append(seg)
    return audio, segs


def diem(sess, audio: np.ndarray) -> dict:
    """audio: float, 16 kHz, mono (như sf.read). Trả số thô và số đã qua đa thức, trung bình theo cửa sổ."""
    assert audio.ndim == 1, "chỉ nhận mono"
    _, segs = chia_cua_so(audio)
    assert segs, "không có cửa sổ nào"
    raw = np.array([sess.run(None, {"input_1": np.array(s).astype("float32")[np.newaxis, :]})[0][0] for s in segs], dtype=np.float64)
    sig, bak, ovr = raw[:, 0], raw[:, 1], raw[:, 2]
    return {"hops": len(segs), "sig_raw": float(sig.mean()), "bak_raw": float(bak.mean()), "ovr_raw": float(ovr.mean()),
            "sig": float(P_SIG(sig).mean()), "bak": float(P_BAK(bak).mean()), "ovr": float(P_OVR(ovr).mean())}


def doc_tep(path: str) -> tuple[np.ndarray, float]:
    import soundfile as sf
    a, fs = sf.read(path)
    assert fs == SR and a.ndim == 1, f"{path}: cần 16 kHz mono, có {fs} Hz, {a.shape}"
    return a, len(a) / fs


def fold(base: str) -> int:
    return zlib.crc32(base.encode()) % 5


def danh_sach(bo: str) -> list:
    """Tệp cần đo: v4 → fold ≤ 2 · v5 → cả bộ (báo cáo, lạc quan) · tunhien_v1 → fold ≤ 2 và mong_doi accept."""
    c = json.load(open(os.path.join(V6, bo, "cases.json"), encoding="utf-8"))
    c = c if isinstance(c, list) else c["cases"]
    if bo == "p1_dieukien_v4":
        c = [x for x in c if fold(x["base"]) <= 2]
    elif bo == "p1_tunhien_v1":
        c = [x for x in c if fold(x["base"]) <= 2 and x["mong_doi"] == "accept"]
    return sorted(x["file"] for x in c)


def cache_path(bo: str) -> str:
    return os.path.join(RES, f"q3011_dnsmos_{bo}.jsonl")


def doc_cache(path: str) -> dict:
    out = {}
    if os.path.exists(path):
        for l in open(path, encoding="utf-8"):
            try:
                r = json.loads(l)
                out[r["file"]] = r
            except (ValueError, KeyError):
                continue                                   # dòng hỏng (bị ngắt giữa chừng)
    return out


def doc_cache_all(bo: str) -> dict:
    """Tệp chính + các mảnh `.s<k>of<n>.jsonl` (chạy song song nhiều tiến trình, mỗi tiến trình một mảnh)."""
    import glob
    out = {}
    for p in [cache_path(bo)] + sorted(glob.glob(cache_path(bo)[:-6] + ".s*of*.jsonl")):
        out.update(doc_cache(p))
    return out


def chay(bo: str, k: int = 0, n: int = 1) -> None:
    """n > 1: tiến trình k lo các tệp có chỉ số ≡ k (mod n) trong danh sách đầy đủ, ghi vào mảnh riêng (không ghi chung một tệp)."""
    fs = danh_sach(bo)
    p = cache_path(bo) if n == 1 else cache_path(bo)[:-6] + f".s{k}of{n}.jsonl"
    xong = doc_cache_all(bo)
    todo = [f for i, f in enumerate(fs) if i % n == k and f not in xong]    # chia theo chỉ số trong danh sách ĐẦY ĐỦ (không theo phần còn thiếu, vì nó đổi khi các mảnh khác ghi)
    print(f"{bo}: {len(fs)} tệp, đã có {len(xong)}, mảnh {k}/{n} làm {len(todo)}", flush=True)
    if not todo:
        return
    sess, t0 = phien(), time.time()
    with open(p, "a", encoding="utf-8") as fh:
        for i, f in enumerate(todo, 1):
            a, dur = doc_tep(os.path.join(V6, bo, f))
            fh.write(json.dumps({"file": f, "dur_s": round(dur, 2), **diem(sess, a)}) + "\n")
            fh.flush()
            if i % 200 == 0:
                print(f"  {i}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    print("xong", round(time.time() - t0), "s", flush=True)


def gop_manh(bo: str) -> None:
    """Chép các bản ghi còn thiếu từ mảnh vào tệp chính (mảnh giữ nguyên)."""
    p = cache_path(bo)
    co = doc_cache(p)
    moi = [r for f, r in doc_cache_all(bo).items() if f not in co]
    if os.path.exists(p) and os.path.getsize(p) and not open(p, "rb").read().endswith(b"\n"):
        open(p, "a", encoding="utf-8").write("\n")                  # dòng cuối bị ngắt: tách ra khỏi dòng mới
    with open(p, "a", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in moi)
    print(f"{bo}: thêm {len(moi)}, tổng {len(doc_cache(p))}")


def selftest() -> None:
    # đa thức: p_bak(3) = -0,13166888·9 + 1,60915514·3 − 0,39604546
    assert abs(P_BAK(3.0) - (-0.13166888 * 9 + 1.60915514 * 3 - 0.39604546)) < 1e-9
    # cửa sổ: 9,01 s → 1 hop; 10,5 s → 1 (floor(10,5) − 9,01 = 0,99); 11 s → 2; hop ≥ 7 bị bỏ do lỗi làm tròn của repo (đã chép)
    n = lambda s: len(chia_cua_so(np.zeros(int(s * SR)))[1])  # noqa: E731
    assert n(9.01) == 1 and n(10.5) == 1 and n(11.0) == 2 and n(5.0) == 1, (n(9.01), n(10.5), n(11.0), n(5.0))
    assert n(16.0) == 7 and n(30.0) == 7, (n(16.0), n(30.0))
    assert len(chia_cua_so(np.zeros(5 * SR))[0]) == 10 * SR          # 5 s → lặp đôi → 10 s
    assert all(len(s) == int(INPUT_LENGTH * SR) for s in chia_cua_so(np.zeros(30 * SR))[1])
    assert os.path.exists(MODEL), MODEL
    import hashlib
    assert hashlib.sha256(open(MODEL, "rb").read()).hexdigest() == "269fbebdb513aa23cddfbb593542ecc540284a91849ac50516870e1ac78f6edd"
    s = phien()
    rng = np.random.default_rng(0)
    x = rng.standard_normal(12 * SR) * 0.05
    r1, r2 = diem(s, x), diem(s, x)
    assert r1 == r2, "không tất định"
    assert all(np.isfinite(v) for v in r1.values()) and r1["hops"] == 3
    r3 = diem(s, x[: 4 * SR])                                          # tệp ngắn: lặp 4→8→16 s, 7 hop
    assert r3["hops"] == 7
    # cache: dòng hỏng bị bỏ
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        q = os.path.join(d, "c.jsonl")
        open(q, "w", encoding="utf-8").write('{"file": "a", "bak": 1}\n{"file": "b", "ba')
        assert list(doc_cache(q)) == ["a"]
    print("selftest dnsmos_3011: ĐẠT")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:2] == ["selftest"]:
        selftest()
    elif sys.argv[1:2] == ["run"] and len(sys.argv) in (3, 5):
        chay(sys.argv[2], *map(int, sys.argv[3:5]))
    elif sys.argv[1:2] == ["merge"] and len(sys.argv) == 3:
        gop_manh(sys.argv[2])
    else:
        raise SystemExit(__doc__)
