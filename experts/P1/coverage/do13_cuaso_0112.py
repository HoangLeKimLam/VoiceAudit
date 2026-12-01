# -*- coding: utf-8 -*-
"""Hàng 13: X4 theo cửa sổ 2 s (bước 1 s), điểm tệp = trung vị cửa sổ có lời — phần dev, luật chốt trước NHAT_KY_P1 2.116.

  .venv/Scripts/python.exe experts/P1/coverage/do13_cuaso_0112.py nhan          → .tmp_v6/x4cs13/{ds.json, nhan.jsonl}   (CPU)
  D:/venv_gpu/Scripts/python.exe -I experts/P1/coverage/do13_cuaso_0112.py vec  → .tmp_v6/x4cs13/vec_<bo>.npz           (GPU, TF32 tắt)
  .venv/Scripts/python.exe experts/P1/coverage/do13_cuaso_0112.py cham          → .tmp_v6/results/DO13_CUASO_0112.md     (CPU, BLAS 1 luồng)
  .venv/Scripts/python.exe experts/P1/coverage/do13_cuaso_0112.py selftest
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
BC = os.path.join(ROOT, "experts", "P1", "build_cond")
V6 = os.path.join(ROOT, "data_labels", "v6")
KHO = os.path.join(ROOT, ".tmp_v6", "x4cs13")
SR, WIN, HOP, KH = 16000, 2.0, 1.0, 0.03          # cửa sổ 2 s, bước 1 s; khung VAD K1 30 ms
V4, V4B, NAT = "p1_dieukien_v4", "p1_dieukien_v4b", "p1_tunhien_v1"
sys.path.insert(0, BC)
sys.path.insert(0, ROOT)


def bat_dau(dur: float) -> list:
    """Mốc đầu các cửa sổ 2 s, bước 1 s; tệp < 2 s: một cửa sổ cả tệp."""
    return [float(t) for t in np.arange(0.0, max(dur - WIN, 0.0) + 1e-9, HOP)]


def ti_le_loi(y: np.ndarray, ts: list) -> list:
    """Phần khung 30 ms là lời (k1.speech_mask) trong mỗi cửa sổ."""
    from vaudit import k1
    m = k1.speech_mask(k1.frame_db(np.asarray(y, np.float32)))[0]
    return [round(float(m[int(t / KH):int((t + WIN) / KH)].mean()) if int((t + WIN) / KH) > int(t / KH) else 0.0, 3) for t in ts]


def nang_luong_cs(x: np.ndarray, ts: list) -> np.ndarray:
    c = np.r_[0.0, np.cumsum(x * x)]
    return np.array([c[min(len(x), int((t + WIN) * SR))] - c[int(t * SR)] for t in ts])


# ----------------------------------------------------------------------------- bước 1: nhãn cửa sổ (CPU)
def nhan_tep(path: str, p: dict, ca: str) -> dict:
    """SNR_w tham chiếu (2.116) + phần lời tham chiếu của mỗi cửa sổ; lech = SNR cả tệp từ phép tách − số đã lưu."""
    import soundfile as sf
    import dung_bo as D
    import dung_bo_v3 as B3
    y, sr = sf.read(path, dtype="float64")
    assert sr == SR and y.ndim == 1, (path, sr, y.shape)
    ts, san = bat_dau(len(y) / SR), p["tham_so"]["san_a_db"]
    if ca == "goc" or ca.startswith("vang."):
        return {"t": ts, "snr_w": [round(san, 3)] * len(ts), "loi_ref": ti_le_loi(y, ts), "lech": None}
    s = D.load(os.path.join(ROOT, p["goc"]["path"]))[:len(y)]
    s = np.r_[s, np.zeros(len(y) - len(s))]
    ref = float(np.dot(y, s) / np.dot(s, s)) * s
    As, An = B3.A(ref), B3.A(y - ref)
    do = 10 * np.log10(np.maximum(nang_luong_cs(As, ts), 1e-30) / np.maximum(nang_luong_cs(An, ts), 1e-30))
    ca_tep = 10 * np.log10(D.energy(As) / max(D.energy(An), 1e-30))
    if ca.startswith("snr_"):
        snr_w, ca_tep = [D.combine_snr(float(d), san) for d in do], D.combine_snr(ca_tep, san) - p["do_lai"]["snr_that_A_db"]
    else:
        nen = p["do_lai"]["nen_A_pct"]
        snr_w, ca_tep = [float(d) for d in do], ca_tep - 10 * np.log10((100 - nen) / nen)
    return {"t": ts, "snr_w": [round(v, 3) for v in snr_w], "loi_ref": ti_le_loi(ref, ts), "lech": round(float(ca_tep), 3)}


def ds() -> dict:
    """{bộ: [tệp]}: v4 / v4b fold 0–2 (huan_luyen.dap_an) và tệp thật accept dev như kiem_x4_that_3011.x4_chan."""
    import cham_v3 as C
    import huan_luyen as H
    import thu_h1_xlsr as X
    from cham_dieu_kien import fold
    from cham_tram import cases_of
    cn, MN = cases_of(NAT), C.gop(NAT)
    acc = [f for f, c in cn.items() if c["mong_doi"] == "accept" and f in MN and fold(c["base"]) <= 2]
    VN, AN, e0n = X.vec(NAT), H.dac_trung(NAT), X.e0_of(NAT)
    e2n = X.e2_of(os.path.join(V6, V4, "_kiem", "du_doan_that_2611.jsonl"))
    return {V4: sorted(H.dap_an(V4)), V4B: sorted(H.dap_an(V4B)), NAT: sorted(f for f in acc if f in VN and f in AN and f in e0n and f in e2n)}


def nhan() -> None:
    from cham_dieu_kien import jl
    from cham_tram import cases_of
    os.makedirs(KHO, exist_ok=True)
    d = ds()
    json.dump(d, open(os.path.join(KHO, "ds.json"), "w", encoding="utf-8"))
    out = os.path.join(KHO, "nhan.jsonl")
    xong = {json.loads(s)["file"] for s in open(out, encoding="utf-8")} if os.path.exists(out) else set()
    with open(out, "a", encoding="utf-8") as fo:
        for bo in (V4, V4B):
            cs = cases_of(bo)
            prov = {p["file"].split(f"{bo}/", 1)[-1]: p for p in jl(os.path.join(V6, bo, "provenance.jsonl"))}
            todo = [f for f in d[bo] if f not in xong]
            print(bo, len(todo), "tệp", flush=True)
            for i, f in enumerate(todo):
                r = nhan_tep(os.path.join(V6, bo, f), prov[f], cs[f]["ca"])
                fo.write(json.dumps({"file": f, "bo": bo, "ca": cs[f]["ca"], **r}, ensure_ascii=False) + "\n")
                if (i + 1) % 200 == 0:
                    print(f"  {i + 1}/{len(todo)}", flush=True)


# ----------------------------------------------------------------------------- bước 2: vector cửa sổ (GPU)
def khung_xlsr(m, fx, y: np.ndarray, X) -> np.ndarray:
    """Đặc trưng từng khung 20 ms, lớp 8 | 12 | 16 nối nhau (T × 3 072); chép cách cắt khúc / bỏ chồng của xlsr_gpu.encode."""
    import torch
    n, L, ov = len(y), int(X.CHUNK_S * SR), int(X.OVL_S * SR)
    starts = list(range(0, max(1, n - ov), L - ov)) or [0]
    rows = []
    for ci, s0 in enumerate(starts):
        seg = y[s0:s0 + L]
        if len(seg) < SR // 2:
            break
        x = fx(seg.astype(np.float32), sampling_rate=SR, return_tensors="pt").input_values.to("cuda")
        with torch.no_grad():
            hs = m(x, output_hidden_states=True).hidden_states
        T = hs[12].shape[1]
        a = 0 if ci == 0 else int(round(ov / 2 / SR / X.DT))
        b = T if ci == len(starts) - 1 or s0 + L >= n else (L - ov) // (SR // 50) + int(round(ov / 2 / SR / X.DT))
        rows.append(np.concatenate([hs[k][0, a:b].float().cpu().numpy() for k in X.LAYERS], axis=1))
    return np.concatenate(rows)


def vec_cs(F: np.ndarray, ts: list) -> np.ndarray:
    """Vector mỗi cửa sổ = [TB, độ lệch] từng lớp (cùng thứ tự vector gộp: TB8, SD8, TB12, SD12, TB16, SD16)."""
    out = []
    for t in ts:
        h = F[int(round(t * 50)):max(int(round((t + WIN) * 50)), int(round(t * 50)) + 1)].astype(np.float64)
        v = []
        for j in range(3):
            g = h[:, 1024 * j:1024 * (j + 1)]
            mu = g.mean(0)
            v += [mu, np.sqrt(np.maximum((g * g).mean(0) - mu * mu, 0.0))]
        out.append(np.concatenate(v))
    return np.array(out, np.float16)


def vec() -> None:
    import torch
    from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
    import xlsr_gpu as X
    sys.stdout.reconfigure(encoding="utf-8")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    fx = AutoFeatureExtractor.from_pretrained(X.NAME)
    m = AutoModelForAudioClassification.from_pretrained(X.NAME).wav2vec2.eval()
    m.encoder.layers = m.encoder.layers[:max(X.LAYERS)]
    m = m.to("cuda")
    for bo, files in json.load(open(os.path.join(KHO, "ds.json"), encoding="utf-8")).items():
        out = os.path.join(KHO, f"vec_{bo}.npz")
        if os.path.exists(out):
            print("đã có", out, flush=True)
            continue
        idx, T0, LOI, XS = [], [], [], []
        for i, f in enumerate(files):
            y = X.tin_hieu(os.path.join(V6, bo, f))
            ts = bat_dau(len(y) / SR)
            XS.append(vec_cs(khung_xlsr(m, fx, y, X), ts))
            idx += [i] * len(ts); T0 += ts; LOI += ti_le_loi(y, ts)
            if (i + 1) % 200 == 0:
                print(f"  {bo} {i + 1}/{len(files)}", flush=True)
        np.savez(out, files=np.array(files), idx=np.array(idx), t=np.array(T0), loi=np.array(LOI, np.float32), X=np.concatenate(XS))
        print(bo, "xong", len(idx), "cửa sổ", flush=True)


def selftest() -> None:
    assert bat_dau(1.5) == [0.0] and bat_dau(4.0) == [0.0, 1.0, 2.0] and bat_dau(4.5) == [0.0, 1.0, 2.0]
    F = np.random.default_rng(0).standard_normal((300, 3072)).astype(np.float32)
    v = vec_cs(F, [0.0, 1.0])
    assert v.shape == (2, 6144) and abs(float(v[0, 0]) - float(F[:100, 0].mean())) < 1e-2
    assert abs(float(v[1, 1024]) - float(F[50:150, 0].std())) < 1e-2
    from cham_dieu_kien import jl
    from cham_tram import cases_of
    cs = cases_of(V4)
    prov = {p["file"].split(f"{V4}/", 1)[-1]: p for p in jl(os.path.join(V6, V4, "provenance.jsonl"))}
    for loai in ("snr_ngat_quang", "snr_quan", "nen_nhac_loa", "goc"):
        f = sorted(x for x in cs if cs[x]["ca"].split(".")[0] == loai)[0]
        r = nhan_tep(os.path.join(V6, V4, f), prov[f], cs[f]["ca"])
        assert r["lech"] is None or abs(r["lech"]) <= 0.3, (f, r["lech"])
        print(f, cs[f]["ca"], "lech", r["lech"], "SNR_w", r["snr_w"][:8], "loi_ref", r["loi_ref"][:8])
    print("selftest ok")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"nhan": nhan, "vec": vec, "selftest": selftest}[sys.argv[1]]()
