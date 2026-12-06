# -*- coding: utf-8 -*-
"""Hàng 16 «Loại âm thanh» (NHAT_KY 2.53): EfficientAT mn10_as (MIT) nhúng → hồi quy logistic 4 lớp loi / doc / hat / nhac.
  loi  = lời tự nhiên: p1_tunhien_v2 fold dev, nhận (kênh không xuất hiện ở bất kỳ bộ chấm nào, kể cả p1_tunhien_v1)
  doc  = đọc / phát thanh: MUSAN speech (librivox, us-gov), giấy phép cho phép
  hat  = hát: VocalSet (CC BY 4.0) + MUSAN music có lời (Y)
  nhac = nhạc không lời: MUSAN music (N)
Bỏ mọi tệp, kênh YouTube, ca sĩ VocalSet, nghệ sĩ MUSAN có trong nguồn của các bộ chấm (k1axes/p1_v1, p1_tunhien_v1, p1_nguoi_v1,
p1_noichong_v2, p1_loai_v1, p1_k1bosung_v1). Ngưỡng t chọn trên CV theo nhóm (người / ca sĩ / nghệ sĩ / tệp), KHÔNG trên bộ chấm.

  .venv/Scripts/python.exe experts/P1/coverage/loai16_efat.py ds       (máy nhà, chỉ đọc) → loai16_ds_3011.json cạnh tệp này
  python experts/P1/coverage/loai16_efat.py emb                         (GPU) → <RES>/loai16/emb.npz
  python experts/P1/coverage/loai16_efat.py train                       → <RES>/loai16/lr.npz + CHON_LOAI16.md / chon.json
  python experts/P1/coverage/loai16_efat.py selftest
EfficientAT: mã ở <P1_MODELS>/EfficientAT (git clone fschmid56/EfficientAT), trọng số mn10_as tự tải vào resources/ của repo.
"""
from __future__ import annotations

import collections
import glob
import json
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path[:0] = [ROOT, HERE, os.path.join(ROOT, "experts", "P1", "build_cond")]
V6 = os.path.join(ROOT, "data_labels", "v6")
RES = os.path.join(ROOT, ".tmp_v6", "results", "loai16_v2")    # v2: train lại sau khi sửa _cua_so (2.131); loai16/ là bản cũ, giữ nguyên
DS = os.path.join(HERE, "loai16_ds_3011.json")
MODELS = os.environ.get("P1_MODELS", os.path.join(ROOT, ".tmp_research", "models"))
LOP = ("loi", "doc", "hat", "nhac")
SEED, CAP, CROP_S, MAX_WIN = 3011, 200, 10.0, 6
BO_CHAM = ("k1axes/p1_v1", "p1_tunhien_v1", "p1_nguoi_v1", "p1_noichong_v2", "p1_loai_v1", "p1_k1bosung_v1")
OAN_MAX = 0.01                                            # luật chọn t (chốt trước): chặn oan OOF trên tệp «loi» ≤ 1 %, t nhỏ nhất
_C: dict = {}


# ------------------------------------------------------------------ danh sách train (máy nhà)
def _gom(o, paths: set, ids: set) -> None:
    """Đi qua JSON: gom mọi chuỗi giống đường dẫn dữ liệu và mọi định danh người (yt: / vocalset: / celeb:)."""
    if isinstance(o, dict):
        for v in o.values():
            _gom(v, paths, ids)
    elif isinstance(o, list):
        for v in o:
            _gom(v, paths, ids)
    elif isinstance(o, str):
        s = o.replace(chr(92), "/")
        if s.startswith(("yt:", "vocalset:", "celeb:")):
            ids.add(s)
        elif s.endswith((".wav", ".flac", ".mp3")) and "/" in s:
            paths.add(os.path.basename(s))


def da_dung() -> tuple:
    paths, ids = set(), set()
    for b in BO_CHAM:
        for f in ("provenance.jsonl", "goc.json", "manifest.json", "cases.json"):
            p = os.path.join(V6, b, f)
            if not os.path.exists(p):
                continue
            if p.endswith(".jsonl"):
                for line in open(p, encoding="utf-8"):
                    _gom(json.loads(line), paths, ids)
            else:
                _gom(json.load(open(p, encoding="utf-8")), paths, ids)
    return paths, ids


def _rel(p: str) -> str:
    return os.path.relpath(p, ROOT).replace(chr(92), "/")


def _nghe_si_musan() -> dict:
    out = {}
    for ann in glob.glob(os.path.join(ROOT, "data", "p1_raw", "musan", "musan", "music", "*", "ANNOTATIONS")):
        for line in open(ann, encoding="utf-8", errors="replace"):
            f = line.split()
            if len(f) >= 4:
                out[f[0]] = f[3]
    return out


def ds() -> None:
    import dung_bo as D
    from cham_dieu_kien import fold
    if os.path.exists(DS):
        raise SystemExit(f"Đã có {DS}; không ghi đè")
    paths, ids = da_dung()
    rng = random.Random(SEED)
    rows = []
    nat = os.path.join(V6, "p1_tunhien_v2")
    for c in json.load(open(os.path.join(nat, "cases.json"), encoding="utf-8")):
        if c["mong_doi"] == "accept" and fold(c["base"]) <= 2 and c["base"] not in ids and os.path.basename(c["file"]) not in paths:
            rows.append({"path": _rel(os.path.join(nat, c["file"])), "nhan": "loi", "nhom": c["base"], "giay_phep": "YouTube CC BY"})
    for p in D.musan_pool("speech", 8.0):
        if os.path.basename(p["path"]) not in paths:
            rows.append({"path": _rel(p["path"]), "nhan": "doc", "nhom": "musan:" + os.path.basename(p["path"])[:-4], "giay_phep": p["license"]})
    ns = _nghe_si_musan()                                     # nhạc / hát: bỏ TỆP đã dùng (lộ trình 2.53); CV theo nghệ sĩ / ca sĩ.
    for p in D.musan_pool("music", 8.0):                      # cả 20 ca sĩ VocalSet có trong p1_loai_v1 → ô trùng người báo hai cách đếm
        b = os.path.basename(p["path"])[:-4]
        if b + ".wav" not in paths and p["ann"] in ("Y", "N"):
            rows.append({"path": _rel(p["path"]), "nhan": "hat" if p["ann"] == "Y" else "nhac", "nhom": "nghe_si:" + ns.get(b, b),
                         "giay_phep": p["license"]})
    vs = os.path.join(ROOT, "data", "p1_raw", "vocalset_2811", "VocalSet", "FULL")
    for w in sorted(glob.glob(os.path.join(vs, "*", "**", "*.wav"), recursive=True)):
        r = os.path.relpath(w, vs).replace(chr(92), "/").split("/")
        if r[1] != "excerpts" and os.path.basename(w) not in paths:   # excerpts/ = nguồn của p1_loai_v1: bỏ cả thư mục
            rows.append({"path": _rel(w), "nhan": "hat", "nhom": "vocalset:" + r[0], "giay_phep": "CC BY 4.0 (VocalSet)"})
    out = []                                                  # trần CAP tệp mỗi lớp, rải đều theo nhóm
    for lop in LOP:
        g = collections.defaultdict(list)
        for r in rows:
            if r["nhan"] == lop:
                g[r["nhom"]].append(r)
        for v in g.values():
            rng.shuffle(v)
        keys, pick = sorted(g), []
        while len(pick) < CAP and any(g[k] for k in keys):
            for k in keys:
                if g[k] and len(pick) < CAP:
                    pick.append(g[k].pop())
        out += pick
    c = collections.Counter((r["nhan"]) for r in out)
    nh = {lop: len({r["nhom"] for r in out if r["nhan"] == lop}) for lop in LOP}
    json.dump({"seed": SEED, "cap": CAP, "bo_cham_loai_tru": BO_CHAM, "so_tep_da_dung_loai_tru": len(paths), "so_nguoi_loai_tru": len(ids),
               "tep": out}, open(DS, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print(f"{len(out)} tệp → {DS}\nlớp: {dict(c)}\nsố nhóm: {nh}")


# ------------------------------------------------------------------ EfficientAT
def _efat():
    if "m" not in _C:
        import torch
        E = os.path.join(MODELS, "EfficientAT")
        sys.path.insert(0, E)
        cwd = os.getcwd()
        os.chdir(E)                    # mã EfficientAT mở metadata/ và resources/ theo đường dẫn tương đối với thư mục làm việc
        try:
            from models.mn.model import get_model
            from models.preprocess import AugmentMelSTFT
            dev = "cuda" if torch.cuda.is_available() and os.environ.get("K1_GPU") == "1" else "cpu"
            m = get_model(width_mult=1.0, pretrained_name="mn10_as").to(dev).eval()
        finally:
            os.chdir(cwd)
        mel = AugmentMelSTFT(n_mels=128, sr=32000, win_length=800, hopsize=320).to(dev).eval()
        _C["m"] = (m, mel, dev)
    return _C["m"]


def _cua_so(n: int, sr: int, k: int) -> list:
    """Điểm đầu các cửa sổ CROP_S rải đều, tối đa k, PHỦ hết tệp (làm tròn lên: tệp 10–20 s có 2 cửa sổ đầu / cuối).
    Bản cũ dùng n // w nên tệp 10–20 s chỉ xem 10 s đầu (NHAT_KY_P1 2.76, sửa 2.131)."""
    w = int(CROP_S * sr)
    if n <= w:
        return [0]
    return sorted({int(s) for s in np.linspace(0, n - w, min(k, -(-n // w)))})


def vector(y16: np.ndarray, k: int = MAX_WIN) -> np.ndarray:
    """Vector đặc trưng EfficientAT của từng cửa sổ 10 s rải đều (tối đa k) → (số cửa sổ, chiều), tín hiệu mono 16 kHz.
    Nâng lên 32 kHz sau khi đã ở 16 kHz (train và dùng cùng một đường: không có nội dung > 8 kHz)."""
    import soxr
    import torch
    m, mel, dev = _efat()
    x = soxr.resample(np.asarray(y16, np.float32), 16000, 32000)
    w = int(CROP_S * 32000)
    fs = []
    with torch.no_grad():
        for s in _cua_so(len(x), 32000, k):
            seg = torch.from_numpy(x[s:s + w])[None].to(dev)
            _, f = m(mel(seg).unsqueeze(0))
            fs.append(f[0].float().cpu().numpy())
    return np.stack(fs)


def _doc16(path: str) -> np.ndarray:
    import soundfile as sf
    import soxr
    if not os.path.exists(path) and os.path.exists(path[:-4] + ".flac"):   # gói C chở dạng FLAC (nén không mất mát)
        path = path[:-4] + ".flac"
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(1)
    return y if sr == 16000 else soxr.resample(y, sr, 16000)


def emb() -> None:
    os.makedirs(RES, exist_ok=True)
    out = os.path.join(RES, "emb.npz")
    if os.path.exists(out):
        raise SystemExit(f"Đã có {out}")
    tep = json.load(open(DS, encoding="utf-8"))["tep"]
    X, y, g, f = [], [], [], []
    for i, r in enumerate(tep):
        x = _doc16(os.path.join(ROOT, r["path"]))
        for s in _cua_so(len(x), 16000, 3):                       # ≤ 3 đoạn 10 s mỗi tệp, cùng nhóm → CV không rò
            X.append(vector(x[s:s + int(CROP_S * 16000)], 1)[0])
            y.append(LOP.index(r["nhan"]))
            g.append(r["nhom"])
            f.append(r["path"])
        if i % 100 == 0:
            print(i, len(tep), r["path"], flush=True)
    np.savez(out, X=np.array(X, np.float32), y=np.array(y), g=np.array(g), f=np.array(f))


# ------------------------------------------------------------------ train
def _khop(X, y, C: float):
    from sklearn.linear_model import LogisticRegression
    mu, sd = X.mean(0), X.std(0) + 1e-6
    lr = LogisticRegression(C=C, max_iter=3000).fit((X - mu) / sd, y)
    return {"mu": mu, "sd": sd, "coef": lr.coef_, "b": lr.intercept_, "classes": lr.classes_}


def _du(p: dict, X) -> np.ndarray:
    z = ((X - p["mu"]) / p["sd"]) @ p["coef"].T + p["b"]
    if z.shape[1] == 1:                                   # sklearn 2 lớp: một hàng hệ số cho lớp dương
        z = np.c_[np.zeros(len(z)), z[:, 0]]
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def _chon_t(s: np.ndarray, la_loi: np.ndarray, muc: np.ndarray) -> tuple:
    """t nhỏ nhất trên lưới 0,30–0,95 có chặn oan (s > t trên tệp loi) ≤ OAN_MAX; trả (t, oan, bắt trên tệp đích)."""
    for t in np.round(np.arange(0.30, 0.951, 0.05), 2):
        oan = float(np.mean(s[la_loi] > t))
        if oan <= OAN_MAX:
            return float(t), oan, float(np.mean(s[muc] > t))
    return 0.95, float(np.mean(s[la_loi] > 0.95)), float(np.mean(s[muc] > 0.95))   # KHÔNG đạt ≤ OAN_MAX: train() ghi «dat»: False


def train() -> None:
    from sklearn.metrics import log_loss
    from sklearn.model_selection import GroupKFold
    d = np.load(os.path.join(RES, "emb.npz"))
    X, y, g, f = d["X"], d["y"], d["g"], d["f"]
    cv = list(GroupKFold(5).split(X, y, g))
    best = None
    for C in (0.01, 0.1, 1.0):
        P = np.zeros((len(y), len(LOP)))
        for tr, ev in cv:
            P[ev] = _du(_khop(X[tr], y[tr], C), X[ev])
        ll = log_loss(y, P, labels=range(len(LOP)))
        print(f"C={C}: log-loss OOF {ll:.4f}", flush=True)
        if best is None or ll < best[0]:
            best = (ll, C, P)
    ll, C, P = best
    tep = sorted(set(f))                                           # gộp đoạn → tệp (trung bình xác suất)
    idx = {t: i for i, t in enumerate(tep)}
    Pf, yf = np.zeros((len(tep), len(LOP))), np.zeros(len(tep), int)
    for i, t in enumerate(f):
        Pf[idx[t]] += P[i]
        yf[idx[t]] = y[i]
    Pf /= Pf.sum(1, keepdims=True)
    la_loi = yf == 0
    kq = {}
    for v, lop in (("m", (2, 3)), ("d", (1, 2, 3))):
        s = Pf[:, list(lop)].sum(1)
        t, oan, bat = _chon_t(s, la_loi, np.isin(yf, lop))
        kq[v] = {"t": t, "dat_oan_max": oan <= OAN_MAX, "oan_loi": oan, "bat": bat, "n_loi": int(la_loi.sum()), "n_dich": int(np.isin(yf, lop).sum()),
                 "bat_theo_lop": {LOP[k]: float(np.mean(s[yf == k] > t)) for k in lop}}
    p = _khop(X, y, C)
    np.savez(os.path.join(RES, "lr.npz"), **p)
    json.dump({"C": C, "logloss_oof": ll, "chon": kq, "n_doan": len(y), "n_tep": len(tep), "luat": f"t nhỏ nhất có chặn oan OOF ≤ {OAN_MAX}"},
              open(os.path.join(RES, "chon.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    L = [f"# Hàng 16 · EfficientAT mn10_as + logistic (CV 5 phần theo nhóm, {len(tep)} tệp, {len(y)} đoạn)", "", f"- C = {C}, log-loss OOF {ll:.4f}"]
    L += [f"- {v}: t = {r['t']} · chặn oan OOF trên lời {100 * r['oan_loi']:.1f} % ({r['n_loi']} tệp) · bắt {100 * r['bat']:.1f} % ({r['n_dich']} tệp) · "
          + ", ".join(f"{k} {100 * x:.0f} %" for k, x in r["bat_theo_lop"].items()) for v, r in kq.items()]
    open(os.path.join(RES, "CHON_LOAI16.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def xac_suat(y16: np.ndarray) -> dict:
    """{lớp: xác suất} cho tín hiệu mono 16 kHz (dùng trong ứng viên L16 của uv_3011)."""
    if "lr" not in _C:
        _C["lr"] = dict(np.load(os.path.join(RES, "lr.npz")))
    p = _du(_C["lr"], vector(y16)).mean(0)                 # trung bình xác suất theo cửa sổ = cách gộp đoạn → tệp khi chọn t (train)
    return {LOP[int(c)]: float(v) for c, v in zip(_C["lr"]["classes"], p)}


def selftest() -> None:
    rng = np.random.default_rng(0)
    X = np.r_[rng.normal(0, 1, (60, 5)), rng.normal(3, 1, (60, 5))]
    y = np.r_[np.zeros(60, int), np.ones(60, int)]
    p = _khop(X, y, 1.0)
    assert (_du(p, X).argmax(1) == y).mean() > 0.95
    s = np.r_[np.full(99, 0.1), [0.5], np.full(50, 0.9)]
    la = np.r_[np.ones(100, bool), np.zeros(50, bool)]
    t, oan, bat = _chon_t(s, la, ~la)
    assert t == 0.3 and oan == 0.01 and bat == 1.0, (t, oan, bat)
    assert _cua_so(100, 10, 6) == [0] and _cua_so(1000, 10, 3) == [0, 450, 900]
    assert _cua_so(150, 10, 6) == [0, 50] and _cua_so(250, 10, 6) == [0, 75, 150], "tệp 10–30 s phải phủ hết"
    a, b = set(), set()
    _gom({"x": [{"path": "data/p1_raw/a/b.wav", "person": "yt:UC1"}], "y": "vocalset:female1"}, a, b)
    assert a == {"b.wav"} and b == {"yt:UC1", "vocalset:female1"}
    print("loai16_efat selftest đạt")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"ds": ds, "emb": emb, "train": train, "selftest": selftest}[sys.argv[1]]()
