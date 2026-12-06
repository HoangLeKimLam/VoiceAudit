# -*- coding: utf-8 -*-
"""Đóng gói EfficientAT mn10_as (MIT) cho sản phẩm (hàng 16 L16m + hàng 17, NHAT_KY_P1 2.132).
Sản phẩm (.venv) không có torchvision, và xuất ONNX cần gói `onnx` (chưa có, phải tải → hỏi Huấn). Nên: lưu phần MẠNG dạng TorchScript
(torch.jit.trace; chạy bằng torch của .venv, không cần torchvision / mã EfficientAT lúc chạy); phần mel (AugmentMelSTFT, preprocess.py
của EfficientAT, chỉ cần torch + torchaudio) chép vào sản phẩm.
Bước xuất chạy trong D:/venv_k1gpu (có torchvision để nạp mạng gốc), CPU; bước so chạy trong .venv (môi trường sản phẩm).

  D:/venv_k1gpu/Scripts/python.exe experts/P1/coverage/xuat_efat_ts.py xuat   → <MODELS>/efficientat-mn10_as-ts/mn10_as.ts.pt (không ghi đè)
  D:/venv_k1gpu/Scripts/python.exe experts/P1/coverage/xuat_efat_ts.py goc    → <RES>/efat_goc.npz: đầu ra mạng gốc trên cửa sổ tệp thật
  .venv/Scripts/python.exe experts/P1/coverage/xuat_efat_ts.py so             so bản TorchScript (.venv) với efat_goc.npz
"""
from __future__ import annotations

import glob
import hashlib
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import loai16_efat as L  # noqa: E402

OUT = os.path.join(L.MODELS, "efficientat-mn10_as-ts", "mn10_as.ts.pt")
GOC = os.path.join(L.ROOT, ".tmp_v6", "results", "efat_goc.npz")


def _mel():
    """AugmentMelSTFT y như L._efat (eval: không tăng cường), nạp từ preprocess.py của EfficientAT (chỉ torch + torchaudio)."""
    import importlib.util
    sp = importlib.util.spec_from_file_location("efat_pre", os.path.join(L.MODELS, "EfficientAT", "models", "preprocess.py"))
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod.AugmentMelSTFT(n_mels=128, sr=32000, win_length=800, hopsize=320).eval()


def _cua_so_mau() -> list:
    """Đoạn 10 s và 3,2 s ở 32 kHz từ 12 tệp thật (cố định)."""
    import soxr
    tep = sorted(glob.glob(os.path.join(L.V6, "p1_tunhien_v1", "*", "*.wav")))[::97][:12]
    out = []
    for f in tep:
        x = soxr.resample(L._doc16(f), 16000, 32000).astype(np.float32)
        out += [x[:320000], x[:102400]]
    return out


def xuat() -> None:
    import torch
    if os.path.exists(OUT):
        raise SystemExit(f"Đã có {OUT}")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    m = L._efat()[0]
    with torch.no_grad():
        ts = torch.jit.trace(m, torch.randn(1, 1, 128, 1001), check_inputs=[(torch.randn(1, 1, 128, 321),)])
    ts.save(OUT)
    print("xong", OUT, os.path.getsize(OUT), "byte · sha256", hashlib.sha256(open(OUT, "rb").read()).hexdigest())


def goc() -> None:
    import torch
    m, mel, _ = L._efat()
    R = []
    with torch.no_grad():
        for seg in _cua_so_mau():
            lg, ft = m(mel(torch.from_numpy(seg)[None]).unsqueeze(0))
            R.append(np.r_[lg[0].numpy(), ft[0].numpy()])
    np.savez(GOC, R=np.array(R, np.float32))
    print("xong", GOC, len(R))


def so() -> None:
    """Sai lệch giữa mạng gốc (venv_k1gpu, torch 2.11) và TorchScript + mel chép (.venv, torch 2.14)."""
    import torch
    ts, mel = torch.jit.load(OUT).eval(), _mel()
    R = np.load(GOC)["R"]
    worst = np.zeros(3)
    with torch.no_grad():
        for seg, r in zip(_cua_so_mau(), R):
            lg, ft = ts(mel(torch.from_numpy(seg)[None]).unsqueeze(0))
            lg, ft = lg[0].numpy(), ft[0].numpy()
            sg = np.abs(1 / (1 + np.exp(-lg)) - 1 / (1 + np.exp(-r[:527]))).max()
            worst = np.maximum(worst, [np.abs(lg - r[:527]).max(), np.abs(ft - r[527:]).max(), sg])
    print(f"{len(R)} đoạn · sai lệch lớn nhất: logits {worst[0]:.2e} · đặc trưng {worst[1]:.2e} · sigmoid {worst[2]:.2e}")
    assert worst[2] < 1e-4, "TorchScript (.venv) lệch mạng gốc"


def goi() -> None:
    """LR cho vaudit/efat.py, cạnh mạng TorchScript (không ghi đè):
    loai16_lr.npz  ← RES/loai16_v2/lr.npz + t L16m (chon.json, luật 2.131);
    kieunoi17_lr.npz ← chuẩn hoá + LR (C = 1) khớp trên fold dev của RES/kieunoi17_v2/diem.npz, t_lr đã chốt 2.79 (kieunoi17_efat.CHON)."""
    import json
    import kieunoi17_efat as K
    d = os.path.dirname(OUT)
    a, b = os.path.join(d, "loai16_lr.npz"), os.path.join(d, "kieunoi17_lr.npz")
    if os.path.exists(a) or os.path.exists(b):
        raise SystemExit(f"Đã có LR trong {d}")
    p = dict(np.load(os.path.join(L.RES, "lr.npz")))
    t16 = json.load(open(os.path.join(L.RES, "chon.json"), encoding="utf-8"))["chon"]["m"]["t"]
    np.savez(a, mu=p["mu"], sd=p["sd"], coef=p["coef"], b=p["b"], lop=np.array([L.LOP[int(c)] for c in p["classes"]]), t=t16)
    P, F, meta = K._nap()
    dev = np.array([K.fold(x["base"]) <= 2 for x in meta])
    m = K._lr_fit(F[dev], np.array([x["ca"] in K.DUONG for x in meta])[dev])
    sc, lr = m.steps[0][1], m.steps[1][1]
    np.savez(b, mean=sc.mean_, scale=sc.scale_, coef=lr.coef_[0], b=lr.intercept_[0], t=json.load(open(K.CHON, encoding="utf-8"))["t_lr"])
    for f in (a, b):
        print(f, os.path.getsize(f), "byte · sha256", hashlib.sha256(open(f, "rb").read()).hexdigest())


KHOP = os.path.join(L.ROOT, ".tmp_v6", "results", "efat_khop_goc.json")


def khop_goc() -> None:
    """(venv_k1gpu) điểm của mã nghiên cứu trên 24 tệp: P(hát + nhạc) = L.xac_suat; điểm hàng 17 = LR khớp lại như kieunoi17_efat.test."""
    import json
    import kieunoi17_efat as K
    P, F, meta = K._nap()
    dev = np.array([K.fold(x["base"]) <= 2 for x in meta])
    m = K._lr_fit(F[dev], np.array([x["ca"] in K.DUONG for x in meta])[dev])
    tep = sorted(glob.glob(os.path.join(L.V6, "p1_tunhien_v1", "*", "*.wav")))[::53][:16] + \
        sorted(glob.glob(os.path.join(L.V6, "p1_kieunoi_en_v1", "**", "*.wav"), recursive=True))[::29][:8]
    out = {}
    for f in tep:
        y = L._doc16(f)
        p = L.xac_suat(y)
        out[f] = (p["hat"] + p["nhac"], float(m.predict_proba(K._mot_y(y)[1][None])[0, 1]))
    json.dump(out, open(KHOP, "w", encoding="utf-8"), indent=0)
    print("xong", len(out))


def khop() -> None:
    """(.venv) vaudit.efat so với khop_goc: sai lệch lớn nhất của hai điểm."""
    import json
    sys.path.insert(0, L.ROOT)
    from vaudit import efat
    g = json.load(open(KHOP, encoding="utf-8"))
    w16 = w17 = 0.0
    for f, (s16, s17) in g.items():
        d = efat.diem(efat.dac_trung(L._doc16(f)))
        w16, w17 = max(w16, abs(d["p_hat_nhac"] - s16)), max(w17, abs(d["k17"] - s17))
    print(f"{len(g)} tệp · |Δ P(hát + nhạc)| lớn nhất {w16:.2e} · |Δ điểm hàng 17| lớn nhất {w17:.2e}")
    assert w16 < 1e-4 and w17 < 1e-4, "vaudit.efat lệch mã nghiên cứu"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"xuat": xuat, "goc": goc, "so": so, "goi": goi, "khop_goc": khop_goc, "khop": khop}[sys.argv[1]]()
