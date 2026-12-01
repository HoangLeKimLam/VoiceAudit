# -*- coding: utf-8 -*-
"""Hàng 20, bước 4-5 (NHAT_KY 2.70): tinh chỉnh pyannote segmentation-3.0 (MIT) chỉ cho dòng nói chồng của K1.
Khởi đầu: trọng số PyTorch seg-3.0 có sẵn offline (gói community-1, đã kiểm trùng ONNX sản phẩm: ovft_export_check_3011.py).
Mất mát: powerset (7 lớp) theo từng khung, bất biến hoán vị trên khối 10 s (min trên 6 cách gán A, B vào 3 ô), như pyannote.
Dừng sớm trên dev (fold 2): số quyết định đúng ở ngưỡng 10 % (tỉ lệ chồng tính đúng như k1x.overlap_share, mô hình ứng viên), hoà thì MAE nhỏ hơn.
TF32 tắt. Giờ dừng cứng: --den HH:MM (giờ máy).

  D:/venv_gpu/Scripts/python.exe experts/P1/coverage/ovft_train_3011.py train [--den 02:45] [--bs 16] [--lr 3e-5]
  D:/venv_gpu/Scripts/python.exe experts/P1/coverage/ovft_train_3011.py xuat      (best.pt -> .tmp_research/models/seg30_ovft_3011/model.onnx)
  D:/venv_gpu/Scripts/python.exe experts/P1/coverage/ovft_train_3011.py selftest
"""
from __future__ import annotations

import argparse
import datetime
import itertools
import json
import os
import sys
import time

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ovft_export_check_3011 as E  # noqa: E402  (nap_goc, xuat_onnx, ROOT, W)

ROOT = E.ROOT
TR = os.path.join(ROOT, "data", "p1_train", "noichong_ft_v1")
OUTM = os.path.join(ROOT, ".tmp_research", "models", "seg30_ovft_3011")
CK = os.path.join(ROOT, ".tmp_v6", "ovft", "best.pt")             # --tag X → best_X.pt, dev_curve_X.json
LOG = os.path.join(ROOT, ".tmp_v6", "results", "q3011_ovft.log")
SR, W, NF = 16000, 160000, 589
STEP_S, CENTER0_S, MASK_S = 0.016875, 0.0619375 / 2, 0.02
THR = 0.10
SUF = ""
TABLE_SET = (0, 1)                                                           # (a, b) → chỉ số bảng


def log(msg: str) -> None:
    line = f"{datetime.datetime.now():%F %T} [train] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


# ----------------------------------------------------------------------------- nhãn
def mask_20ms(segs: list, n: int) -> np.ndarray:
    m = np.zeros(n, bool)
    for a, b in segs:
        m[int(round(a / MASK_S)): int(round(b / MASK_S))] = True
    return m


def khung_nhan(ma: np.ndarray, mb: np.ndarray, t0: float) -> tuple[np.ndarray, np.ndarray]:
    """Nhãn hoạt động A, B tại tâm 589 khung của mô hình cho khối 10 s bắt đầu ở t0 giây (ngoài tệp = im lặng)."""
    idx = np.floor((t0 + CENTER0_S + np.arange(NF) * STEP_S) / MASK_S).astype(int)
    ok = (idx >= 0) & (idx < len(ma))
    i = np.clip(idx, 0, len(ma) - 1)
    return ma[i] & ok, mb[i] & ok


def bang_lop() -> np.ndarray:
    """(6, 4): với mỗi cách gán (A→ô i, B→ô j), lớp powerset của (a, b) = 00, 10, 01, 11. Thứ tự powerset: (), (0), (1), (2), (0,1), (0,2), (1,2)."""
    pair = {(0, 1): 4, (0, 2): 5, (1, 2): 6}
    return np.array([[0, 1 + i, 1 + j, pair[tuple(sorted((i, j)))]] for i, j in itertools.permutations(range(3), 2)], dtype=np.int64)


def mat_mat_pit(logp, a, b, tab):
    """logp (B,T,7) log-softmax; a, b (B,T) bool tensor. Trả mất mát trung bình, min trên hoán vị theo từng khối."""
    import torch
    code = a.long() + 2 * b.long()                                           # 0: im, 1: A, 2: B, 3: cả hai
    tgt = tab[:, code]                                                       # (6, B, T)
    nll = -torch.stack([logp.gather(-1, tgt[k].unsqueeze(-1)).squeeze(-1).mean(-1) for k in range(tgt.shape[0])])   # (6, B)
    return nll.min(0).values.mean()


# ----------------------------------------------------------------------------- đo dev (giống k1x.overlap_share)
def ti_le_chong(model, x: np.ndarray, dev, bs: int = 8) -> float:
    """k1x.overlap_share với mô hình torch: cửa sổ 10 s không chồng, argmax, lớp ≥ 4 / lớp > 0, cắt khung theo độ dài."""
    import torch
    n = len(x)
    pad = (-n) % W
    xx = np.pad(x.astype(np.float32), (0, pad)).reshape(-1, 1, W)
    out = []
    with torch.no_grad():
        for i in range(0, len(xx), bs):
            out.append(model(torch.from_numpy(xx[i:i + bs]).to(dev)).argmax(-1).cpu().numpy().ravel())
    cls = np.concatenate(out)
    cls = cls[:int(n / W * NF) + 1] if pad else cls
    sp = cls > 0
    return float((cls >= 4).sum() / max(1, sp.sum()))


def doc_dev() -> list:
    man = json.load(open(os.path.join(TR, "manifest_dev.json"), encoding="utf-8"))
    return [{**m, "x": sf.read(os.path.join(TR, m["file"]), dtype="float32")[0]} for m in man]


def danh_gia(model, dev_set: list, dev) -> dict:
    model.eval()
    est = np.array([ti_le_chong(model, d["x"], dev) for d in dev_set])
    ok = np.array([(e > THR) == (d["mong_doi"] == "canh_bao") for e, d in zip(est, dev_set)])
    mae = float(np.abs(100 * est - np.array([d["noi_chong_pct_do"] for d in dev_set])).mean())
    ca = {}
    for c in sorted({d["ca"] for d in dev_set}):
        sel = np.array([d["ca"] == c for d in dev_set])
        ca[c] = [int(ok[sel].sum()), int(sel.sum())]
    return {"dung": int(ok.sum()), "n": len(ok), "mae_pct": round(mae, 3), "ca": ca}


# ----------------------------------------------------------------------------- huấn luyện
class Du:
    def __init__(self) -> None:
        man = json.load(open(os.path.join(TR, "manifest_train.json"), encoding="utf-8"))
        self.x, self.ma, self.mb = [], [], []
        for m in man:
            x = sf.read(os.path.join(TR, m["file"]), dtype="int16")[0]
            self.x.append(x)
            n = len(x) // 320 + 2
            self.ma.append(mask_20ms(m["segs"]["A"], n))
            self.mb.append(mask_20ms(m["segs"]["B"], n))
        self.n = len(man)

    def batch(self, rng: np.random.Generator, bs: int):
        X, A, Bb = [], [], []
        for i in rng.integers(0, self.n, bs):
            x = self.x[i]
            s = int(rng.integers(0, max(1, len(x) - W + 1)))
            c = x[s:s + W].astype(np.float32) / 32768 * 10 ** (rng.uniform(-3, 3) / 20)
            X.append(np.pad(c, (0, W - len(c))))
            a, b = khung_nhan(self.ma[i], self.mb[i], s / SR)
            A.append(a)
            Bb.append(b)
        return np.stack(X)[:, None], np.stack(A), np.stack(Bb)


def train(a) -> None:
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda")
    den = datetime.datetime.combine(datetime.date.today() + datetime.timedelta(days=1 if datetime.datetime.now().hour >= 12 and a.den < "12" else 0),
                                    datetime.time(*map(int, a.den.split(":"))))
    log(f"bắt đầu; giờ dừng cứng {den:%F %T}; bs {a.bs}; lr {a.lr}; đóng băng {a.dong or 'không'}; tối đa {a.buoc} bước; đánh giá mỗi {a.moi} bước; kiên nhẫn {a.kn}")
    du, dv = Du(), doc_dev()
    log(f"train {du.n} hỗn hợp; dev {len(dv)} hỗn hợp")
    model = E.nap_goc().to(dev)
    tab = torch.from_numpy(bang_lop()).to(dev)
    if a.dong == "sincnet":
        for p in model.sincnet.parameters():
            p.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    rng = np.random.default_rng(3011)
    hist = []
    r0 = danh_gia(model, dv, dev)
    best = (r0["dung"], -r0["mae_pct"])
    torch.save({"state_dict": model.state_dict(), "buoc": 0, "dev": r0}, CK)
    hist.append({"buoc": 0, **r0})
    log(f"buoc 0 (seg-3.0 gốc): dev đúng {r0['dung']}/{r0['n']} MAE {r0['mae_pct']} %")
    kem, t0, run = 0, time.time(), []
    for step in range(1, a.buoc + 1):
        if datetime.datetime.now() >= den:
            log("đến giờ dừng cứng")
            break
        model.train()
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1.0, step / 100)
        x, A, Bb = du.batch(rng, a.bs)
        loss = mat_mat_pit(model(torch.from_numpy(x).to(dev)), torch.from_numpy(A).to(dev), torch.from_numpy(Bb).to(dev), tab)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run.append(float(loss))
        if step % a.moi == 0:
            r = danh_gia(model, dv, dev)
            hist.append({"buoc": step, "loss_train": round(float(np.mean(run)), 4), **r})
            gt = (r["dung"], -r["mae_pct"]) > best
            if gt:
                best, kem = (r["dung"], -r["mae_pct"]), 0
                torch.save({"state_dict": model.state_dict(), "buoc": step, "dev": r}, CK)
            else:
                kem += 1
            log(f"buoc {step}: loss {np.mean(run):.4f} dev đúng {r['dung']}/{r['n']} MAE {r['mae_pct']} % {'* tốt nhất' if gt else ''} "
                f"({time.time() - t0:.0f}s, VRAM max {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB)")
            run = []
            json.dump(hist, open(os.path.join(E.WORK, f"dev_curve{SUF}.json"), "w"), indent=1)
            if kem >= a.kn:
                log(f"dừng sớm: {a.kn} lần đánh giá không tốt hơn")
                break
    json.dump(hist, open(os.path.join(E.WORK, f"dev_curve{SUF}.json"), "w"), indent=1)
    log(f"xong; tốt nhất: {best[0]} đúng, MAE {-best[1]} %")


def xuat() -> None:
    import torch
    m = E.nap_goc()
    ck = torch.load(CK, map_location="cpu", weights_only=True)
    m.load_state_dict(ck["state_dict"])
    os.makedirs(OUTM, exist_ok=True)
    E.xuat_onnx(m.eval(), os.path.join(OUTM, "model.onnx"))
    log(f"xuất ONNX từ bước {ck['buoc']} → {OUTM}\\model.onnx")


def selftest() -> None:
    import torch
    tab = bang_lop()
    assert tab.shape == (6, 4) and tab[0].tolist() == [0, 1, 2, 4] and tab[5].tolist() == [0, 3, 2, 6], tab
    ma, mb = np.zeros(1000, bool), np.zeros(1000, bool)
    ma[0:100] = True                                                         # A nói 0–2 s
    mb[50:150] = True                                                        # B nói 1–3 s
    a, b = khung_nhan(ma, mb, 0.0)
    assert abs(a.sum() - 2.0 / STEP_S) <= 3
    assert (a & b).sum() > 0 and abs((a & b).sum() - 1.0 / STEP_S) <= 3 and not a[-1] and not b[-1]
    a2, _ = khung_nhan(ma, mb, 1.0)                                          # khối bắt đầu 1 s: A còn 1 s
    assert abs(a2.sum() - 1.0 / STEP_S) <= 3
    assert mask_20ms([[0.0, 0.1]], 10).sum() == 5
    lp = torch.log_softmax(torch.randn(2, NF, 7), -1)
    t = torch.from_numpy(tab)
    code = torch.from_numpy(a.astype(np.int64) + 2 * b.astype(np.int64))
    perfect = torch.full((1, NF, 7), -30.0)
    perfect.scatter_(-1, t[0][code].view(1, NF, 1), 0.0)                     # đúng cách gán 0 → mất mát ≈ 0
    assert float(mat_mat_pit(perfect, torch.from_numpy(a)[None], torch.from_numpy(b)[None], t)) < 1e-6
    swap = torch.full((1, NF, 7), -30.0)
    swap.scatter_(-1, t[3][code].view(1, NF, 1), 0.0)                        # cách gán khác vẫn ≈ 0 nhờ min trên hoán vị
    assert float(mat_mat_pit(swap, torch.from_numpy(a)[None], torch.from_numpy(b)[None], t)) < 1e-6
    assert float(mat_mat_pit(lp[:1], torch.from_numpy(a)[None], torch.from_numpy(b)[None], t)) > 0.5
    print("ovft_train_3011 selftest dat")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "xuat", "selftest"])
    ap.add_argument("--den", default="02:45")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--buoc", type=int, default=20000)
    ap.add_argument("--moi", type=int, default=250)
    ap.add_argument("--kn", type=int, default=10)
    ap.add_argument("--tag", default="")
    ap.add_argument("--dong", default="", choices=["", "sincnet"])
    ar = ap.parse_args()
    if ar.tag:
        SUF = "_" + ar.tag
        CK = CK.replace("best.pt", f"best{SUF}.pt")
    {"train": lambda: train(ar), "xuat": xuat, "selftest": selftest}[ar.cmd]()
