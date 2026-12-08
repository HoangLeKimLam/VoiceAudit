# -*- coding: utf-8 -*-
"""Hàng 20 hướng C: tinh chỉnh lại seg-3.0 CHỈ cho dòng nói chồng, thêm số hạng phạt lệch tỉ lệ chồng (phạt ước cao nặng hơn).
Huấn chọn 07/12; NHAT_KY_P1 2.161.

LUẬT CHỐT TRƯỚC (viết trước khi có số):
  * Giống bản 30/11 (ovft_train_3011, cấu hình `fz`): trọng số seg-3.0 gốc, đóng băng SincNet, AdamW lr 3e-5 (khởi động 100 bước),
    bs 16, khối 10 s ngẫu nhiên từ noichong_ft_v1/train, ±3 dB, cắt gradient 1,0, TF32 tắt, seed 3011, GPU D:/venv_gpu.
  * MỚI — mất mát = PIT powerset (như cũ) + λ · mean_khối[ w · (ŝ − r)² ], chỉ khối có ≥ 59 khung lời thật (≈ 1 s):
      ŝ = Σ P(lớp 4..6) / Σ (1 − P(lớp 0)) trên 589 khung (mềm, bất biến hoán vị); r = khung A∧B / khung A∨B của nhãn;
      w = κ nếu ŝ > r (ước cao → cảnh báo oan) còn lại 1.
    Ba cấu hình (λ, κ) ∈ {(5, 1); (5, 4); (20, 4)}; tối đa 6 000 bước; đánh giá dev mỗi 100 bước; kiên nhẫn 10 lần.
  * Dừng / lưu theo cổng 2.102 trên noichong_ft_v1/dev (138 cùng giới) với quyết định SẢN PHẨM (tỉ lệ cứng > 10 %):
    khoá = (qua cổng, số đúng [dương r > 12 bắt + âm r < 8 không cảnh báo], −cảnh báo oan). Biên |r − 10| ≤ 2 bỏ.
  * Chọn giữa 3 cấu hình: cùng khoá trên dev (số torch GPU); hoà → (5,1) < (5,4) < (20,4).
  * Xuất ONNX checkpoint được chọn → `cham` đo lại bằng ONNX CPU (đúng k1x.overlap_share) trên dev, p1_noichong_v2 (khác giới, đã mở)
    và tệp thật dev (đếm cảnh báo). Quyết định cuối dùng số ONNX CPU: qua cổng 2.102 trên dev VÀ trên v2 → hỏi Huấn mở
    p1_noichong_v3 MỘT lần. Không thì dừng, không nới. Không mở p1_noichong_v3 trong script này.
Lệnh (GPU): D:/venv_gpu/Scripts/python.exe … train --lam 5 --kap 1 --den HH:MM · xuat
Lệnh (CPU): .venv/Scripts/python.exe … cham
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ovft_train_3011 as T  # noqa: E402  (Du, bang_lop, mat_mat_pit, ti_le_chong, doc_dev, E)

E = T.E
CFG = ((5.0, 1.0), (5.0, 4.0), (20.0, 4.0))
OUTM = os.path.join(E.ROOT, ".tmp_research", "models", "seg30_ovc_0712")
LOG = os.path.join(E.ROOT, ".tmp_v6", "results", "hang20_0712", "hang20_c.log")


def log(msg: str) -> None:
    s = f"[{datetime.datetime.now():%H:%M:%S}] {msg}"
    print(s, flush=True)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    open(LOG, "a", encoding="utf-8").write(s + "\n")


def wilson_duoi(k: int, n: int, z: float = 1.96) -> float:
    if n == 0:
        return 0.0
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    return c - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)


def cong(est: np.ndarray, r: np.ndarray, o: np.ndarray) -> dict:
    """Cổng 2.102: est, r theo %, o = ô danh nghĩa %. Cảnh báo khi est > 10."""
    w, du, am = est > 10, r > 12, r < 8
    oo = {c: (int(w[du & (o == c)].sum()), int((du & (o == c)).sum())) for c in (20, 40)}
    k, n, ko = int(w[du].sum()), int(du.sum()), int(w[am].sum())
    qua = all(a >= 0.9 * b for a, b in oo.values()) and wilson_duoi(k, n) >= 0.8 and ko <= 0.05 * am.sum()
    return {"o": oo, "bat": (k, n), "oan": (ko, int(am.sum())), "dung": k + int(am.sum()) - ko, "qua": bool(qua)}


def khoa(c: dict) -> tuple:
    return (c["qua"], c["dung"], -c["oan"][0])


def mat_mat(logp, a, b, tab, lam: float, kap: float):
    import torch
    base = T.mat_mat_pit(logp, a, b, tab)
    P = logp.exp()
    s_hat = P[..., 4:].sum(-1).sum(-1) / (1 - P[..., 0]).sum(-1).clamp_min(1e-6)
    sp, ov = (a | b).float().sum(-1), (a & b).float().sum(-1)
    ok = sp >= 59
    if not bool(ok.any()):
        return base
    d = s_hat - ov / sp.clamp_min(1)
    w = torch.where(d > 0, torch.full_like(d, kap), torch.ones_like(d))
    return base + lam * (w * d * d)[ok].mean()


def danh_gia_dev(model, dv: list, dev) -> dict:
    model.eval()
    est = np.array([100 * T.ti_le_chong(model, d["x"], dev) for d in dv])
    r = np.array([d["noi_chong_pct_do"] for d in dv])
    o = np.array([int(d["ca"].split(".")[1].split("pct")[0]) for d in dv])
    return cong(est, r, o)


def train(a) -> None:
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev, tag = torch.device("cuda"), f"l{a.lam:g}_k{a.kap:g}"
    ck = os.path.join(E.WORK, f"best_c0712_{tag}.pt")
    den = datetime.datetime.combine(datetime.date.today() + datetime.timedelta(days=1 if a.den < datetime.datetime.now().strftime("%H:%M") else 0),
                                    datetime.time(*map(int, a.den.split(":"))))
    du, dv = T.Du(), T.doc_dev()
    model = E.nap_goc().to(dev)
    for p in model.sincnet.parameters():
        p.requires_grad_(False)
    tab = torch.from_numpy(T.bang_lop()).to(dev)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-5, weight_decay=0.0)
    rng, hist = np.random.default_rng(3011), []
    best = danh_gia_dev(model, dv, dev)
    torch.save({"state_dict": model.state_dict(), "buoc": 0, "dev": best}, ck)
    log(f"{tag} bắt đầu (dừng cứng {den:%F %H:%M}); bước 0: {best}")
    kem, t0, run = 0, time.time(), []
    for step in range(1, 6001):
        if datetime.datetime.now() >= den:
            log(f"{tag} đến giờ dừng cứng")
            break
        model.train()
        for g in opt.param_groups:
            g["lr"] = 3e-5 * min(1.0, step / 100)
        x, A, Bb = du.batch(rng, 16)
        loss = mat_mat(model(torch.from_numpy(x).to(dev)), torch.from_numpy(A).to(dev), torch.from_numpy(Bb).to(dev), tab, a.lam, a.kap)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run.append(float(loss))
        if step % 100 == 0:
            r = danh_gia_dev(model, dv, dev)
            hist.append({"buoc": step, "loss": round(float(np.mean(run)), 4), **r})
            tot = khoa(r) > khoa(best)
            best, kem = (r, 0) if tot else (best, kem + 1)
            if tot:
                torch.save({"state_dict": model.state_dict(), "buoc": step, "dev": r}, ck)
            log(f"{tag} bước {step}: loss {np.mean(run):.4f} · {r} {'* tốt nhất' if tot else ''} ({time.time() - t0:.0f}s)")
            run = []
            json.dump(hist, open(os.path.join(E.WORK, f"dev_curve_c0712_{tag}.json"), "w"), indent=1)
            if kem >= 10:
                log(f"{tag} dừng sớm")
                break
    log(f"{tag} xong; tốt nhất: {best}")


def xuat() -> None:
    import torch
    tot = None
    for o, (lam, kap) in enumerate(CFG):
        ck = torch.load(os.path.join(E.WORK, f"best_c0712_l{lam:g}_k{kap:g}.pt"), map_location="cpu", weights_only=True)
        k = (*khoa(ck["dev"]), -o)
        log(f"(λ {lam:g}, κ {kap:g}) bước {ck['buoc']}: {ck['dev']}")
        if tot is None or k > tot[0]:
            tot = (k, lam, kap, ck)
    _, lam, kap, ck = tot
    m = E.nap_goc()
    m.load_state_dict(ck["state_dict"])
    os.makedirs(OUTM, exist_ok=True)
    E.xuat_onnx(m.eval(), os.path.join(OUTM, "model.onnx"))
    json.dump({"lam": lam, "kap": kap, "buoc": ck["buoc"], "dev_torch": ck["dev"]}, open(os.path.join(OUTM, "chon.json"), "w"), indent=1)
    log(f"chọn (λ {lam:g}, κ {kap:g}) bước {ck['buoc']} → {OUTM}/model.onnx")


def cham() -> None:
    """ONNX CPU (đường sản phẩm) cho gốc và bản chọn trên dev, v2, tệp thật."""
    import soundfile as sf
    import hang20_hc_0712 as HC
    import ovft_3011 as O
    D, out = HC.ds(), {}
    p_out = os.path.join(HC.OUT, "CHAM_HANG20_C.md")
    if os.path.exists(p_out):
        raise SystemExit(f"Đã có {p_out}; không ghi đè")
    for ten, path in (("gốc", os.path.join(E.ROOT, ".tmp_research", "models", "sherpa-onnx-pyannote-segmentation-3-0", "model.onnx")),
                      ("C", os.path.join(OUTM, "model.onnx"))):
        f = O.overlap_share_onnx(O.phien(path))
        out[ten] = {k: np.array([100 * f(sf.read(p, dtype="float32", always_2d=True)[0].mean(1))["noi_chong"] for p, *_ in D[k]])
                    for k in ("chon", "v2", "that")}
    ch = json.load(open(os.path.join(OUTM, "chon.json"), encoding="utf-8"))
    L = [f"# Hàng 20 hướng C · ONNX CPU (đường k1x.overlap_share) · chọn (λ {ch['lam']:g}, κ {ch['kap']:g}) bước {ch['buoc']}", "",
         "| mô hình | bộ | ô 20 % | ô 40 % | bắt dương | cảnh báo oan (r < 8) | qua cổng 2.102 |", "|---|---|---|---|---|---|---|"]
    q = {}
    for ten, E_ in out.items():
        for k in ("chon", "v2"):
            r = np.array([x[1] for x in D[k]])
            o = np.array([x[2] for x in D[k]])
            c = cong(E_[k], r, o)
            q[(ten, k)] = c["qua"]
            L.append(f"| {ten} | {k} | {c['o'][20][0]}/{c['o'][20][1]} | {c['o'][40][0]}/{c['o'][40][1]} | {c['bat'][0]}/{c['bat'][1]} "
                     f"(Wilson dưới {100 * wilson_duoi(*c['bat']):.0f} %) | {c['oan'][0]}/{c['oan'][1]} | {'có' if c['qua'] else 'không'} |")
    lg = np.array([x[3] for x in D["that"]])
    L += ["", "Tệp thật dev bị cảnh báo «nói chồng»: " + " · ".join(
        f"{ten} vi {int((E_['that'][lg == 'vi'] > 10).sum())}/{int((lg == 'vi').sum())}, en {int((E_['that'][lg == 'en'] > 10).sum())}/{int((lg == 'en').sum())}"
        for ten, E_ in out.items()), "",
          f"**Kết luận theo luật 2.161: {'qua dev VÀ v2 → hỏi Huấn mở p1_noichong_v3' if q[('C', 'chon')] and q[('C', 'v2')] else 'TRƯỢT → dừng, không mở test'}**"]
    open(p_out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "xuat", "cham"])
    ap.add_argument("--lam", type=float, default=5.0)
    ap.add_argument("--kap", type=float, default=1.0)
    ap.add_argument("--den", default="23:59")
    a = ap.parse_args()
    {"train": lambda: train(a), "xuat": xuat, "cham": cham}[a.cmd]()
