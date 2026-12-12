# -*- coding: utf-8 -*-
"""Hàng 20 · 20-D: đầu dò nói chồng theo khung trên đặc trưng XLS-R mà sản phẩm đã tính cho X4. Huấn duyệt 11/12; NHAT_KY_P1 2.166.

LUẬT CHỐT TRƯỚC (viết trước khi có số):
  * Bộ mã hoá: đúng mô hình / lớp của sản phẩm (xlsr_gpu.NAME, lớp 8 / 12 / 16, khúc 32 s chồng 2 s, cắt nối như xlsr_gpu.encode),
    ĐÓNG BĂNG; GPU fp32, TF32 tắt (D:/venv_gpu). Khung 20 ms; tâm khung t = (320 t + 200) / 16 000 s.
  * Đầu dò (học): trọng số mềm 3 lớp (softmax) → LayerNorm(1024) → Linear(1024, 256) → ReLU → Linear(256, 2) = [lời, chồng].
    Nhãn khung từ segs nguồn sạch (ovft_train_3011.mask_20ms, ô 20 ms): lời = A ∨ B, chồng = A ∧ B. BCE, AdamW lr 1e-3, tích luỹ
    16 tệp / bước, seed 1112. Học = noichong_ft_v1/train (2 000), mỗi epoch duyệt hết, tối đa 20 epoch, kiên nhẫn 5.
  * Lưu epoch tốt nhất theo cổng 2.102 trên noichong_ft_v1/dev (138 cùng giới) với tỉ lệ chồng CỨNG (khung p_chồng > 0,5 / khung
    p_lời > 0,5) > 10 %; khoá (qua cổng, số đúng, −cảnh báo oan) — như hang20_c_0712.
  * Chấm (`cham`, epoch đã lưu): hai cách tỉ lệ {cứng, mềm Σ p_chồng / Σ p_lời} × ngưỡng t ∈ {6; 7; …; 20} %, chọn trên dev:
    khoá (qua cổng, số đúng, −cảnh báo oan, cứng < mềm, t đầu lưới). Báo kèm p1_noichong_v2 (khác giới, đã mở) cùng cổng và số tệp thật
    dev bị cảnh báo. Qua cổng trên dev VÀ v2 → hỏi Huấn mở p1_noichong_v3 MỘT lần. Không thì dừng, không nới.
  * Số là GPU fp32; sản phẩm chạy XLS-R int8 CPU → nếu đi tiếp phải đo lại trên CPU trước khi cài (dòng 61 CLAUDE.md lane).
Lệnh: D:/venv_gpu/Scripts/python.exe experts/P1/coverage/hang20_xlsr_1112.py train | cham
"""
from __future__ import annotations

import datetime
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "build_cond")]
import xlsr_gpu as XG  # noqa: E402  (NAME, LAYERS, CHUNK_S, OVL_S, tin_hieu)

ROOT = XG.ROOT
FT = os.path.join(ROOT, "data", "p1_train", "noichong_ft_v1")
WORK = os.path.join(ROOT, ".tmp_v6", "ovx")
CK = os.path.join(WORK, "dau_1112.pt")
RES = os.path.join(ROOT, ".tmp_v6", "results", "hang20_0712")
SR, HOP = 16000, 320


def log(msg: str) -> None:
    s = f"[{datetime.datetime.now():%H:%M:%S}] {msg}"
    print(s, flush=True)
    os.makedirs(RES, exist_ok=True)
    open(os.path.join(RES, "hang20_xlsr.log"), "a", encoding="utf-8").write(s + "\n")


def wilson_duoi(k: int, n: int, z: float = 1.96) -> float:
    if n == 0:
        return 0.0
    p = k / n
    return ((p + z * z / (2 * n)) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


def cong(est: np.ndarray, r: np.ndarray, o: np.ndarray, t: float = 10.0) -> dict:
    """Cổng 2.102 (est, r, t theo %)."""
    w, du, am = est > t, r > 12, r < 8
    oo = {c: (int(w[du & (o == c)].sum()), int((du & (o == c)).sum())) for c in (20, 40)}
    k, n, ko = int(w[du].sum()), int(du.sum()), int(w[am].sum())
    qua = all(a >= 0.9 * b for a, b in oo.values()) and wilson_duoi(k, n) >= 0.8 and ko <= 0.05 * am.sum()
    return {"o": oo, "bat": (k, n), "oan": (ko, int(am.sum())), "dung": k + int(am.sum()) - ko, "qua": bool(qua)}


def khoa(c: dict) -> tuple:
    return (c["qua"], c["dung"], -c["oan"][0])


def _o(ca: str) -> int:
    return int(ca.split(".")[1].split("pct")[0])


def ds() -> dict:
    """tên → [(đường dẫn, r %, ô %, ngôn ngữ, segs | None)] — chỉ đọc json (không cần thư viện của .venv)."""
    out = {}
    for ten, mf in (("hoc", "manifest_train.json"), ("chon", "manifest_dev.json")):
        man = json.load(open(os.path.join(FT, mf), encoding="utf-8"))
        out[ten] = [(os.path.join(FT, m["file"]), m["noi_chong_pct_do"], _o(m["ca"]) if "pct" in m.get("ca", "") else -1, m["lang"], m["segs"])
                    for m in man]
    v2 = os.path.join(XG.V6, "p1_noichong_v2")
    pv = {p["file"].split("p1_noichong_v2/", 1)[-1]: p for p in map(json.loads, open(os.path.join(v2, "provenance.jsonl"), encoding="utf-8"))}
    C = json.load(open(os.path.join(v2, "cases.json"), encoding="utf-8"))
    out["v2"] = [(os.path.join(v2, c["file"]), pv[c["file"]]["do_lai"]["noi_chong_pct_do"], _o(c["ca"]), "", None) for c in sorted(C, key=lambda c: c["file"])]
    acc = json.load(open(os.path.join(ROOT, ".tmp_v6", "x4cs13", "ds.json"), encoding="utf-8"))["p1_tunhien_v1"]
    out["that"] = [(os.path.join(XG.V6, "p1_tunhien_v1", f), None, -1, f[:2], None) for f in acc]
    return out


def nap_xlsr(dev: str):
    import torch
    from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    fx = AutoFeatureExtractor.from_pretrained(XG.NAME)
    m = AutoModelForAudioClassification.from_pretrained(XG.NAME).wav2vec2.eval()
    m.encoder.layers = m.encoder.layers[:max(XG.LAYERS)]
    for p in m.parameters():
        p.requires_grad_(False)
    return m.to(dev), fx


def khung(m, fx, y: np.ndarray, dev: str):
    """(3, T, 1024) tensor GPU: các lớp 8 / 12 / 16 theo khung, khúc / cắt nối như xlsr_gpu.encode."""
    import torch
    n, L, ov = len(y), int(XG.CHUNK_S * SR), int(XG.OVL_S * SR)
    starts = list(range(0, max(1, n - ov), L - ov)) or [0]
    parts = []
    for ci, s0 in enumerate(starts):
        seg = y[s0:s0 + L]
        if len(seg) < SR // 2:
            break
        x = fx(seg.astype(np.float32), sampling_rate=SR, return_tensors="pt").input_values.to(dev)
        with torch.no_grad():
            hs = m(x, output_hidden_states=True).hidden_states
        T = hs[12].shape[1]
        a = 0 if ci == 0 else int(round(ov / 2 / SR / XG.DT))
        b = T if ci == len(starts) - 1 or s0 + L >= n else (L - ov) // (SR // 50) + int(round(ov / 2 / SR / XG.DT))
        parts.append(torch.stack([hs[k][0, a:b] for k in XG.LAYERS]))
    return torch.cat(parts, 1)


def nhan_khung(segs: dict, T: int, n: int) -> tuple:
    import ovft_train_3011 as OT
    n20 = n // HOP + 2
    A, B = OT.mask_20ms(segs["A"], n20), OT.mask_20ms(segs["B"], n20)
    idx = np.minimum(((HOP * np.arange(T) + 200) / SR / 0.02).astype(int), n20 - 1)
    return (A[idx] | B[idx]), (A[idx] & B[idx])


def dau_moi():
    import torch
    from torch import nn

    class Dau(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.zeros(len(XG.LAYERS)))
            self.ln = nn.LayerNorm(1024)
            self.mlp = nn.Sequential(nn.Linear(1024, 256), nn.ReLU(), nn.Linear(256, 2))

        def forward(self, H):
            return self.mlp(self.ln((torch.softmax(self.w, 0)[:, None, None] * H).sum(0)))
    return Dau()


def ti_le(logit) -> tuple:
    import torch
    p = torch.sigmoid(logit).double().cpu().numpy()
    sp, ov = p[:, 0], p[:, 1]
    return 100 * (ov > 0.5).sum() / max(1, (sp > 0.5).sum()), 100 * ov.sum() / max(sp.sum(), 1e-6)


def danh_gia(dau, m, fx, L: list, dev: str) -> np.ndarray:
    """(n, 2) tỉ lệ chồng (cứng, mềm) %."""
    import torch
    dau.eval()
    out = []
    with torch.no_grad():
        for path, *_ in L:
            out.append(ti_le(dau(khung(m, fx, XG.tin_hieu(path), dev))))
    return np.array(out)


def train(seed: int = 1112) -> None:
    """seed khác 1112: chỉ đo độ ổn định (2.169), lưu dau_1112_s<seed>.pt, KHÔNG dùng để chọn."""
    import torch
    global CK
    if seed != 1112:
        CK = CK.replace(".pt", f"_s{seed}.pt")
    torch.manual_seed(seed)
    dev, D = "cuda", ds()
    m, fx = nap_xlsr(dev)
    hoc = [(XG.tin_hieu(p), segs) for p, _, _, _, segs in D["hoc"]]
    r, o = np.array([x[1] for x in D["chon"]]), np.array([x[2] for x in D["chon"]])
    dau = dau_moi().to(dev)
    opt = torch.optim.AdamW(dau.parameters(), lr=1e-3)
    bce = torch.nn.BCEWithLogitsLoss()
    rng, best, kem = np.random.default_rng(seed), None, 0
    os.makedirs(WORK, exist_ok=True)
    log(f"bắt đầu (seed {seed}): học {len(hoc)}, dev {len(D['chon'])}")
    for ep in range(1, 21):
        dau.train()
        t0, tot, k = time.time(), 0.0, 0
        for i in rng.permutation(len(hoc)):
            y, segs = hoc[i]
            H = khung(m, fx, y, dev)
            sp, ov = nhan_khung(segs, H.shape[1], len(y))
            tgt = torch.from_numpy(np.stack([sp, ov], 1).astype(np.float32)).to(dev)
            loss = bce(dau(H), tgt) / 16
            loss.backward()
            tot, k = tot + float(loss) * 16, k + 1
            if k % 16 == 0:
                opt.step()
                opt.zero_grad(set_to_none=True)
        c = cong(danh_gia(dau, m, fx, D["chon"], dev)[:, 0], r, o)
        tot_ = best is None or khoa(c) > khoa(best[1])
        if tot_:
            best, kem = (ep, c), 0
            torch.save({"state_dict": dau.state_dict(), "epoch": ep, "dev": c}, CK)
        else:
            kem += 1
        log(f"[s{seed}] epoch {ep}: loss {tot / k:.4f} · dev {c} {'* tốt nhất' if tot_ else ''} ({time.time() - t0:.0f}s)")
        if kem >= 5:
            log(f"[s{seed}] dừng sớm")
            break
    log(f"[s{seed}] xong; tốt nhất epoch {best[0]}: {best[1]}")


def cham() -> None:
    import torch
    p_out = os.path.join(RES, "CHAM_HANG20_XLSR.md")
    if os.path.exists(p_out):
        raise SystemExit(f"Đã có {p_out}; không ghi đè")
    dev, D = "cuda", ds()
    m, fx = nap_xlsr(dev)
    ck = torch.load(CK, map_location=dev, weights_only=True)
    dau = dau_moi().to(dev)
    dau.load_state_dict(ck["state_dict"])
    E = {k: danh_gia(dau, m, fx, D[k], dev) for k in ("chon", "v2", "that")}
    np.savez(os.path.join(RES, "xlsr20_tile_1112.npz"), **E)
    rc, oc = np.array([x[1] for x in D["chon"]]), np.array([x[2] for x in D["chon"]])
    rv, ov = np.array([x[1] for x in D["v2"]]), np.array([x[2] for x in D["v2"]])
    lg = np.array([x[3] for x in D["that"]])
    L = [f"# Hàng 20 · 20-D: đầu dò nói chồng trên XLS-R (epoch {ck['epoch']}) · chọn trên dev cùng giới 138", "",
         "| tỉ lệ | t % | ô 20 % | ô 40 % | bắt dương | cảnh báo oan | qua (dev) | v2: ô 20 / 40 · oan | v2 qua | thật bị cảnh báo vi · en |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    best = None
    for j, ten in enumerate(("cứng", "mềm")):
        tot = None
        for t in range(6, 21):
            c = cong(E["chon"][:, j], rc, oc, t)
            k = (*khoa(c), -j, -t)
            if tot is None or k > tot[0]:
                tot = (k, t, c)
            if best is None or k > best[0]:
                best = (k, ten, j, t, c)
        _, t, c = tot
        v = cong(E["v2"][:, j], rv, ov, t)
        w = E["that"][:, j] > t
        L.append(f"| {ten} | {t} | {c['o'][20][0]}/{c['o'][20][1]} | {c['o'][40][0]}/{c['o'][40][1]} | {c['bat'][0]}/{c['bat'][1]} "
                 f"(Wilson dưới {100 * wilson_duoi(*c['bat']):.0f} %) | {c['oan'][0]}/{c['oan'][1]} | {'có' if c['qua'] else 'không'} | "
                 f"{v['o'][20][0]}/{v['o'][20][1]} · {v['o'][40][0]}/{v['o'][40][1]} · {v['oan'][0]}/{v['oan'][1]} | {'có' if v['qua'] else 'không'} | "
                 f"{int(w[lg == 'vi'].sum())}/{int((lg == 'vi').sum())} · {int(w[lg == 'en'].sum())}/{int((lg == 'en').sum())} |")
    _, ten, j, t, c = best
    v = cong(E["v2"][:, j], rv, ov, t)
    L += ["", f"**Chọn: tỉ lệ {ten}, t = {t} %** · dev {'QUA' if c['qua'] else 'TRƯỢT'} · v2 {'QUA' if v['qua'] else 'TRƯỢT'} → "
              f"{'hỏi Huấn mở p1_noichong_v3' if c['qua'] and v['qua'] else 'DỪNG, không mở test'}"]
    open(p_out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1] == "train":
        train(int(sys.argv[2]) if len(sys.argv) > 2 else 1112)
    else:
        {"cham": cham}[sys.argv[1]]()
