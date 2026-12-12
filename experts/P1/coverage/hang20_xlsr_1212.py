# -*- coding: utf-8 -*-
"""Hàng 20 · 20-D vòng 2: học lại đúng công thức 20-D (hang20_xlsr_1112, 2.166) trên dữ liệu thêm người nói (2.173). NHAT_KY_P1 2.175.

LUẬT CHỐT TRƯỚC (viết trước khi có số):
  * Mã đầu dò, bộ mã hoá XLS-R đóng băng, nhãn khung, BCE, AdamW 1e-3, tích luỹ 16 tệp / bước, tối đa 20 epoch, kiên nhẫn 5,
    khoá chọn epoch (qua cổng 2.102 với tỉ lệ cứng, t 10 %; số đúng; −cảnh báo oan): GIỮ NGUYÊN, gọi thẳng hàm của hang20_xlsr_1112.
    GPU fp32, TF32 tắt (D:/venv_gpu). Seed 1212.
  * Học = noichong_ft_v1/train (2 000; 35 kênh tunhien_v2) + noichong_ft_v2/train (4 000; kênh fold 1 của tunhien_v1).
  * Chọn epoch và chọn (cứng / mềm, t ∈ {6; …; 20} %) trên DEV MỚI noichong_ft_v2/dev (cùng giới, fold 2 của tunhien_v1), khoá như 1112.
    Báo kèm (không dùng để chọn): dev cũ noichong_ft_v1/dev (138), p1_noichong_v2 (khác giới, đã mở), tệp thật p1_tunhien_v1 bị cảnh báo
    — CHỈ fold 2 tính (fold 1 nay là kênh học; báo riêng, ghi «trong mẫu»).
  * Qua cổng trên dev mới VÀ v2 → đo đường sản phẩm CPU int8 (dev mới + v2) → khớp thì hỏi Huấn mở p1_noichong_v4 MỘT lần.
    Không qua thì dừng, không nới, không đổi công thức trên cùng dev.
Lệnh: D:/venv_gpu/Scripts/python.exe experts/P1/coverage/hang20_xlsr_1212.py train | cham
"""
from __future__ import annotations

import json
import os
import sys
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hang20_xlsr_1112 as H  # noqa: E402

XG, ROOT = H.XG, H.ROOT
FT1, FT2 = (os.path.join(ROOT, "data", "p1_train", f"noichong_ft_v{k}") for k in (1, 2))
SEED = 1212
H.RES = os.path.join(ROOT, ".tmp_v6", "results", "hang20_1212")
H.CK = os.path.join(H.WORK, "dau_v2.pt")
CK = H.CK.replace(".pt", f"_s{SEED}.pt")          # H.train(seed ≠ 1112) lưu vào đây


def _man(ft: str, mf: str) -> list:
    man = json.load(open(os.path.join(ft, mf), encoding="utf-8"))
    return [(os.path.join(ft, m["file"]), m["noi_chong_pct_do"], H._o(m["ca"]) if "pct" in m.get("ca", "") else -1, m["lang"], m["segs"]) for m in man]


_ds_goc = H.ds


def ds() -> dict:
    """hoc = cũ + mới · chon = dev mới · cu = dev cũ · v2 · that (kèm fold) — chỉ đọc json."""
    D = _ds_goc()
    out = {"hoc": _man(FT1, "manifest_train.json") + _man(FT2, "manifest_train.json"), "chon": _man(FT2, "manifest_dev.json"),
           "cu": D["chon"], "v2": D["v2"], "that": D["that"]}
    cs = {c["file"]: c["base"] for c in json.load(open(os.path.join(XG.V6, "p1_tunhien_v1", "cases.json"), encoding="utf-8"))}
    out["fold_that"] = np.array([zlib.crc32(cs[os.path.relpath(x[0], os.path.join(XG.V6, "p1_tunhien_v1")).replace(os.sep, "/")].encode()) % 5
                                 for x in D["that"]])
    return out


def train() -> None:
    H.ds = ds
    H.train(SEED)


def bang(E: dict, D: dict) -> list:
    r = {k: np.array([x[1] for x in D[k]]) for k in ("chon", "cu", "v2")}
    o = {k: np.array([x[2] for x in D[k]]) for k in ("chon", "cu", "v2")}
    lg, fo = np.array([x[3] for x in D["that"]]), D["fold_that"]
    L = ["| tỉ lệ | t % | dev mới: ô 20 % · ô 40 % · bắt · oan | qua | dev cũ 138: ô 20 · 40 · oan | qua | v2: ô 20 · 40 · oan | qua | "
         "thật fold 2 bị cảnh báo vi · en | thật fold 1 (trong mẫu) vi · en |", "|---|---|---|---|---|---|---|---|---|---|"]
    best = None
    for j, ten in enumerate(("cứng", "mềm")):
        tot = None
        for t in range(6, 21):
            c = H.cong(E["chon"][:, j], r["chon"], o["chon"], t)
            k = (*H.khoa(c), -j, -t)
            if tot is None or k > tot[0]:
                tot = (k, t, c)
            if best is None or k > best[0]:
                best = (k, ten, j, t, c)
        _, t, c = tot
        cu, v = (H.cong(E[x][:, j], r[x], o[x], t) for x in ("cu", "v2"))
        w = E["that"][:, j] > t

        def th(f):
            return " · ".join(f"{int(w[(lg == l) & (fo == f)].sum())}/{int(((lg == l) & (fo == f)).sum())}" for l in ("vi", "en"))
        L.append(f"| {ten} | {t} | {c['o'][20][0]}/{c['o'][20][1]} · {c['o'][40][0]}/{c['o'][40][1]} · {c['bat'][0]}/{c['bat'][1]} "
                 f"(Wilson dưới {100 * H.wilson_duoi(*c['bat']):.0f} %) · {c['oan'][0]}/{c['oan'][1]} | {'có' if c['qua'] else 'không'} | "
                 f"{cu['o'][20][0]}/{cu['o'][20][1]} · {cu['o'][40][0]}/{cu['o'][40][1]} · {cu['oan'][0]}/{cu['oan'][1]} | {'có' if cu['qua'] else 'không'} | "
                 f"{v['o'][20][0]}/{v['o'][20][1]} · {v['o'][40][0]}/{v['o'][40][1]} · {v['oan'][0]}/{v['oan'][1]} | {'có' if v['qua'] else 'không'} | {th(2)} | {th(1)} |")
    _, ten, j, t, c = best
    v = H.cong(E["v2"][:, j], r["v2"], o["v2"], t)
    di = c["qua"] and v["qua"]
    L += ["", f"**Chọn: tỉ lệ {ten}, t = {t} %** · dev mới {'QUA' if c['qua'] else 'TRƯỢT'} · v2 {'QUA' if v['qua'] else 'TRƯỢT'} → "
              f"{'đo đường CPU int8, khớp thì hỏi Huấn mở p1_noichong_v4' if di else 'DỪNG, không mở test'}"]
    return L


def cham() -> None:
    import torch
    p_out = os.path.join(H.RES, "CHAM_HANG20_V2.md")
    if os.path.exists(p_out):
        raise SystemExit(f"Đã có {p_out}; không ghi đè")
    dev, D = "cuda", ds()
    m, fx = H.nap_xlsr(dev)
    ck = torch.load(CK, map_location=dev, weights_only=True)
    dau = H.dau_moi().to(dev)
    dau.load_state_dict(ck["state_dict"])
    E = {k: H.danh_gia(dau, m, fx, D[k], dev) for k in ("chon", "cu", "v2", "that")}
    np.savez(os.path.join(H.RES, "xlsr20_v2_tile.npz"), **E)
    L = [f"# Hàng 20 · 20-D vòng 2 (epoch {ck['epoch']}, seed {SEED}) · học {len(D['hoc'])} · chọn trên dev mới {len(D['chon'])}", ""] + bang(E, D)
    open(p_out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def selftest() -> None:
    D = ds()
    assert len(D["hoc"]) == 6000 and len(D["chon"]) == 168 and len(D["cu"]) == 138 and len(D["v2"]) == 120, {k: len(v) for k, v in D.items()}
    assert set(D["fold_that"].tolist()) == {1, 2} and len(D["fold_that"]) == len(D["that"]) == 656
    assert not {x[0] for x in D["chon"]} & {x[0] for x in D["hoc"]}
    print("hang20_xlsr_1212 selftest dat", {k: len(v) for k, v in D.items()})


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"train": train, "cham": cham, "selftest": selftest}[sys.argv[1]]()
