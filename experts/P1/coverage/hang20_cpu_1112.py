# -*- coding: utf-8 -*-
"""Hàng 20 · 20-D trên ĐƯỜNG SẢN PHẨM (XLS-R int8 CPU) và mở p1_noichong_v3. Huấn chọn «kiểm CPU + ổn định rồi mở» 11/12; NHAT_KY_P1 2.169.

LUẬT CHỐT TRƯỚC (viết trước khi có số):
  * XLS-R dựng y hệt v6.product.pipeline.Product(int8=True, threads=4): from_pretrained(NAME), cắt 16 lớp, quantize_dynamic qint8
    trên nn.Linear, torch.set_num_threads(4). Khung theo hang20_xlsr_1112.khung (chép logic Product.encode). Đầu dò = epoch 4 đã chọn
    (.tmp_v6/ovx/dau_1112.pt), fp32 CPU. Quyết định = tỉ lệ chồng CỨNG > 11 % (đã chọn ở 2.168).
  * `cpu`: đo dev (138 cùng giới) + p1_noichong_v2 (120 khác giới). Báo khớp quyết định với số GPU (xlsr20_tile_1112.npz) và |Δ| tỉ lệ.
    ĐIỀU KIỆN MỞ TEST: cổng 2.102 QUA trên CPU ở CẢ dev VÀ v2. Không qua → dừng, không mở. (Tệp thật không chạy lại trên CPU: ~6 giờ.)
  * `test --mo`: chỉ chạy khi `cpu` đã qua (đọc CPU_HANG20.json). Mở p1_noichong_v3 MỘT lần, đường CPU int8, cùng đầu dò và t = 11 %.
    Đáp án r = cases.noi_chong_pct_do; dương r > 12, âm r < 8, biên |r − 10| ≤ 2 bỏ. Cổng 2.102 (ô 20 % và 40 % mỗi ô ≥ 90 %, Wilson dưới
    dương ≥ 80 %, cảnh báo oan âm ≤ 5 %) trên toàn bộ v3; báo kèm theo nhóm F0 (tham_so.nhom_f0) và ngôn ngữ, và ở t = 10 %.
    Ghi dấu đã mở (.tmp_v6/results/hang20_0712/DA_MO_V3.txt); có dấu thì từ chối chạy lại.
Lệnh: .venv/Scripts/python.exe experts/P1/coverage/hang20_cpu_1112.py cpu | test --mo
"""
from __future__ import annotations

import datetime
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hang20_xlsr_1112 as X  # noqa: E402

T_CHON = 11.0
J = os.path.join(X.RES, "CPU_HANG20.json")
DAU_MO = os.path.join(X.RES, "DA_MO_V3.txt")


def nap_cpu():
    import torch
    from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
    torch.set_num_threads(4)
    fx = AutoFeatureExtractor.from_pretrained(X.XG.NAME)
    full = AutoModelForAudioClassification.from_pretrained(X.XG.NAME, low_cpu_mem_usage=True)
    m = full.wav2vec2.eval()
    del full
    m.encoder.layers = m.encoder.layers[:max(X.XG.LAYERS)]
    m = torch.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
    dau = X.dau_moi()
    dau.load_state_dict(torch.load(X.CK, map_location="cpu", weights_only=True)["state_dict"])
    return m, fx, dau


def ti_le_cpu(L: list) -> np.ndarray:
    m, fx, dau = nap_cpu()
    return X.danh_gia(dau, m, fx, L, "cpu")


def cpu() -> None:
    D = X.ds()
    G = np.load(os.path.join(X.RES, "xlsr20_tile_1112.npz"))
    L = ["# Hàng 20 · 20-D trên đường sản phẩm (XLS-R int8 CPU, 4 luồng) · epoch 4, tỉ lệ cứng > 11 %", "",
         "| bộ | ô 20 % | ô 40 % | bắt dương | cảnh báo oan | qua cổng | khớp quyết định với GPU | |Δ tỉ lệ| TB (điểm %) |", "|---|---|---|---|---|---|---|---|"]
    out = {}
    for k in ("chon", "v2"):
        e = ti_le_cpu(D[k])[:, 0]
        r, o = np.array([x[1] for x in D[k]]), np.array([x[2] for x in D[k]])
        c = X.cong(e, r, o, T_CHON)
        g = G[k][:, 0]
        out[k] = c["qua"]
        L.append(f"| {k} | {c['o'][20][0]}/{c['o'][20][1]} | {c['o'][40][0]}/{c['o'][40][1]} | {c['bat'][0]}/{c['bat'][1]} "
                 f"(Wilson dưới {100 * X.wilson_duoi(*c['bat']):.0f} %) | {c['oan'][0]}/{c['oan'][1]} | {'có' if c['qua'] else 'không'} | "
                 f"{int(((e > T_CHON) == (g > T_CHON)).sum())}/{len(e)} | {np.abs(e - g).mean():.2f} |")
    mo = out["chon"] and out["v2"]
    L += ["", f"**Điều kiện mở p1_noichong_v3 (2.169): {'ĐẠT — được mở một lần' if mo else 'KHÔNG ĐẠT — dừng, không mở'}**"]
    json.dump({"qua_dev": out["chon"], "qua_v2": out["v2"], "duoc_mo": mo}, open(J, "w", encoding="utf-8"))
    open(os.path.join(X.RES, "CPU_HANG20.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def test() -> None:
    if "--mo" not in sys.argv:
        raise SystemExit("cần cờ --mo")
    if os.path.exists(DAU_MO):
        raise SystemExit(f"p1_noichong_v3 đã mở ({DAU_MO}); không chạy lại")
    if not json.load(open(J, encoding="utf-8"))["duoc_mo"]:
        raise SystemExit("bước cpu chưa đạt; không mở test")
    v3 = os.path.join(X.XG.V6, "p1_noichong_v3")
    C = sorted(json.load(open(os.path.join(v3, "cases.json"), encoding="utf-8")), key=lambda c: c["file"])
    P = {p["file"].split("p1_noichong_v3/", 1)[-1]: p for p in map(json.loads, open(os.path.join(v3, "provenance.jsonl"), encoding="utf-8"))}
    open(DAU_MO, "w", encoding="utf-8").write(f"mở lúc {datetime.datetime.now():%F %H:%M} · {len(C)} tệp · đường CPU int8 · t {T_CHON}\n")
    e = ti_le_cpu([(os.path.join(v3, c["file"]),) for c in C])[:, 0]
    r, o = np.array([c["noi_chong_pct_do"] for c in C]), np.array([X._o(c["ca"]) for c in C])
    nh = np.array([P[c["file"]]["tham_so"].get("nhom_f0", "?") for c in C])
    lg = np.array(["vi" if "_vi_" in c["file"] else "en" for c in C])
    np.savez(os.path.join(X.RES, "v3_tile_cpu_1112.npz"), tep=np.array([c["file"] for c in C]), est=e, r=r)
    L = [f"# Hàng 20 · p1_noichong_v3 (TEST, mở lần đầu {datetime.datetime.now():%d/%m %H:%M}) · 20-D đường CPU int8 · epoch 4", "",
         "| phần | t | ô 20 % | ô 40 % | bắt dương | cảnh báo oan | qua cổng 2.102 |", "|---|---|---|---|---|---|---|"]
    for ten, sel in [("toàn bộ", np.ones(len(C), bool))] + [(f"nhóm F0 {g}", nh == g) for g in sorted(set(nh))] + [(f"ngôn ngữ {g}", lg == g) for g in ("vi", "en")]:
        for t in (T_CHON, 10.0):
            if ten != "toàn bộ" and t != T_CHON:
                continue
            c = X.cong(e[sel], r[sel], o[sel], t)
            L.append(f"| {ten} | {t:g} | {c['o'][20][0]}/{c['o'][20][1]} | {c['o'][40][0]}/{c['o'][40][1]} | {c['bat'][0]}/{c['bat'][1]} "
                     f"(Wilson dưới {100 * X.wilson_duoi(*c['bat']):.0f} %) | {c['oan'][0]}/{c['oan'][1]} | {'có' if c['qua'] else 'không'} |")
    open(os.path.join(X.RES, "TEST_HANG20_V3.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"cpu": cpu, "test": test}[sys.argv[1]]()
