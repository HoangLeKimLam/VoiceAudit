# -*- coding: utf-8 -*-
"""Hàng 20 · 20-D vòng 2 trên ĐƯỜNG SẢN PHẨM (XLS-R int8 CPU) và mở p1_noichong_v4. NHAT_KY_P1 2.175 / 2.177.

LUẬT CHỐT TRƯỚC (viết trước khi có số chấm dev của vòng 2):
  * Lựa chọn (tỉ lệ cứng / mềm, t) lấy lại từ số GPU đã lưu (.tmp_v6/results/hang20_1212/xlsr20_v2_tile.npz) bằng ĐÚNG khoá của
    hang20_xlsr_1212.bang (qua cổng, số đúng, −oan, cứng trước mềm, t nhỏ trước) trên dev mới — không chọn lại trên CPU.
  * XLS-R int8 CPU 4 luồng như hang20_cpu_1112.nap_cpu (= v6.product.pipeline.Product(int8=True, threads=4)); đầu dò .tmp_v6/ovx/dau_v2_s1212.pt.
  * `cpu`: đo dev mới (168) + p1_noichong_v2 (120). Báo khớp quyết định với GPU và |Δ| tỉ lệ. ĐIỀU KIỆN HỎI MỞ TEST: cổng 2.102 QUA trên
    CPU ở CẢ dev mới VÀ v2. Không qua → dừng.
  * `test --mo`: chỉ chạy khi `cpu` đạt (CPU_HANG20_V2.json) VÀ Huấn đã duyệt mở. Mở p1_noichong_v4 MỘT lần, đường CPU int8, cùng lựa chọn.
    Đáp án r = cases.noi_chong_pct_do; dương r > 12, âm r < 8, biên bỏ. Cổng 2.102 trên toàn bộ v4 = kết quả hàng 20 vòng 2.
    Báo kèm: theo ngôn ngữ, ở t = 10 %, và từng cặp bỏ sót / cảnh báo oan. Dấu đã mở DA_MO_V4.txt; có dấu thì từ chối chạy lại.
Lệnh: .venv/Scripts/python.exe experts/P1/coverage/hang20_cpu_1212.py cpu | test --mo
"""
from __future__ import annotations

import datetime
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hang20_xlsr_1212 as G  # noqa: E402  (đặt H.RES / H.CK của vòng 2)
import hang20_cpu_1112 as C1  # noqa: E402  (nap_cpu)

H = G.H
H.CK = G.CK                                          # nap_cpu đọc H.CK → đầu dò vòng 2
J = os.path.join(H.RES, "CPU_HANG20_V2.json")
DAU_MO = os.path.join(H.RES, "DA_MO_V4.txt")
V4 = os.path.join(H.XG.V6, "p1_noichong_v4")


def chon(E: dict, D: dict) -> tuple:
    """(j, t) như hang20_xlsr_1212.bang."""
    r, o = np.array([x[1] for x in D["chon"]]), np.array([x[2] for x in D["chon"]])
    k = max(((*H.khoa(H.cong(E["chon"][:, j], r, o, t)), -j, -t), j, t) for j in (0, 1) for t in range(6, 21))
    return k[1], float(k[2])


def dong(ten: str, c: dict) -> str:
    return (f"| {ten} | {c['o'][20][0]}/{c['o'][20][1]} | {c['o'][40][0]}/{c['o'][40][1]} | {c['bat'][0]}/{c['bat'][1]} "
            f"(Wilson dưới {100 * H.wilson_duoi(*c['bat']):.0f} %) | {c['oan'][0]}/{c['oan'][1]} | {'có' if c['qua'] else 'không'} |")


def cpu() -> None:
    D = G.ds()
    E = dict(np.load(os.path.join(H.RES, "xlsr20_v2_tile.npz")))
    j, t = chon(E, D)
    ten = ("cứng", "mềm")[j]
    m, fx, dau = C1.nap_cpu()
    L = [f"# Hàng 20 · 20-D vòng 2 trên đường sản phẩm (XLS-R int8 CPU, 4 luồng) · tỉ lệ {ten} > {t:g} %", "",
         "| bộ | ô 20 % | ô 40 % | bắt dương | cảnh báo oan | qua cổng | khớp quyết định GPU | |Δ| TB (điểm %) |", "|---|---|---|---|---|---|---|---|"]
    out = {}
    for k in ("chon", "v2"):
        e = H.danh_gia(dau, m, fx, D[k], "cpu")[:, j]
        r, o = np.array([x[1] for x in D[k]]), np.array([x[2] for x in D[k]])
        c = H.cong(e, r, o, t)
        g = E[k][:, j]
        out[k] = c["qua"]
        L.append(dong(k, c) + f" {int(((e > t) == (g > t)).sum())}/{len(e)} | {np.abs(e - g).mean():.2f} |")
    di = out["chon"] and out["v2"]
    L += ["", f"**Điều kiện hỏi mở p1_noichong_v4: {'ĐẠT — hỏi Huấn' if di else 'KHÔNG ĐẠT — dừng, không mở'}**"]
    json.dump({"j": j, "t": t, "qua_dev": out["chon"], "qua_v2": out["v2"], "duoc_hoi_mo": di}, open(J, "w", encoding="utf-8"))
    open(os.path.join(H.RES, "CPU_HANG20_V2.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def test() -> None:
    if "--mo" not in sys.argv:
        raise SystemExit("cần cờ --mo (chỉ dùng sau khi Huấn duyệt mở)")
    if os.path.exists(DAU_MO):
        raise SystemExit(f"p1_noichong_v4 đã mở ({DAU_MO}); không chạy lại")
    cf = json.load(open(J, encoding="utf-8"))
    if not cf["duoc_hoi_mo"]:
        raise SystemExit("bước cpu chưa đạt; không mở test")
    j, t = cf["j"], cf["t"]
    C = sorted(json.load(open(os.path.join(V4, "cases.json"), encoding="utf-8")), key=lambda c: c["file"])
    P = {p["file"].split("p1_noichong_v4/", 1)[-1]: p for p in map(json.loads, open(os.path.join(V4, "provenance.jsonl"), encoding="utf-8"))}
    open(DAU_MO, "w", encoding="utf-8").write(f"mở lúc {datetime.datetime.now():%F %H:%M} · {len(C)} tệp · CPU int8 · tỉ lệ {('cứng', 'mềm')[j]} > {t:g}\n")
    m, fx, dau = C1.nap_cpu()
    e = H.danh_gia(dau, m, fx, [(os.path.join(V4, c["file"]),) for c in C], "cpu")[:, j]
    r, o = np.array([c["noi_chong_pct_do"] for c in C]), np.array([H._o(c["ca"]) for c in C])
    lg = np.array(["vi" if "_vi_" in c["file"] else "en" for c in C])
    cap = np.array([f"{P[c['file']]['tham_so']['nguoi_b']}" for c in C])
    np.savez(os.path.join(H.RES, "v4_tile_cpu.npz"), tep=np.array([c["file"] for c in C]), est=e, r=r)
    L = [f"# Hàng 20 · p1_noichong_v4 (TEST, mở lần đầu {datetime.datetime.now():%d/%m %H:%M}) · 20-D vòng 2 · CPU int8 · tỉ lệ {('cứng', 'mềm')[j]}", "",
         "| phần | ô 20 % | ô 40 % | bắt dương | cảnh báo oan | qua cổng 2.102 |", "|---|---|---|---|---|---|"]
    L.append(dong(f"**toàn bộ, t {t:g}**", H.cong(e, r, o, t)))
    L.append(dong("toàn bộ, t 10", H.cong(e, r, o, 10.0)))
    L += [dong(f"ngôn ngữ {g}, t {t:g}", H.cong(e[lg == g], r[lg == g], o[lg == g], t)) for g in ("vi", "en")]
    sai = [(C[i]["file"], cap[i], round(float(r[i]), 1), round(float(e[i]), 1)) for i in range(len(C))
           if (r[i] > 12 and e[i] <= t) or (r[i] < 8 and e[i] > t)]
    L += ["", f"Ca sai ({len(sai)}; tệp · người B · r đo · ước):"] + [f"- {a} · {b} · {c} · {d}" for a, b, c, d in sai]
    open(os.path.join(H.RES, "TEST_HANG20_V4.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"cpu": cpu, "test": test}[sys.argv[1]]()
