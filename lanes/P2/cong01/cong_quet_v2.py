# -*- coding: utf-8 -*-
"""P2 — CONG 01: DUONG DANH DOI tren 47 nhom kenh tieng Anh moi (14/12, THAM DO, GPU fp32).

cong_v2.py do cong o MOT nguong (phan vi 90 % tep that tu nhien). O day quet nguong cong de so thang voi duong «max»
(lanes/P2/tham_do/KET_QUA_MAX_NOI.md) o cung muc vu oan:
  * phan vi Q cua diem cong tep that (cung ngon ngu, fold khac): Q cang CAO -> nguong cong cang cao, cong go nhieu nhan 02 / 03 hon (it vu oan hon, bat it hon);
  * hai quan the dat nguong cong: «tn» = chi tep that tu nhien (luat P0 cau 8) · «gop» = tu nhien + tep that ngoai doi BO CU
    (scrapevi / scrapeen / p2x_caovi, khong giu rieng) — cau 2 cua thu 0312.
Cong = ban v1 cua cong_v2.py (bien the C, KHONG hoc p2x_caoen / p2x_caoensua) -> hai bo moi la nguon chua thay o moi diem quet,
ca voi mo hinh cong lan nguong cong. Nhan he thong: nguong kenh tu nhien (luat diem). Tep duoi nguong cong dang bi gan 02 / 03 -> 01.
So THAM DO (tap kiem thu cua ca nhom): khong chon Q tren bang nay.

Chay: PYTHONPATH="$PWD/.cache/gpu_lib" bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/cong01/cong_quet_v2.py
      .venv/Scripts/python.exe lanes/P2/cong01/cong_quet_v2.py selftest"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

import cong_v2 as CV  # noqa: E402

HC, MP = CV.HC, CV.MP
OUT_MD = os.path.join(HERE, "KET_QUA_CONG_QUET_V2.md")
Q_QUET = (None, 0.95, 0.90, 0.85, 0.80, 0.70, 0.60)      # None = khong cong
QUAN_THE = ("tn", "gop")
D_VO_MIN = 0.01                 # vu oan giam duoi 1 diem (~4 tep / 373) thi khong bao ti gia: nhieu


def nguong_cong_q(y_tn, lang_tn, fold_tn, s_tn, q: float, ngoai: tuple | None = None) -> dict:
    """{(lang, fold): phan vi q diem cong tep that cung ngon ngu o fold khac}. ngoai = (y, lang, fold, s) cua tep ngoai doi duoc phep gop. Ham thuan."""
    th = {}
    for lg in sorted(set(lang_tn)):
        for f in range(5):
            v = [s_tn[(y_tn == 0) & (lang_tn == lg) & (fold_tn != f)]]
            if ngoai is not None:
                y, lang, fold, s = ngoai
                v.append(s[(y == 0) & (lang == lg) & (fold != f)])
            th[(lg, f)] = float(np.quantile(np.concatenate(v), q))
    return th


def cong_bao(th: dict, lang, fold, s) -> np.ndarray:
    return np.array([x >= th[(lg, int(f))] for x, lg, f in zip(s, lang, fold)])


def ten_q(q: float | None) -> str:
    return "không cổng" if q is None else f"{100 * q:g} %".replace(".", ",")


def chay() -> None:
    from v6.product import calib as CB
    sys.stdout.reconfigure(encoding="utf-8")
    MP.TAGS = {**MP.TAGS, CV.TAG_EN: ("p2x_caoen",), CV.TAG_SUA: ("p2x_caoensua",)}
    with open(os.path.join(MP.RES, "lencal_v9F.json"), encoding="utf-8") as fh:
        lencal = json.load(fh)
    calib = CB.load("h2")
    teps, _ = MP.nap_cao()
    L0, khop = MP.kiem_tai_tao(teps, lencal, calib)
    print(L0[0].strip(), flush=True)
    if khop < MP.KHOP_TOI_THIEU:
        raise SystemExit("giai ma lai lech san pham: dung")
    from giu_rieng import la_giu_rieng
    ctx = MP.tao_ctx()
    tn, ng = CV.nap_tn(ctx), CV.nap_ngoai(teps, la_giu_rieng)
    s_tn, s_ng = CV.oof(tn, ng, "v1")
    print("cong v1 xong", flush=True)
    cu = ~ng.moi                                                   # tep ngoai doi bo cu: duoc gop vao nguong cong
    gop = (ng.y[cu], ng.lang[cu], ng.fold[cu], s_ng[cu])
    ids = [t.id for t in ng.teps]
    en_moi = ng.moi & (ng.lang == "en")
    a, b = en_moi & (ng.y == 0), en_moi & (ng.y == 1)
    if not a.any() or not b.any():
        raise SystemExit("tap moi en rong")
    nhom = np.array([t.nhom for t in ng.teps])
    ctx.dat_ngoai(None, "tn")
    KQ = []
    for ns, q_ns in MP.NGAN_SACH.items():
        T = MP.nguong_bang(ctx, q_ns)
        nh = MP.cham_het(ng.teps, lambda t, n, T=T: T[(t.lang, t.fold)], False, lencal, calib)
        for qt in QUAN_THE:
            for q in Q_QUET:
                if q is None and qt != QUAN_THE[0]:
                    continue
                if q is None:
                    gate, bao_that = None, float("nan")
                else:
                    th = nguong_cong_q(tn.y, tn.lang, tn.fold, s_tn, q, gop if qt == "gop" else None)
                    g_ng = cong_bao(th, ng.lang, ng.fold, s_ng)
                    gate = {**dict(zip(tn.ids, map(bool, cong_bao(th, tn.lang, tn.fold, s_tn)))), **dict(zip(ids, map(bool, g_ng)))}
                    bao_that = float(g_ng[a].mean())
                nc = HC.ap_cong_nhan(nh, gate)
                ed = np.array([nc[i][0] in HC.ED for i in ids])
                KQ.append({"ns": ns, "qt": "—" if q is None else qt, "q": q, "bao_that": bao_that,
                           "vu_oan": CV.ty(list(ed[a]), list(nhom[a])), "bat": CV.ty(list(ed[b]), list(nhom[b])),
                           "vo": float(ed[a].mean()), "b": float(ed[b].mean()), "tn": HC.he_thong_tn(ctx, gate, HC.NS[ns])})
        print(ns, "xong", flush=True)
    L = lap_bao_cao(KQ, int(a.sum()), int(b.sum()), len(set(nhom[en_moi])))
    with open(OUT_MD, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L))
    print("->", OUT_MD)


def ti_gia(goc: dict, r: dict) -> str:
    """Diem bat mat cho moi diem vu oan giam, so voi hang «khong cong» cung ngan sach. Ham thuan."""
    d_vo = goc["vo"] - r["vo"]
    return "—" if d_vo < D_VO_MIN else CV.phay(f"{(goc['b'] - r['b']) / d_vo:.1f}")


def lap_bao_cao(KQ: list[dict], n_that: int, n_sua: int, n_nhom: int) -> list[str]:
    pc = lambda x: CV.phay(f"{100 * x:.1f} %")                                              # noqa: E731
    L = ["# Cổng 01 — đường đánh đổi trên 47 nhóm kênh tiếng Anh mới (THĂM DÒ, GPU fp32)", "",
         "Sinh bởi `lanes/P2/cong01/cong_quet_v2.py`. Cổng = bản v1 của `cong_v2.py` (không học `p2x_caoen` / `p2x_caoensua`), cắm lên "
         "ngưỡng kênh tự nhiên. Ngưỡng cổng = phân vị Q điểm cổng tệp thật cùng ngôn ngữ ở fold khác; quần thể **tn** = chỉ tệp thật tự nhiên, "
         "**gop** = thêm tệp thật ngoài đời bộ cũ (`scrapevi`, `scrapeen`, `p2x_caovi`, không giữ riêng).",
         f"Đo trên `p2x_caoen` ({n_that} tệp thật) và `p2x_caoensua` ({n_sua} bản sửa), {n_nhom} nhóm — nguồn chưa thấy ở mọi hàng. "
         "Khoảng 95 %: bootstrap theo nhóm kênh. **Số thăm dò**; không chọn Q trên bảng này.", "",
         "Tỉ giá = số điểm «bắt bản sửa» mất cho mỗi điểm vu oan giảm, so với hàng «không cổng» cùng ngân sách. "
         "Đường «max» (`lanes/P2/tham_do/KET_QUA_MAX_NOI.md`, cùng hai bộ): ns3 «max» cũ 4,6 % vu oan / 48,7 % bắt (tỉ giá 2,5); "
         "F «max» cũ 7,2 % / 57,6 % (tỉ giá 1,6).", "",
         "| Ngân sách | Quần thể ngưỡng cổng | Q | Cổng báo tệp thật mới | Vu oan `p2x_caoen` | Bắt `p2x_caoensua` | Tỉ giá | Req 4 natvi | Req 2 natvi | Req 4 naten | Req 2 naten |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    goc = {r["ns"]: r for r in KQ if r["q"] is None}
    for r in KQ:
        v = r["tn"]
        L.append(f"| {r['ns']} | {r['qt']} | {ten_q(r['q'])} | {'—' if r['q'] is None else pc(r['bao_that'])} | {r['vu_oan']} | {r['bat']} | "
                 f"{ti_gia(goc[r['ns']], r)} | {pc(v['vi'][1])} | {pc(v['vi'][0])} | {pc(v['en'][1])} | {pc(v['en'][0])} |")
    L += ["", "Đọc bảng:",
          "- Q là phân vị trên tệp thật của quần thể đặt ngưỡng: «tn, 90 %» là luật tạm của P0 (≤ 10 % tệp thật **tự nhiên** bị cổng báo).",
          "- Cột «cổng báo tệp thật mới» so với đích ≤ 10 % cho thấy ngưỡng cổng có giữ được tỉ lệ đó trên nguồn chưa thấy không.",
          "- Cổng chỉ gỡ nhãn 02 / 03 → 01, nên vu oan và mức bắt chỉ giảm theo Q; cổng không thêm được phát hiện nào.",
          "- Req 4 / Req 2 natvi, naten: OOF tập tự nhiên sau khi cắm cùng cổng (ngưỡng cổng theo fold khác).", ""]
    return L


def selftest() -> None:
    y, lang, fold = np.array([0, 0, 1, 0]), np.array(["vi"] * 4), np.array([0, 1, 1, 2])
    s = np.array([0.1, 0.2, 0.9, 0.3])
    th = nguong_cong_q(y, lang, fold, s, 0.9)
    assert th == HC.nguong_cong(HC.Bo(list("abcd"), None, None, y, fold, lang, "tn"), s)          # Q = 0,90 trung luat ban 1
    thg = nguong_cong_q(y, lang, fold, s, 0.5, (np.array([0, 1]), np.array(["vi", "vi"]), np.array([3, 3]), np.array([5.0, 9.0])))
    assert thg[("vi", 1)] == np.quantile([0.1, 0.3, 5.0], 0.5) and thg[("vi", 3)] == np.quantile([0.1, 0.2, 0.3], 0.5)
    assert list(cong_bao(th, lang, fold, s)) == [x >= th[("vi", f)] for x, f in zip(s, fold)]
    assert ten_q(None) == "không cổng" and ten_q(0.9) == "90 %"
    assert ti_gia({"vo": 0.08, "b": 0.57}, {"vo": 0.06, "b": 0.56}) == "0,5" and ti_gia({"vo": 0.08, "b": 0.57}, {"vo": 0.075, "b": 0.57}) == "—"
    print("cong_quet_v2 selftest dat")


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        selftest()
    else:
        chay()
