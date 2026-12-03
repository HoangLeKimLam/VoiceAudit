# -*- coding: utf-8 -*-
"""P2 — KIEM LAI ket qua 27/11 (hoc_lai_giong.py) tren NHOM KENH MOI HOAN TOAN: bo p2x_caovi (ban goc, nhan 01 «co kha nang»).

Cau hoi: ban sao dau «doi giong ca tep» duoc hoc them tep that cao CU (scrapevi / scrapeen) co bot vu oan tren cac nhom kenh tieng Viet
ma KHONG mo hinh nao tung thay (khong fold nao, khong dung de chon gi) hay khong?

Cung cong thuc va luat nguong voi hoc_lai_giong.py (heads2.fit_final; nguong = phan vi 1 - fh cua tep that TU NHIEN o fold khac).
Tep moi duoc cham bang mo hinh cua fold nguoi noi cua no (dinh tuyen fold nhu he thong). Khong tham so nao duoc chon tren bo moi:
bien the va he so lap dat truoc khi cham bo moi lan dau (goc / am_cung_x5 / that_x5 lay nguyen tu 27/11; that_x5_du them khi viet tep nay).
Bien the:  goc · am_cung_x5 · that_x5 (nhu 27/11: mo hinh fold k hoc tep that cao cu cua fold != k)
           · that_x5_du: hoc tep that cao cu cua MOI fold (duoc phep vi nhom moi tach han nhom cu) — cau hinh «hoc het bo cu, do tren bo moi».
Diem cua dau la THU HANG so voi tap hoc (heads2.predict_final) -> thang diem cua cac bien the KHONG so thang duoc voi nhau; chi so o
cung luat nguong / cung muc bat.
Bo moi chi co ban goc -> chi do duoc VU OAN; muc bat (Req 2) tren nhom moi chua do duoc.

Can: .tmp_v6/cache/p2_gop_{scrapevi,scrapeen,p2x_caovi}.npz (trich_gop.py) va luot e2e --tag-e2e cua bo moi.
  bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/dau_ca_tep/kiem_nhom_moi.py [--dung-lai]   ·   ... kiem_nhom_moi.py selftest"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import sys
import time
from math import comb
from typing import Any, Iterable, Mapping

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import hoc_lai_giong as H  # noqa: E402

BO_MOI = "p2x_caovi"
BO_SUA = "p2x_caovisua"                                              # ban sua dung tu chinh cac nhom moi (dung_ban_sua.py); co thi do them muc bat
BO_DOI_CHIEU = ("scrapevi", "scrapeen", "natvi", "naten")           # bo co the nam trong tap hoc -> phai tach han bo moi
# (ten, khoa mat na tep cao cu duoc them, so lan lap, du = hoc ca fold k cua tep cao cu)
BIEN_THE = (("goc", None, 0, False), ("am_cung_x5", "am_cung", 5, False), ("that_x5", "that", 5, False), ("that_x5_du", "that", 5, True))
MUC_VU_OAN = (0.03, 0.05, 0.10)                                      # so o cung muc vu oan tren tep that MOI
MUC_FH = (0.0025, 0.005, 0.01, 0.02, 0.03)                            # 0,005 = ngan sach he thong; cac muc khac chi de xem do nhay
N_BOOT = 4000
PKL = os.path.join(H.CACHE, "p2_giong_nhommoi.pkl")


def doc_manifest(bo: str) -> list[dict]:
    with open(os.path.join(BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8") as fh:
        return json.load(fh)


def khoa_nguon(man: Iterable[Mapping[str, Any]]) -> set[tuple[str, str]]:
    """Moi khoa nguon goc cua mot bo: nguoi noi / nhom, ban ghi, doan host, video, kenh."""
    out: set[tuple[str, str]] = set()
    for e in man:
        m, sc = e.get("meta") or {}, (e.get("meta") or {}).get("scrape") or {}
        for loai, v in (("nguoi", m.get("person")), ("nguoi", m.get("speaker")), ("ban_ghi", m.get("recording")), ("host", m.get("host_file")),
                        ("video", sc.get("video_id")), ("kenh", sc.get("channel_id"))):
            if v:
                out.add((loai, str(v)))
    return out


def kiem_tach(man_moi: list[dict]) -> None:
    """Dung neu bo moi chung nguoi noi / ban ghi / host / video / kenh voi bat ky bo nao co the nam trong tap hoc."""
    moi = khoa_nguon(man_moi)
    for bo in BO_DOI_CHIEU:
        if not os.path.exists(os.path.join(BASE, "data_labels", "v6", bo, "manifest.json")):
            continue
        chung = moi & khoa_nguon(doc_manifest(bo))
        if chung:
            raise ValueError(f"bo moi chung nguon voi {bo}: {sorted(chung)[:5]} - phep do khong con la «nhom chua thay»")


def nap_moi(bo: str) -> dict:
    """Tep cua bo moi co vector gop (K1 khong tu choi)."""
    from v6.boundary import detect as D
    man = doc_manifest(bo)
    kiem_tach(man)
    z = np.load(os.path.join(H.CACHE, f"p2_gop_{bo}.npz"))
    vec = {str(i): v for i, v in zip(z["ids"], z["X"])}
    co = [e for e in man if e["id"] in vec]
    if len(co) + len(z["bo"]) != len(man):
        raise ValueError(f"{bo}: {len(man)} dong manifest nhung chi {len(co)} co vector + {len(z['bo'])} K1 bo - chay lai trich_gop.py")
    return {"ids": [e["id"] for e in co], "X": np.stack([vec[e["id"]][H.L12] for e in co]),
            "fold": np.array([D.person_fold(e["meta"]) for e in co]), "nhom": np.array([str(e["meta"].get("person")) for e in co]),
            "lang": np.array(["vi"] * len(co)), "bo_k1": len(z["bo"])}


def nap_sua(bo: str) -> dict | None:
    """Ban sua cua nhom moi co vector gop; y = co doi giong ca tep (cong cu P2 dung lai). None neu chua co bo / vector."""
    from v6.boundary import detect as D
    pv = os.path.join(H.CACHE, f"p2_gop_{bo}.npz")
    if not (os.path.exists(pv) and os.path.exists(os.path.join(BASE, "data_labels", "v6", bo, "manifest.json"))):
        return None
    z = np.load(pv)
    vec = {str(i): v for i, v in zip(z["ids"], z["X"])}
    co = [e for e in doc_manifest(bo) if e["id"] in vec]
    return {"ids": [e["id"] for e in co], "X": np.stack([vec[e["id"]][H.L12] for e in co]), "fold": np.array([D.person_fold(e["meta"]) for e in co]),
            "nhom": np.array([str(e["meta"].get("person")) for e in co]), "lang": np.array(["vi"] * len(co)), "kind": np.array([e["kind"] for e in co]),
            "y": np.array([int(H.L2_GIONG in (e["meta"].get("level2") or [])) for e in co])}


def mat_na_hoc(them: np.ndarray, fold_cu: np.ndarray, k: int, du: bool) -> np.ndarray:
    """Tep cao CU duoc dua vao tap hoc cua mo hinh fold k. du = True: lay ca fold k (chi hop le khi tap do tach han nhom cu)."""
    return them.copy() if du else them & (fold_cu != k)


def cham(N: dict, S: dict, M: dict, Q: dict | None, them: np.ndarray, lap: int, du: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Diem ngoai mau: tap tu nhien, tap cao cu (vo nghia khi du = True -> NaN), tap moi (ban goc), ban sua cua nhom moi (rong neu khong co)."""
    from v6.boundary import heads2 as H2
    pn, ps, pm = np.zeros(len(N["ids"])), np.full(len(S["ids"]), np.nan), np.zeros(len(M["ids"]))
    pq = np.zeros(len(Q["ids"])) if Q else np.zeros(0)
    for k in range(5):
        trs = mat_na_hoc(them, S["fold"], k, du)
        Xtr = np.concatenate([N["X"][N["fold"] != k]] + [S["X"][trs]] * lap)
        ytr = np.concatenate([N["y"][N["fold"] != k]] + [S["y"][trs]] * lap)
        m = H2.fit_final(Xtr, ytr, H.N_PCA)
        for D_, p, bo_qua in ((N, pn, False), (S, ps, du), (M, pm, False), (Q, pq, Q is None)):
            if bo_qua:
                continue
            te = D_["fold"] == k
            if te.any():
                p[te] = H2.predict_final(m, D_["X"][te])
    return pn, ps, pm, pq


def ci_nhom(co: np.ndarray, nhom: np.ndarray, n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float]:
    """Khoang 95 % cua ti le, lay mau lai theo nhom kenh (tep cung kenh khong doc lap)."""
    gs = [co[nhom == g].astype(int) for g in sorted(set(nhom))]
    rng = random.Random(seed)
    xs = []
    for _ in range(n_boot):
        pick = [gs[rng.randrange(len(gs))] for _ in gs]
        xs.append(sum(int(g.sum()) for g in pick) / max(1, sum(len(g) for g in pick)))
    xs.sort()
    return xs[int(0.025 * n_boot)], xs[int(0.975 * n_boot) - 1]


def chan_tren_nhom(n_nhom: int) -> float:
    """Khi 0 nhom bi dinh trong n nhom: chan tren 95 % mot phia cua ti le NHOM bi dinh (1 - 0,05^(1/n))."""
    return 1 - 0.05 ** (1 / n_nhom)


def o(co: np.ndarray, nhom: np.ndarray) -> str:
    """«k/n = x % (khoang 95 % theo nhom)». Khi k = 0, lay mau lai luon cho 0–0 nen thay bang chan tren theo so nhom."""
    if not co.any():
        n = len(set(nhom))
        return f"0/{len(co)} = 0.0 % (0/{n} nhóm; chặn trên 95 %: ≤ {chan_tren_nhom(n) * 100:.0f} % số nhóm)"
    lo, hi = ci_nhom(co, nhom)
    return f"{int(co.sum())}/{len(co)} = {co.mean() * 100:.1f} % ({lo * 100:.1f}–{hi * 100:.1f})"


def dau_nhom(giam: int, tang: int) -> float:
    """Kiem dinh dau chinh xac hai phia tren so NHOM giam / tang."""
    n = giam + tang
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, j) for j in range(0, min(giam, tang) + 1)) / 2 ** n)


def bang_dau(N: dict, S: dict, M: dict, KQ: dict) -> list[str]:
    L = ["## 1. Riêng đầu «đổi giọng cả tệp» ở ngưỡng theo luật hệ thống (fh = 0,005, đặt trên tệp thật tự nhiên)\n",
         "Ngoặc: khoảng 95 % lấy mẫu lại theo nhóm kênh. Hai cột cuối là mức bắt trên tập tự nhiên và trên tệp cào CŨ đã sửa; "
         "mức bắt trên chính nhóm kênh mới ở mục 2b (nếu đã dựng bộ bản sửa).\n",
         "| Biến thể | **Vu oan trên nhóm kênh MỚI (vi)** | Nhóm mới bị vu oan | Vu oan tệp thật cào cũ vi | Vu oan tệp thật tự nhiên vi (OOF) | Bắt đổi giọng tự nhiên vi (OOF) | Bắt đổi giọng trên tệp cào cũ vi |",
         "|---|---|---|---|---|---|---|"]
    vi_n, vi_s = N["lang"] == "vi", S["lang"] == "vi"
    for ten, _, _, du in BIEN_THE:
        r = KQ[ten]
        vm, vn = H.vuot(r["pm"], M["lang"], M["fold"], r["T"]), H.vuot(r["pn"], N["lang"], N["fold"], r["T"])
        cu = bat_cu = "— (đã học)"
        if not du:
            vs = H.vuot(r["ps"], S["lang"], S["fold"], r["T"])
            rs, ds = vi_s & S["that"], vi_s & (S["y"] == 1)
            cu, bat_cu = H.ti_le(int(vs[rs].sum()), int(rs.sum())), H.ti_le(int(vs[ds].sum()), int(ds.sum()))
        rn, dn = vi_n & N["that"], vi_n & N["goc"] & (N["y"] == 1)
        L.append(f"| {ten} | **{o(vm, M['nhom'])}** | {len(set(M['nhom'][vm]))}/{len(set(M['nhom']))} | {cu} | "
                 f"{H.ti_le(int(vn[rn].sum()), int(rn.sum()))} | {H.ti_le(int(vn[dn].sum()), int(dn.sum()))} | {bat_cu} |")
    v0 = H.vuot(KQ["goc"]["pm"], M["lang"], M["fold"], KQ["goc"]["T"])
    L.append("\nTheo fold người nói của bộ mới (tệp · vu oan của `goc`): "
             + " · ".join(f"fold {k}: {int((M['fold'] == k).sum())} · {int(v0[M['fold'] == k].sum())}" for k in range(5)) + ".")
    return L


def bang_do_nhay(N: dict, M: dict, KQ: dict) -> list[str]:
    """Con so o nguong he thong co mong manh khong: quet ngan sach fh, so o cung muc bat, AUC, khoang cach toi nguong."""
    dn = (N["lang"] == "vi") & N["goc"] & (N["y"] == 1)
    L = ["\n## 2. Độ nhạy theo ngưỡng (để biết con số ở mục 1 có mong manh không)\n",
         "Mỗi ô: vu oan trên nhóm mới / mức bắt đổi giọng tự nhiên vi, khi ngưỡng đặt theo ngân sách fh (0,005 là ngân sách hệ thống; các mức khác chỉ để xem xu hướng, không phải đề xuất).\n",
         "| Biến thể | " + " | ".join(f"fh = {f}" for f in MUC_FH) + " | Vu oan mới ở cùng mức bắt với `goc` | AUC đổi giọng tự nhiên / thật MỚI | Tệp mới sát dưới ngưỡng hệ thống (≤ 0,01 · ≤ 0,02) |",
         "|---|" + "---|" * (len(MUC_FH) + 3)]
    muc = float(H.vuot(KQ["goc"]["pn"], N["lang"], N["fold"], KQ["goc"]["T"])[dn].mean())
    for ten, _, _, _ in BIEN_THE:
        pn, pm = KQ[ten]["pn"], KQ[ten]["pm"]
        cot = []
        for f in MUC_FH:
            T = H.nguong(pn, N["that"], N["lang"], N["fold"], f)
            cot.append(f"{int(H.vuot(pm, M['lang'], M['fold'], T).sum())} / {H.vuot(pn, N['lang'], N['fold'], T)[dn].mean() * 100:.0f} %")
        t = float(np.quantile(pn[dn], 1 - muc))
        Tm = np.array([KQ[ten]["T"][("vi", int(k))] for k in M["fold"]])
        sat = [int(((pm < Tm) & (pm >= Tm - d)).sum()) for d in (0.01, 0.02)]
        L.append(f"| {ten} | " + " | ".join(cot) + f" | {int((pm >= t).sum())}/{len(pm)} (bắt {muc * 100:.0f} %) | {H.auc(pn[dn], pm):.3f} | {sat[0]} · {sat[1]} |")
    return L


def bang_bat_moi(N: dict, M: dict, Q: dict, KQ: dict) -> list[str]:
    """Gia phai tra tren CHINH nhom moi: muc bat ban doi giong ca tep (cong cu P2 dung lai) o nguong he thong va o cung muc vu oan."""
    d = Q["y"] == 1
    L = [f"\n## 2b. Mức bắt trên chính nhóm kênh mới (bộ `{BO_SUA}`: {int(d.sum())} tệp đổi giọng cả tệp / {len(set(Q['nhom'][d]))} nhóm, công cụ P2 dựng lại)\n",
         "Cột «cùng mức vu oan»: ngưỡng đặt ngay trên điểm tệp thật MỚI để vu oan bằng đúng mức đó (chỉ để chẩn đoán, không phải ngưỡng dùng được). "
         "Nếu biến thể chỉ hạ điểm cả kiểu nguồn thì các cột này không đổi so với `goc`; nếu tách tốt hơn thì tăng.\n",
         "| Biến thể | Vu oan tệp thật mới | **Bắt đổi giọng mới ở ngưỡng hệ thống** | "
         + " | ".join(f"Bắt ở vu oan mới {m * 100:.0f} %" for m in MUC_VU_OAN) + " | AUC đổi giọng mới / thật mới | Bị báo trong các loại sửa KHÁC (không đổi giọng cả tệp) |",
         "|---|---|---|" + "---|" * (len(MUC_VU_OAN) + 2)]
    for ten, _, _, _ in BIEN_THE:
        r = KQ[ten]
        vm, vq = H.vuot(r["pm"], M["lang"], M["fold"], r["T"]), H.vuot(r["pq"], Q["lang"], Q["fold"], r["T"])
        cung = [f"{(r['pq'][d] > float(np.quantile(r['pm'], 1 - m))).mean() * 100:.1f} %" for m in MUC_VU_OAN]
        L.append(f"| {ten} | {H.ti_le(int(vm.sum()), len(vm))} | **{o(vq[d], Q['nhom'][d])}** | " + " | ".join(cung)
                 + f" | {H.auc(r['pq'][d], r['pm']):.3f} | {H.ti_le(int(vq[~d].sum()), int((~d).sum()))} |")
    return L


def bang_cap(M: dict, KQ: dict) -> list[str]:
    L = ["\n## 3. So cặp với `goc` trên nhóm kênh mới\n",
         "Bằng chứng nên đọc là cột theo NHÓM KÊNH (kiểm định dấu chính xác, hai phía). p theo tệp (McNemar) lạc quan vì tệp cùng kênh không độc lập; "
         "ba biến thể so trên cùng một bộ, chưa hiệu chỉnh so sánh nhiều lần.\n",
         "| Biến thể | Nhóm kênh giảm | Nhóm kênh tăng | p theo nhóm | chỉ `goc` vu oan (tệp) | chỉ biến thể vu oan (tệp) | p theo tệp |", "|---|---|---|---|---|---|---|"]
    v0 = H.vuot(KQ["goc"]["pm"], M["lang"], M["fold"], KQ["goc"]["T"])
    for ten, _, _, _ in BIEN_THE[1:]:
        v = H.vuot(KQ[ten]["pm"], M["lang"], M["fold"], KQ[ten]["T"])
        x, y, p = H.mcnemar(v0, v)
        d = [int(v[M["nhom"] == g].sum()) - int(v0[M["nhom"] == g].sum()) for g in sorted(set(M["nhom"]))]
        giam, tang = sum(k < 0 for k in d), sum(k > 0 for k in d)
        L.append(f"| {ten} | {giam} | {tang} | {dau_nhom(giam, tang):.3f} | {x} | {y} | {p:.4f} |")
    return L


def bang_he_thong(M: dict, KQ: dict, E: dict) -> list[str]:
    """Thay quyet dinh cua dau doi giong ca tep trong luot e2e cua bo moi, cac kenh khac giu nguyen (nhu hoc_lai_giong.bang_he_thong)."""
    idx = {i: n for n, i in enumerate(M["ids"])}
    ids = [i for i in E if i in idx]
    nhom = np.array([M["nhom"][idx[i]] for i in ids])
    L = ["\n## 4. Mô phỏng nhãn hệ thống trên bộ mới (thay quyết định của riêng đầu này, các kênh khác giữ nguyên)\n",
         f"Trên {len(ids)} tệp của lượt e2e. Luật mô phỏng: đầu nổ khi điểm ≥ ngưỡng điểm. Bản sao của P2 (`goc`) học trên tập nhỏ hơn đầu sản phẩm nên "
         "KHÔNG bằng đầu sản phẩm; so đúng là `goc` → biến thể. Dòng «tắt hẳn đầu này» là sàn do các kênh khác gây ra: một biến thể chạm sàn "
         "nghĩa là đầu này không còn nổ trên bộ mới, không phải cả hệ thống đã đạt mức đó.\n",
         "| Biến thể | Vu oan (02 / 03) | 04 vùng xám | Không ra 01 |", "|---|---|---|---|"]

    def dong(ten: str, no: dict | None) -> str:
        got = np.array([E[i]["got"] if no is None else H.nhan_moi(E[i]["l2_khac"], no[i], E[i]["got"], E[i]["xam_khac"]) for i in ids])
        return f"| {ten} | **{o(np.isin(got, H.FA), nhom)}** | {H.ti_le(int((got == '04').sum()), len(ids))} | {H.ti_le(int((got != '01').sum()), len(ids))} |"

    L.append(dong("sản phẩm thật (lượt e2e, có hiệu chỉnh + vùng xám)", None))
    L.append(dong("đầu sản phẩm, luật điểm", {i: E[i]["giong_diem"] for i in ids}))
    L.append(dong("tắt hẳn đầu này (sàn)", {i: False for i in ids}))
    for ten, _, _, _ in BIEN_THE:
        v = H.vuot(KQ[ten]["pm"], M["lang"], M["fold"], KQ[ten]["T"])
        L.append(dong(ten, {i: bool(v[idx[i]]) for i in ids}))
    return L


GIOI_HAN = ["\n## 5. Giới hạn phải đọc kèm\n",
            "- **Mức bắt trên nhóm mới (mục 2b) dựa trên bản đổi giọng do P2 dựng lại** (`lanes/P2/cao/cong_cu_02.py`). Đối chứng cho thấy bản dựng lại "
            "cho điểm đầu đổi giọng trùng bản của nhóm (`lanes/P2/cao/KET_QUA_BAN_SUA.md`, mục A), nhưng chỉ phủ 6 họ công cụ trong bộ dựng của nhóm.",
            "- **«Nhóm kênh chưa thấy», chưa phải «kiểu nguồn chưa thấy».** Bộ mới và tệp cào cũ cùng nền tảng, cùng chuỗi cào, cùng kiểu mã hoá; tập tự nhiên thì khác. "
            "Mô hình có thể đang học «tệp kiểu YouTube = thật» — hạ điểm cả tệp thật lẫn tệp sửa của kiểu nguồn này. Kết quả không nói gì về cuộc gọi, ứng dụng nhắn tin, thiết bị khác.",
            "- **Vu oan của `goc` nằm ở ít nhóm** (xem dòng theo fold ở mục 1 và cột nhóm ở mục 3), nên hiệu ứng dựa trên vài nhóm kênh.",
            "- **Một lần chạy, và học lại không cho đúng cùng một số.** Cùng công thức, cùng dữ liệu, `goc` lần 27/11 so với lần này: bắt đổi giọng tự nhiên vi "
            "67,7 → 69,0 %; bắt trên tệp cào cũ vi 61,5 → 65,9 %; vu oan tệp thật cào cũ vi 40 → 39 tệp. Chưa tìm nguyên nhân (nghi do số luồng). "
            "Chênh lệch nhỏ hơn mức này không nên đọc là có thật.",
            "- Vector của tệp cào trích bằng GPU fp32; chưa kiểm vector tập tự nhiên trong gói có cùng cấu hình trích hay không.",
            "- Bộ cào là tập kiểm thử của nhóm: số ở đây là thăm dò để chọn hướng."]


def selftest() -> None:
    them, fold = np.array([1, 1, 0, 1], bool), np.array([0, 1, 1, 2])
    assert list(mat_na_hoc(them, fold, 1, False)) == [True, False, False, True] and list(mat_na_hoc(them, fold, 1, True)) == [True, True, False, True]
    co, nhom = np.array([1, 1, 0, 0, 0, 0], bool), np.array(["a", "a", "b", "b", "c", "c"])
    lo, hi = ci_nhom(co, nhom, n_boot=500)
    assert 0.0 <= lo <= 2 / 6 <= hi <= 1.0 and ci_nhom(co, nhom, n_boot=500) == (lo, hi)
    assert o(co, nhom).startswith("2/6 = 33.3 %") and o(np.zeros(6, bool), nhom).startswith("0/6 = 0.0 % (0/3 nhóm; chặn trên 95 %: ≤ 63 %")
    assert abs(chan_tren_nhom(37) - 0.0778) < 1e-3 and abs(chan_tren_nhom(1) - 0.95) < 1e-12
    assert dau_nhom(4, 0) == 0.125 and dau_nhom(0, 0) == 1.0 and dau_nhom(3, 3) == 1.0
    a = [{"meta": {"person": "yt:A", "speaker": "yt:A", "recording": "yt:A:v1", "host_file": "yt_v1_s0", "scrape": {"video_id": "v1", "channel_id": "A"}}}]
    b = [{"meta": {"person": "yt:B", "scrape": {"video_id": "v1"}}}]
    assert ("nguoi", "yt:A") in khoa_nguon(a) and khoa_nguon(a) & khoa_nguon(b) == {("video", "v1")} and khoa_nguon([{"meta": {}}]) == set()
    print("selftest dat")


def chay_hoc(N: dict, S: dict, M: dict, Q: dict | None) -> dict:
    t0, KQ = time.time(), {}
    for ten, khoa, lap, du in BIEN_THE:
        pn, ps, pm, pq = cham(N, S, M, Q, S[khoa] if khoa else np.zeros(len(S["ids"]), bool), lap, du)
        KQ[ten] = {"pn": pn, "ps": ps, "pm": pm, "pq": pq, "T": H.nguong(pn, N["that"], N["lang"], N["fold"], H.FH)}
        print(f"  xong {ten} ({time.time() - t0:.0f} s)", flush=True)
    with open(PKL + ".tmp", "wb") as fh:
        pickle.dump({"ids_n": N["ids"], "ids_s": S["ids"], "ids_m": M["ids"], "ids_q": Q["ids"] if Q else [], "kq": KQ}, fh)
    os.replace(PKL + ".tmp", PKL)
    return KQ


def nap_lai(N: dict, S: dict, M: dict, Q: dict | None) -> dict:
    """Dung lai diem da luu (khong hoc lai) — chi khi dung cac tep do."""
    with open(PKL, "rb") as fh:
        z = pickle.load(fh)
    if ((z["ids_n"], z["ids_s"], z["ids_m"], z.get("ids_q", [])) != (N["ids"], S["ids"], M["ids"], Q["ids"] if Q else [])
            or set(z["kq"]) != {b[0] for b in BIEN_THE}):
        raise ValueError(f"{PKL} khong khop du lieu / bien the hien tai - chay lai khong co --dung-lai")
    return z["kq"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="chay", choices=("chay", "selftest"))
    ap.add_argument("--tag-e2e", default="_p2_caovi2_gpu")
    ap.add_argument("--dung-lai", action="store_true", help="dung diem da luu, khong hoc lai")
    ap.add_argument("--out", default=os.path.join(BASE, "lanes", "P2", "dau_ca_tep", "KET_QUA_NHOM_MOI.md"))
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        selftest()
        return 0
    sys.stdout.reconfigure(encoding="utf-8")
    H.uu_tien_thap()
    N, S, M, Q = H.nap_tu_nhien(), H.nap_cao(), nap_moi(BO_MOI), nap_sua(BO_SUA)
    if Q is not None and not set(Q["nhom"]) <= set(M["nhom"]):
        raise ValueError(f"{BO_SUA} co nhom khong thuoc {BO_MOI}")
    print(f"tu nhien {len(N['ids'])} · cao cu {len(S['ids'])} (that {int(S['that'].sum())}) · moi {len(M['ids'])} tep / {len(set(M['nhom']))} nhom "
          f"(K1 bo {M['bo_k1']}) · ban sua cua nhom moi {len(Q['ids']) if Q else 0} tep", flush=True)
    KQ = nap_lai(N, S, M, Q) if a.dung_lai else chay_hoc(N, S, M, Q)
    L = ["# Kiểm lại «đầu đổi giọng cả tệp học thêm tệp thật cào» trên nhóm kênh mới hoàn toàn — THĂM DÒ\n",
         f"Sinh bởi `lanes/P2/dau_ca_tep/kiem_nhom_moi.py`. Bộ đo: `{BO_MOI}`, {len(M['ids'])} tệp bản gốc / {len(set(M['nhom']))} nhóm kênh tiếng Việt. "
         f"Đã kiểm bộ này không chung người nói, bản ghi, đoạn host, video hay kênh với {', '.join(BO_DOI_CHIEU)}. Biến thể và hệ số lặp đặt trước khi chấm bộ này; "
         "không tham số nào được chọn trên bộ này.",
         "Điểm của đầu là thứ hạng so với tập học, nên thang điểm của các biến thể không so thẳng được với nhau; mọi so sánh dưới đây ở cùng luật ngưỡng hoặc cùng mức bắt.\n"]
    L += bang_dau(N, S, M, KQ) + bang_do_nhay(N, M, KQ) + (bang_bat_moi(N, M, Q, KQ) if Q else []) + bang_cap(M, KQ) + bang_he_thong(M, KQ, H.nap_e2e(a.tag_e2e)) + GIOI_HAN
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
