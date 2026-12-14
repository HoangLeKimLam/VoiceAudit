# -*- coding: utf-8 -*-
"""P2 — CONG 01 ban 2 THAM DO (14/12, GPU fp32): cong bien the C (dac trung diem kenh, mang hai lop — tot nhat cua ban 1, hoc_cong.py)
tren 47 nhom kenh tieng Anh moi.

Hai cau hoi:
  1. Cong ban 1 (hoc tu nhien + scrapevi / scrapeen / p2x_caovi / p2x_caovisua) co giu duoc tren nguon chua thay p2x_caoen (tep that)
     + p2x_caoensua (ban sua 02 / 03) khong?
  2. Hoc them cac nhom moi («v2») thi sao — va cam cong vao nhan he thong co cho diem danh doi tot hon duong «max»
     (lanes/P2/tham_do/KET_QUA_MAX_NOI.md: ~2,5 diem bat / diem vu oan) khong?

Chia: p2x_caoen chua co luat giu rieng cua P0 -> o day ap luat crc32 cua giu_rieng.py: nhom «giu» KHONG vao hoc o v2 (tap do sach cua v2),
nhom con lai vao hoc theo fold nhom kenh (OOF). Nhom giu rieng chinh thuc (scrapeen, p2x_caovi) khong vao hoc, khong vao bang.
Mo hinh fold k khong thay fold k cua bat ky quan the nao. Nguong cong (luat P0 cau 8) = phan vi 90 % diem cong tep that TU NHIEN
cung ngon ngu o fold khac; tep duoi nguong dang bi gan 02 / 03 -> 01.
Nhan he thong: giai ma lai diem e2e bang nguong tu nhien (luat diem, nhu tham_do/diem_van_hanh.py hang «tu nhien»).
So THAM DO (tap kiem thu cua ca nhom); khong sua hoc_cong.py, goi experts/P2/cong01_v1 khong doi.

Chay: PYTHONPATH="$PWD/.cache/gpu_lib" bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/cong01/cong_v2.py
      .venv/Scripts/python.exe lanes/P2/cong01/cong_v2.py selftest"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(BASE, "lanes", "P2", "nguong_gop"))
sys.path.insert(0, os.path.join(BASE, "lanes", "P2", "tham_do"))
import numpy as np  # noqa: E402

import hoc_cong as HC  # noqa: E402
import mo_phong as MP  # noqa: E402

OUT_MD = os.path.join(HERE, "KET_QUA_CONG_V2.md")
TAG_EN, TAG_SUA = "_p2_caoen3_gpu", "_p2_caoensua_gpu"
BO_CU = ("scrapevi", "scrapeen", "p2x_caovi", "p2x_caovisua")
BO_MOI = ("p2x_caoen", "p2x_caoensua")
KIEU = "mlp"
SEED_CI = 0


@dataclass
class Ngoai:
    """Tep ngoai doi (khong giu rieng chinh thuc, khong K1 04, nhan 01 / 02 / 03)."""
    teps: list
    X: np.ndarray
    y: np.ndarray
    fold: np.ndarray
    lang: np.ndarray
    moi: np.ndarray          # thuoc BO_MOI
    giu_crc: np.ndarray      # nhom moi ma luat crc32 se giu rieng (khong vao hoc v2)


def dac_trung_tep(t) -> np.ndarray:
    return np.max(np.stack([HC.dac_trung_kenh(np.concatenate([c["pb"][:, :2], c["pr"][:, 2:]], 1),
                                              np.array([c["head"]["nen"], c["head"]["giong"], c["head"].get("ttsf", 0.0)])) for c in t.kenh]), 0)


def nap_ngoai(teps: list, la_giu) -> Ngoai:
    ts = [t for t in teps if t.bo in BO_CU + BO_MOI and not t.giu and not t.k1_04 and t.exp in ("01",) + HC.ED]
    moi = np.array([t.bo in BO_MOI for t in ts])
    return Ngoai(ts, np.stack([dac_trung_tep(t) for t in ts]), np.array([int(t.exp != "01") for t in ts]), np.array([t.fold for t in ts]),
                 np.array([t.lang for t in ts]), moi, np.array([m and bool(la_giu(t.nhom)) for m, t in zip(moi, ts)]))


def nap_tn(ctx) -> HC.Bo:
    """Nhu hoc_cong.nap_tu_nhien nhung chi dac trung kenh (bien the C khong can vector gop)."""
    ids = [i for i in ctx.ids if not ctx.k1_04[i]]
    Xk = np.stack([HC.dac_trung_kenh(np.concatenate([ctx.PB[i][:, :2], ctx.PR[i][:, 2:]], 1), np.asarray(ctx.HP[i])) for i in ids])
    real = set(ctx.real)
    return HC.Bo(ids, Xk, np.zeros((len(ids), 0), np.float32), np.array([0 if i in real else 1 for i in ids]),
                 np.array([ctx.fold[i] for i in ids]), np.array([ctx.lang[i] for i in ids]), "tn")


def mat_na_hoc(ng: Ngoai, ban: str) -> np.ndarray:
    """Tep ngoai doi duoc vao hoc: v1 = chi bo cu · v2 = them nhom moi khong bi crc32 giu. Ham thuan."""
    if ban == "v1":
        return ~ng.moi
    if ban == "v2":
        return ~ng.giu_crc
    raise ValueError(ban)


def oof(tn: HC.Bo, ng: Ngoai, ban: str) -> tuple[np.ndarray, np.ndarray]:
    """Logit OOF (tu nhien, ngoai doi). Fold k: hoc tren fold != k cua tu nhien + phan ngoai doi duoc phep."""
    hoc = mat_na_hoc(ng, ban)
    s_tn, s_ng = np.zeros(len(tn.ids), np.float32), np.zeros(len(ng.teps), np.float32)
    n_kenh = tn.Xk.shape[1]
    for k in range(5):
        a, b = tn.fold != k, hoc & (ng.fold != k)
        Xtr, ytr = np.concatenate([tn.Xk[a], ng.X[b]]), np.concatenate([tn.y[a], ng.y[b]])
        nhom = np.concatenate([[f"tn|{l}" for l in tn.lang[a]], [f"ngoai|{l}" for l in ng.lang[b]]])
        Xte = np.concatenate([tn.Xk[~a], ng.X[ng.fold == k]])
        p = np.mean([HC.hoc_du_doan(Xtr, ytr, HC.trong_so(ytr, nhom), Xte, n_kenh, KIEU, s) for s in HC.SEEDS], 0)
        n = int((~a).sum())
        s_tn[~a], s_ng[ng.fold == k] = p[:n], p[n:]
    return s_tn, s_ng


# ------------------------------------------------------------------ bang
def phay(s: str) -> str:
    return s.replace(".", ",")


def ty(xs: list[bool], nhom: list[str] | None = None) -> str:
    if not xs:
        return "—"
    s = f"{100 * sum(xs) / len(xs):.1f} %"
    if nhom is not None:
        s += MP.ci_nhom([{"nhom": g, "x": x} for g, x in zip(nhom, xs)], lambda r: r["x"], SEED_CI)
    return phay(s)


def auc_o(y: np.ndarray, s: np.ndarray, m: np.ndarray) -> str:
    return phay(f"{HC.auc(y[m], s[m]):.3f}") if m.any() else "—"


def tap_moi(ng: Ngoai) -> dict[str, np.ndarray]:
    en = ng.moi & (ng.lang == "en")
    return {"mọi nhóm": en, "nhóm vào học ở v2 (OOF)": en & ~ng.giu_crc, "nhóm crc32 giữ (không vào học)": en & ng.giu_crc}


def lap_bao_cao(tn: HC.Bo, ng: Ngoai, S: dict, G: dict, NH: dict, TN: dict) -> list[str]:
    cu = {lg: ~ng.moi & (ng.lang == lg) for lg in ("vi", "en")}
    tm = tap_moi(ng)
    nhom = np.array([t.nhom for t in ng.teps])
    dem = {k: (int((m & (ng.y == 0)).sum()), int((m & (ng.y == 1)).sum()), len(set(nhom[m]))) for k, m in tm.items()}
    L = ["# Cổng 01 bản 2 — THĂM DÒ trên 47 nhóm kênh tiếng Anh mới (GPU fp32, OOF)", "",
         "Sinh bởi `lanes/P2/cong01/cong_v2.py`. Biến thể C của bản 1 (đặc trưng điểm kênh, mạng hai lớp, 3 hạt giống). "
         "**v1** = học tự nhiên + bộ cào cũ (như gói `cong01_v1`, học lại) · **v2** = thêm `p2x_caoen` + `p2x_caoensua`, "
         "trừ các nhóm luật crc32 của `giu_rieng.py` sẽ giữ riêng. **Số thăm dò** (tập kiểm thử của cả nhóm).", "",
         f"- Tự nhiên {len(tn.ids)} tệp · ngoài đời cũ {int((~ng.moi).sum())} tệp · mới: "
         + " · ".join(f"{k} {a} thật + {b} sửa / {g} nhóm" for k, (a, b, g) in dem.items()) + ".",
         f"- Bảng tập mới chỉ tính tệp mà bước nhận dạng ngôn ngữ ra «en» (như `tham_do/bat_sua_en.py`): bỏ {int((ng.moi & (ng.lang != 'en')).sum())} "
         "tệp mới bị nhận là «vi» (chúng vẫn vào học ở v2 nếu nhóm không bị giữ).",
         "- Ngưỡng cổng: phân vị 90 % điểm cổng tệp thật tự nhiên cùng ngôn ngữ, fold khác. Khoảng 95 %: bootstrap theo nhóm kênh.",
         "- Với v1 mọi nhóm mới là nguồn chưa thấy. Với v2 chỉ hàng «nhóm crc32 giữ» là nguồn chưa thấy; hàng «OOF» cùng nguồn ở fold khác.", "",
         "## 1. AUC (sửa so với thật)", "",
         "| Bản | Tự nhiên vi / en | Ngoài đời cũ vi / en | " + " | ".join(f"Mới en: {k}" for k in tm) + " |", "|---|---|---|" + "---|" * len(tm)]
    for ban, (s_tn, s_ng) in S.items():
        L.append(f"| {ban} | " + " / ".join(auc_o(tn.y, s_tn, tn.lang == lg) for lg in ("vi", "en")) + " | "
                 + " / ".join(auc_o(ng.y, s_ng, cu[lg]) for lg in ("vi", "en")) + " | " + " | ".join(auc_o(ng.y, s_ng, m) for m in tm.values()) + " |")
    L += ["", "## 2. Cổng báo «có dấu vết» (ngưỡng tự nhiên 90 %)", "",
          "| Bản | Tập mới en | Tệp thật bị báo (đích ≤ 10 %) | Bản sửa được báo |", "|---|---|---|---|"]
    ids = [t.id for t in ng.teps]
    for ban in S:
        g = np.array([G[ban][i] for i in ids])
        for k, m in tm.items():
            a, b = m & (ng.y == 0), m & (ng.y == 1)
            L.append(f"| {ban} | {k} | {ty(list(g[a]), list(nhom[a]))} | {ty(list(g[b]), list(nhom[b]))} |")
    L += ["", "## 3. Cắm cổng vào nhãn hệ thống (ngưỡng kênh tự nhiên)", "",
          "| Ngân sách | Cổng | Tập mới en | Vu oan tệp thật | Bắt bản sửa | Req 4 natvi | Req 2 natvi | Req 4 naten | Req 2 naten |", "|---|---|---|---|---|---|---|---|---|"]
    for ns, nh in NH.items():
        for ban in ("không cổng",) + tuple(S):
            nc = HC.ap_cong_nhan(nh, None if ban == "không cổng" else G[ban])
            ed = np.array([nc[i][0] in HC.ED for i in ids])
            v = TN[(ns, ban)]
            for n, (k, m) in enumerate(tm.items()):
                a, b = m & (ng.y == 0), m & (ng.y == 1)
                tnc = (" | ".join(phay(f"{100 * x:.1f} %") for x in (v["vi"][1], v["vi"][0], v["en"][1], v["en"][0])) if n == 0 else "↑ | ↑ | ↑ | ↑")
                L.append(f"| {ns} | {ban} | {k} | {ty(list(ed[a]), list(nhom[a]))} | {ty(list(ed[b]), list(nhom[b]))} | {tnc} |")
    L += ["", "Đọc bảng:",
          "- So với đường «max» (`lanes/P2/tham_do/KET_QUA_MAX_NOI.md`, cùng hai bộ, hàng «mọi nhóm»): ở ns3 tự nhiên 8,0 % vu oan / 57,1 % bắt, "
          "«max» cũ 4,6 % / 48,7 %; mỗi điểm vu oan giảm tốn khoảng 2,5 điểm bắt. Cổng tốt hơn khi tỉ giá của nó thấp hơn.",
          "- Hàng «nhóm crc32 giữ» của v2 là phép đo sạch duy nhất cho v2; hàng «mọi nhóm» của v2 lạc quan hơn.",
          "- Loại 02 của `p2x_caoensua` do công cụ P2 dựng lại; cổng v2 học chính các công cụ đó ở nhóm khác, nên mức bắt 02 của v2 có thể "
          "lạc quan so với công cụ ngoài đời thật.", ""]
    return L


# ------------------------------------------------------------------ chay
def chay() -> None:
    from giu_rieng import la_giu_rieng
    from v6.product import calib as CB
    sys.stdout.reconfigure(encoding="utf-8")
    MP.TAGS = {**MP.TAGS, TAG_EN: ("p2x_caoen",), TAG_SUA: ("p2x_caoensua",)}
    with open(os.path.join(MP.RES, "lencal_v9F.json"), encoding="utf-8") as fh:
        lencal = json.load(fh)
    calib = CB.load("h2")
    teps, _ = MP.nap_cao()
    L0, khop = MP.kiem_tai_tao(teps, lencal, calib)
    print(L0[0].strip(), flush=True)
    if khop < MP.KHOP_TOI_THIEU:
        raise SystemExit("giai ma lai lech san pham: dung")
    ctx = MP.tao_ctx()
    tn, ng = nap_tn(ctx), nap_ngoai(teps, la_giu_rieng)
    if not (ng.moi & ng.giu_crc).any() or not (ng.moi & ~ng.giu_crc).any():
        raise SystemExit("tap moi thieu nhom giu hoac nhom hoc")
    print(f"tu nhien {len(tn.ids)} · ngoai doi cu {int((~ng.moi).sum())} · moi {int(ng.moi.sum())} (crc giu {int(ng.giu_crc.sum())})", flush=True)
    S, G = {}, {}
    for ban in ("v1", "v2"):
        S[ban] = oof(tn, ng, ban)
        th = HC.nguong_cong(tn, S[ban][0])
        G[ban] = {**HC.bao(tn, S[ban][0], th), **{t.id: bool(x >= th[(t.lang, t.fold)]) for t, x in zip(ng.teps, S[ban][1])}}
        print(ban, "xong", flush=True)
    ctx.dat_ngoai(None, "tn")
    NH, TN = {}, {}
    for ns, q in MP.NGAN_SACH.items():
        T = MP.nguong_bang(ctx, q)
        NH[ns] = MP.cham_het(ng.teps, lambda t, n, T=T: T[(t.lang, t.fold)], False, lencal, calib)
        for ban in ("không cổng", "v1", "v2"):
            TN[(ns, ban)] = HC.he_thong_tn(ctx, None if ban == "không cổng" else G[ban], HC.NS[ns])
    L = lap_bao_cao(tn, ng, S, G, NH, TN)
    with open(OUT_MD, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L))
    print("->", OUT_MD)


def selftest() -> None:
    ng = Ngoai([], np.zeros((4, 1)), np.array([0, 1, 0, 1]), np.array([0, 1, 2, 3]), np.array(["en"] * 4),
               np.array([False, False, True, True]), np.array([False, False, False, True]))
    assert list(mat_na_hoc(ng, "v1")) == [True, True, False, False] and list(mat_na_hoc(ng, "v2")) == [True, True, True, False]
    tm = tap_moi(ng)
    assert list(tm["mọi nhóm"]) == [False, False, True, True] and list(tm["nhóm crc32 giữ (không vào học)"]) == [False, False, False, True]
    assert ty([True, False]) == "50,0 %" and ty([]) == "—"
    assert set(MP.NGAN_SACH) == set(HC.NS) and all(MP.NGAN_SACH[k][f] == HC.NS[k][f] for k in HC.NS for f in ("f03", "freg", "fh"))
    print("cong_v2 selftest dat")


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        selftest()
    else:
        chay()
