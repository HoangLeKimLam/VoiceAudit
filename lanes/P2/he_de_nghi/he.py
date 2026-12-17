# -*- coding: utf-8 -*-
"""P2 (17/12, THAM DO, GPU fp32) — HE DE NGHI: ghep ba cai thien roi do tren 47 nhom kenh en chua thay.
  (a) cong 01 chi loc kenh 03 (ghep / xoa) da noi rong; kenh 02 khong qua cong;
  (b) hai dau ca tep `cap_3t` (hoc cap doi chung, dau_moi.py) thay dau san pham;
  (c) cong hoc lai voi diem cua dau dang dung.

Luat chon DAT TRUOC, rieng tung ngon ngu va tung ho, CHI tren tap dev = OOF tu nhien + bo cao CU (khong giu rieng; moi thu cham ngoai fold):
  Req 4 tu nhien <= 3 % VA vu oan bo cao cu <= 8 % -> lay trung binh (Req 2 tu nhien, Req 2 bo cao cu) cao nhat; hoa -> Req 4 nho hon.
Bo cao cu duoc P0 cho gop vao quan the nguong (cau 2, 01/12); nhom giu rieng chinh thuc khong dung toi o day.
Do: 47 nhom en moi (khong vao mo hinh, nguong, hay luat chon). Tieng Viet khong co tap sach -> chon long theo fold (chon tren 4 fold, do fold con lai).
Quet bang co o muc tep (co dong 03 / co dong 02 doan / dau vuot nguong), roi GIAI MA DAY DU cac diem da chon de lay nhan that.
Khong mu: huong (a) rut ra tu chinh 47 nhom nay ngay 15/12. Dau cap_3t va cong hoc tren ban sua cung bo cong cu P2 da dung p2x_caoensua.

Chay: PYTHONPATH="$PWD/.cache/gpu_lib" bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/he_de_nghi/he.py
      .venv/Scripts/python.exe lanes/P2/he_de_nghi/he.py selftest"""
from __future__ import annotations

import itertools
import json
import os
import pickle
import sys
from collections import defaultdict
from dataclasses import replace

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(BASE, "lanes", "P2", "cong01"))
import numpy as np  # noqa: E402

import cong_quet_v2 as CQ  # noqa: E402
import noi_kenh as NK  # noqa: E402

CV, HC, MP, NG = CQ.CV, CQ.HC, CQ.MP, CQ.MP.NG
OUT_MD = os.path.join(HERE, "KET_QUA_HE.md")
OUT_PKL = os.path.join(HC.CACHE, "p2_he.pkl")
DAU_PKL = os.path.join(HC.CACHE, "p2_dau_cap3t.pkl")
TAG_LANH, BO_LANH = "_p2_lanh_gpu", ("p2xlanhvi", "p2xlanhen")
F03_TRAN = (0.00125, 0.0025, 0.0035, 0.005, 0.007, 0.01, 0.014, 0.02)
F03_CONG = (0.01, 0.02, 0.04, 0.08)
FREG = (0.00125, 0.0025, 0.005, 0.01, 0.02, 0.03)
FH = (0.00125, 0.0025, 0.005, 0.01, 0.02, 0.04)
Q_CONG = (0.90, 0.95, 0.97)
KIEU = ("tn", "max")
DAU = ("goc", "cap_3t")
HO = {"mốc: đầu cũ, không cổng": ("goc", "khong"), "đầu cũ, cổng mọi kênh": ("goc", "moi"), "đầu cũ, cổng riêng 03": ("goc", "03"),
      "đầu mới, không cổng": ("cap_3t", "khong"), "đầu mới, cổng mọi kênh": ("cap_3t", "moi"), "đầu mới, cổng riêng 03": ("cap_3t", "03"),
      "đầu cũ, cổng kênh đoạn": ("goc", "doan"), "đầu mới, cổng kênh đoạn": ("cap_3t", "doan")}
MOC = next(iter(HO))
DICH4, DICH_NGOAI = 0.03, 0.08
TRAN = (0.045, 0.065, 0.08, 0.10)


# ------------------------------------------------------------------ ham thuan
def co_tep(c03, c2, cdau, qua, pham_vi: str):
    """Co «bi gan 02 / 03» cua tung tep tu cac co thanh phan. qua = cong cho qua (bo qua khi pham_vi = khong)."""
    if pham_vi == "khong":
        return c03 | c2 | cdau
    if pham_vi == "03":
        return (c03 & qua) | c2 | cdau
    if pham_vi == "doan":
        return ((c03 | c2) & qua) | cdau
    if pham_vi == "moi":
        return (c03 | c2 | cdau) & qua
    raise ValueError(pham_vi)


def chi_so(co: np.ndarray, y: np.ndarray, m: np.ndarray) -> tuple[float, float]:
    """(ti le bao tren tep that, ti le bao tren tep sua) trong mat na m."""
    a, b = m & (y == 0), m & (y == 1)
    return float(co[a].mean()), float(co[b].mean())


def luat(d: tuple[float, float, float, float]) -> tuple | None:
    """Khoa xep hang cua mot diem dev (req4 tn, req2 tn, vu oan cu, bat cu); None = khong dat rang buoc."""
    r4, r2, v, b = d
    return ((r2 + b) / 2, -r4) if r4 <= DICH4 and v <= DICH_NGOAI else None


def tot_nhat(dev: dict) -> tuple | None:
    ok = {k: luat(d) for k, d in dev.items()}
    ok = {k: v for k, v in ok.items() if v is not None}
    return max(ok, key=lambda k: ok[k]) if ok else None


# ------------------------------------------------------------------ bien dau vao
def thay_dau(teps: list, diem: dict) -> list:
    """Ban sao cac tep voi diem hai dau ca tep thay bang diem moi (vector lay tu kenh am 0 -> moi kenh cung diem)."""
    return [replace(t, kenh=[{**c, "head": {**c["head"], **{d: diem[d][t.id] for d in ("nen", "giong")}}} for c in t.kenh]) for t in teps]


def chi_phan(t, phan: str):
    """Ban sao tep chi con mot nhom kenh: '03' (ghep, xoa) · '02' (den, voi) · 'bo03' (tat ghep / xoa, giu phan con lai) · 'dau' (chi hai dau ca tep)."""
    def mot(c):
        if phan == "03":
            return {**c, "pr": np.zeros_like(c["pr"]), "head": {k: -1.0 for k in c["head"]}}
        o = {**c, "pb": np.zeros_like(c["pb"])}
        if phan == "dau":
            return {**o, "pr": np.zeros_like(c["pr"])}
        return o if phan == "bo03" else {**o, "head": {k: -1.0 for k in c["head"]}}
    return replace(t, kenh=[mot(c) for c in t.kenh])


def co_cham(teps: list, T: dict, lencal: dict, calib: dict) -> np.ndarray:
    nh = MP.cham_het(teps, lambda t, _: T[(t.lang, t.fold)], False, lencal, calib)
    return np.array([nh[t.id][0] in HC.ED for t in teps])


def ngan(f03=0.01, freg=0.01, fh=0.01) -> dict:
    return {"f03": f03, "freg": freg, "fh": fh}


class Kho:
    """Moi co thanh phan cho mot loai dau: tu nhien (theo tn.ids) va ngoai doi (theo ng.teps)."""

    def __init__(self, ctx, tn, ng, lencal, calib, HP, y_nguong=None):
        """y_nguong: nhan dung dat nguong cong (mac dinh tn.y); gan 1 cho tep that khong muon tinh vao quan the nguong."""
        self.ctx, self.HP, self.tn, self.ng, self.lencal, self.calib = ctx, HP, tn, ng, lencal, calib
        ctx.HP = HP
        self.quan_the = MP.quan_the_cao([t for t in ng.teps if t.bo in MP.BO_THAT], lencal)
        s_tn, s_ng = CV.oof(tn, ng, "v1")
        self.s = (s_tn, s_ng)
        self.qua = {}
        for q in Q_CONG:
            th = CQ.nguong_cong_q(tn.y if y_nguong is None else y_nguong, tn.lang, tn.fold, s_tn, q)
            self.qua[q] = (CQ.cong_bao(th, tn.lang, tn.fold, s_tn), CQ.cong_bao(th, ng.lang, ng.fold, s_ng))
        self.co: dict = {}
        t3, t2 = [chi_phan(t, "03") for t in ng.teps], [chi_phan(t, "02") for t in ng.teps]
        for kieu in KIEU:
            ctx.dat_ngoai(self.quan_the if kieu == "max" else None, kieu)
            for f in sorted(set(F03_TRAN + F03_CONG)):
                r = ctx.rows03(f)
                self.co[("03", kieu, f)] = (np.array([bool(r[i]) for i in tn.ids]), co_cham(t3, MP.nguong_bang(ctx, ngan(f03=f)), lencal, calib))
                ctx._r3.clear()
            for f in FREG:
                r = ctx.rowsreg((f, 0.0, 0.0))
                self.co[("02", kieu, f)] = (np.array([bool(r[i]) for i in tn.ids]), co_cham(t2, MP.nguong_bang(ctx, ngan(freg=f)), lencal, calib))
                ctx._rr.clear()
            for f in FH:
                T = MP.nguong_bang(ctx, ngan(fh=f))
                self.co[("dau", kieu, f)] = (
                    np.array([any(HP[i][h] >= T[(ctx.lang[i], ctx.fold[i])][d] for h, d in enumerate(("nen", "giong"))) for i in tn.ids]),
                    np.array([any(c["head"][d] >= T[(t.lang, t.fold)][d] for c in t.kenh for d in ("nen", "giong")) for t in ng.teps]))
            print("  ", kieu, "xong", flush=True)

    def co_diem(self, c: tuple) -> tuple[np.ndarray, np.ndarray]:
        pv, kieu, f03, q, freg, fh = c
        a, b, d = self.co[("03", kieu, f03)], self.co[("02", kieu, freg)], self.co[("dau", kieu, fh)]
        qua = self.qua[q] if q else (None, None)
        return tuple(co_tep(a[n], b[n], d[n], qua[n], pv) for n in (0, 1))

    def nguong(self, c: tuple) -> dict:
        self.ctx.HP = self.HP
        self.ctx.dat_ngoai(self.quan_the if c[1] == "max" else None, c[1])
        return MP.nguong_bang(self.ctx, ngan(c[2], c[4], c[5]))

    def nhan_ngoai(self, c: tuple) -> dict:
        """Giai ma day du bo ngoai doi cho mot diem: {id: (nhan, dong)}."""
        T = self.nguong(c)
        qua = self.qua[c[3]][1] if c[3] else np.ones(len(self.ng.teps), bool)
        con = {"03": "bo03", "doan": "dau"}.get(c[0])                              # phan con lai cua tep bi cong chan
        ts = [chi_phan(t, con) if con and not q else t for t, q in zip(self.ng.teps, qua)]
        nh = MP.cham_het(ts, lambda t, _: T[(t.lang, t.fold)], False, self.lencal, self.calib)
        return HC.ap_cong_nhan(nh, {t.id: bool(q) for t, q in zip(self.ng.teps, qua)} if c[0] == "moi" else None)

    def chi_so_tn(self, c: tuple) -> dict[str, dict]:
        """Chi so req_check day du tren OOF tu nhien cho mot diem."""
        self.nguong(c)
        ctx, qua = self.ctx, dict(zip(self.tn.ids, self.qua[c[3]][0])) if c[3] else {}
        PB, PR = ctx.PB, ctx.PR
        che = lambda P: {i: (p if qua.get(i, True) else np.zeros_like(p)) for i, p in P.items()}     # noqa: E731
        if c[0] in ("03", "doan"):
            ctx.PB = che(PB)                                                        # PR la tham chieu rieng: kenh 02 khong doi
        if c[0] == "doan":
            ctx.PR = che(PR)
        try:
            recs = ctx.records(c[2], c[4], c[5], 0.0)
        finally:
            ctx.PB, ctx.PR = PB, PR
            ctx._r3.clear()
            ctx._rr.clear()
        return NK.tu_nhien(ctx, recs, {i: bool(q) for i, q in qua.items()} if c[0] == "moi" else None)


def luoi(pv: str) -> list[tuple]:
    g3 = [(f, None) for f in F03_TRAN] if pv == "khong" else list(itertools.product(F03_CONG, Q_CONG))
    return [(pv, k, f, q, r, h) for k in KIEU for (f, q) in g3 for r in FREG for h in FH]


# ------------------------------------------------------------------ bao cao
pc, ty = NK.pc, NK.ty


def ten_c(c: tuple) -> str:
    g = {"khong": "", "03": " + cổng 03 ", "doan": " + cổng kênh đoạn ", "moi": " + cổng "}[c[0]] + (CQ.ten_q(c[3]) if c[3] else "")
    return CV.phay(f"f03 {100 * c[2]:g} % · freg {100 * c[4]:g} % · fh {100 * c[5]:g} % · ngưỡng {'tự nhiên' if c[1] == 'tn' else '«max»'}{g}")


def bang_hang(ten: str, m: dict) -> str:
    return f"| {ten} | {ty(m['4'])} | {ty(m['2'])} | {ty(m['dung_nhan'])} | {CV.phay(format(m['1'], '.3f'))} | {ty(m['3'])} |"


def bao_cao(kq: dict, tap: dict, lanh: list) -> list[str]:
    L = ["# Hệ đề nghị của P2: cổng riêng kênh 03 + đầu cả tệp học cặp — THĂM DÒ (GPU fp32)", "",
         "Sinh bởi `lanes/P2/he_de_nghi/he.py`. Mọi điểm chọn theo luật đặt trước, chỉ trên tập dev (OOF tự nhiên + bộ cào cũ không giữ riêng): "
         "Req 4 tự nhiên ≤ 3 % và vu oan bộ cào cũ ≤ 8 %, lấy trung bình Req 2 của hai tập cao nhất.",
         "**Không mù:** ý «cổng chỉ lọc kênh 03» rút ra từ chính 47 nhóm này hôm 15/12; ý «cổng kênh đoạn» thêm ngày 18/12, sau khi xem kết quả lượt 17/12 và `KET_QUA_CONG_CU_LA.md`. Các mô hình và ngưỡng chưa từng thấy 47 **nhóm kênh** này.",
         "",
         "**Đọc số cho đúng:**",
         "- Cổng và đầu mới học trên bản sửa làm bằng **cùng bộ công cụ** P2 đã dùng để làm bản sửa của 47 nhóm; đầu cũ thì không. Phần tăng «bắt bản sửa» vì vậy có thể lạc quan với công cụ lạ.",
         "- Bộ cào cũ có mặt trong dữ liệu học của cổng và đầu mới (luôn ngoài fold) và trong quần thể ngưỡng «max», nên cột «cào cũ» ở bảng 1 và 3 không công bằng tuyệt đối giữa các họ. Mốc so chính là 47 nhóm ở bảng 2.",
         "- Lưới «không cổng» có 576 điểm, lưới «có cổng» 864 điểm.",
         "- Tự nhiên giải mã bằng `fuse9` (không lencal, không luật hồ sơ); ghi âm ngoài đời giải mã như sản phẩm (có cả hai). Hai loại số không so trực tiếp với nhau.", "",
         "## 1. Điểm chọn và số trên tập dev", "",
         "| Ngôn ngữ | Họ | Số điểm đạt ràng buộc | Điểm chọn | Req 4 tự nhiên | Req 2 tự nhiên | Vu oan cào cũ | Bắt cào cũ |", "|---|---|---|---|---|---|---|---|"]
    for (lg, ho), r in kq["chon"].items():
        L.append(f"| {lg} | {ho} | {r['n_dat']} | " + (f"{ten_c(r['c'])} | " + " | ".join(pc(x) for x in r["dev"]) if r["c"] else "không có | — | — | — | —") + " |")
    moi = tap["en mới"]
    L += ["", f"## 2. Tiếng Anh: nhóm kênh chưa thấy ({len({t.nhom for t in moi})} nhóm, {sum(t.exp == '01' for t in moi)} tệp thật, {sum(t.exp != '01' for t in moi)} bản sửa; "
          f"bỏ {kq['n_khac_lid']} tệp hệ thống nhận là tiếng Việt)", "", "| Họ | Vu oan | Bắt bản sửa | Đúng cả nhãn | Req 1 | Req 3 |", "|---|---|---|---|---|---|"]
    en = {ho: kq["nhan"][("en", ho)] for ho in HO if ("en", ho) in kq["nhan"]}
    L += [bang_hang(ho, NK.ngoai_doi(tap["en mới"], nh)) for ho, nh in en.items()]
    if MOC in en:
        L += ["", "Hiệu ghép cặp so với mốc (khoảng 95 % theo nhóm kênh):", "", "| Họ | Bắt bản sửa | Vu oan |", "|---|---|---|"]
        L += [f"| {ho} | " + " | ".join(NK.o_hieu(NK.hieu_ghep_cap(tap["en mới"], nh, en[MOC], e)) for e in (True, False)) + " |" for ho, nh in en.items() if ho != MOC]
    L += ["", "Bắt bản sửa cao nhất ở **cùng trần vu oan** trên 47 nhóm (chọn thẳng trên tập đo nên lạc quan như nhau cho mọi họ; chỉ dùng để so các họ):", "",
          "| Trần vu oan | " + " | ".join(HO) + " |", "|---|" + "---|" * len(HO)]
    L += [f"| ≤ {pc(t)} | " + " | ".join(pc(max((b for v, b in kq["cung"][ho] if v <= t), default=float("nan"))) for ho in HO) + " |" for t in TRAN]
    from bat_sua_en import LOAI
    L += ["", "| Loại sửa | " + " | ".join(en) + " |", "|---|" + "---|" * len(en)]
    for k in LOAI:
        xs = [t for t in tap["en mới"] if t.kind == k]
        L.append(f"| {k} ({len(xs)}) | " + " | ".join(ty((sum(nh[t.id][0] in HC.ED for t in xs), len(xs))) for nh in en.values()) + " |")
    L += ["", "## 3. Chọn lồng theo fold (chọn trên các fold khác, đo trên fold còn lại)", "",
          "Bớt lạc quan do chọn điểm (ngưỡng của mỗi fold vẫn tính trên các fold khác, gồm cả fold đo; fold không có điểm đạt tính là không báo tệp nào); riêng tiếng Việt đây là số đáng tin nhất vì không có tập sạch.", "",
          "| Ngôn ngữ | Họ | Req 4 tự nhiên | Req 2 tự nhiên | Vu oan cào cũ | Bắt cào cũ | Fold không có điểm đạt |", "|---|---|---|---|---|---|---|"]
    for (lg, ho), (d, thieu) in kq["long"].items():
        L.append(f"| {lg} | {ho} | " + " | ".join(pc(x) for x in d) + f" | {thieu or '—'} |")
    L += ["", "## 4. Tập tự nhiên, giải mã `fuse9` ở điểm chọn", "", "| Ngôn ngữ | Họ | Req 1 | Req 2 | Req 3 | Req 4 | Req 11 IoU |", "|---|---|---|---|---|---|---|"]
    for (lg, ho), m in kq["tn"].items():
        L.append(f"| {lg} | {ho} | {CV.phay(format(m['1'], '.3f'))} | {pc(m['2'])} | {pc(m['3'])} | {pc(m['4'])} | {CV.phay(format(m['11'], '.3f'))} |")
    L += bang_lanh(kq, lanh)
    L += ["", "Kiểm: cờ mức tệp dùng để quét khớp giải mã đầy đủ (tệp × điểm chọn): " + "; ".join(f"{k} {CV.phay(format(100 * a / max(b, 1), '.2f'))} %" for k, (a, b) in kq["khop"].items())
          + f". Tự nhiên: Req 4 / Req 2 lệch tối đa {CV.phay(format(100 * kq['lech_tn'], '.2f'))} điểm.", ""]
    return L


def bang_lanh(kq: dict, lanh: list) -> list[str]:
    """Vu oan theo co che lanh tinh (bo ghep cap; nhom khong giu rieng)."""
    ho = [h for h in HO if all((lg, h) in kq["nhan"] for lg in ("vi", "en"))]
    L = ["", "## 5. Vu oan theo cơ chế lành tính (đích ≤ 8 % mỗi cơ chế)", "",
         "Bộ lành tính ghép cặp (26/11), bỏ nhóm giữ riêng. Các bản gốc được lấy từ bộ cào cũ và **ít nhóm**, nên mỗi ô dao động lớn. Gộp vi + en, mỗi tệp chấm theo điểm chọn của ngôn ngữ nó.", ""]
    if not ho:
        return L + ["Không họ nào có điểm chọn ở cả hai ngôn ngữ."]
    nhan = {h: {t.id: kq["nhan"][(t.bo[-2:], h)][t.id] for t in lanh} for h in ho}
    g = defaultdict(list)
    for t in lanh:
        g[kq["dk"][t.id]].append(t)
    o = lambda h, xs: ty((sum(nhan[h][t.id][0] in HC.ED for t in xs), len(xs)))                                  # noqa: E731
    L += ["| Điều kiện (số tệp) | " + " | ".join(ho) + " |", "|---|" + "---|" * len(ho)]
    L += [f"| {dk} ({len(xs)}) | " + " | ".join(o(h, xs) for h in ho) + " |" for dk, xs in sorted(g.items(), key=lambda x: (x[0] != "goc", x[0]))]
    dat = {h: sum(sum(nhan[h][t.id][0] in HC.ED for t in xs) <= DICH_NGOAI * len(xs) for k, xs in g.items()) for h in ho}
    L.append("| **Số điều kiện đạt ≤ 8 %** | " + " | ".join(f"{dat[h]}/{len(g)}" for h in ho) + " |")
    return L


# ------------------------------------------------------------------ chay
def nap(teps: list) -> tuple:
    """(Ngoai gom bo cu + moi + lanh tinh; lanh tinh danh dau moi=True nen khong bao gio vao hoc cong)."""
    import giu_rieng as GR
    chon = [t for t in teps if not t.k1_04 and not t.giu and t.exp in ("01",) + HC.ED
            and not (t.bo in BO_LANH and any(GR.giu_rieng_cua(b, t.nhom) for b in GR.BO_GIU)) and not (t.bo in BO_LANH and t.lang != t.bo[-2:])]
    moi = np.array([t.bo not in CV.BO_CU for t in chon])
    return chon, moi


def xay_ng(ts: list, moi: np.ndarray) -> CV.Ngoai:
    return CV.Ngoai(ts, np.stack([CV.dac_trung_tep(t) for t in ts]), np.array([int(t.exp != "01") for t in ts]), np.array([t.fold for t in ts]),
                    np.array([t.lang for t in ts]), moi, np.zeros(len(ts), bool))


def chay() -> None:
    from v6.boundary import fusion as F
    from v6.product import calib as CB
    sys.stdout.reconfigure(encoding="utf-8")
    MP.TAGS = {**MP.TAGS, CV.TAG_EN: ("p2x_caoen",), CV.TAG_SUA: ("p2x_caoensua",), TAG_LANH: BO_LANH}
    with open(os.path.join(MP.RES, "lencal_v9F.json"), encoding="utf-8") as fh:
        lencal = json.load(fh)
    with open(DAU_PKL, "rb") as fh:
        D3 = pickle.load(fh)
    calib = CB.load("h2")
    teps, _ = MP.nap_cao()
    L0, khop = MP.kiem_tai_tao(teps, lencal, calib)
    print(L0[0].strip(), flush=True)
    if khop < MP.KHOP_TOI_THIEU:
        raise SystemExit("giai ma lai lech san pham: dung")
    ts, moi = nap(teps)
    thieu = [t.id for t in ts if any(t.id not in D3["diem"][d] for d in ("nen", "giong"))]
    if thieu:
        raise SystemExit(f"{len(thieu)} tep khong co diem dau moi, vd {thieu[:3]}")
    ctx = MP.tao_ctx()
    HP0 = ctx.HP
    HP3 = {i: np.array([D3["tu_nhien"]["nen"][i], D3["tu_nhien"]["giong"][i], HP0[i][2]], np.float32) for i in ctx.ids}
    K: dict[str, Kho] = {}
    for d in DAU:
        print("dau", d, flush=True)
        ctx.HP = HP0 if d == "goc" else HP3
        K[d] = Kho(ctx, CV.nap_tn(ctx), xay_ng(ts if d == "goc" else thay_dau(ts, D3["diem"]), moi), lencal, calib, ctx.HP)
    tn, ng = K["goc"].tn, K["goc"].ng
    exp = np.array([F.expected_of(ctx.items[i]["meta"]) for i in tn.ids])
    y_tn, dung = (exp != "01").astype(int), np.isin(exp, ("01",) + HC.ED)
    cu = ~ng.moi
    la_moi = np.array([t.bo in CV.BO_MOI and t.lang == "en" for t in ng.teps])
    bo = np.array([t.bo for t in ng.teps])
    nhom_k = {"47 nhóm en": la_moi, "cào cũ": cu, "lành tính": np.isin(bo, BO_LANH)}
    kq: dict = {"chon": {}, "nhan": {}, "tn": {}, "long": {}, "cung": {}, "khop": {k: (0, 0) for k in nhom_k}, "lech_tn": 0.0,
                "n_khac_lid": int((np.isin(bo, CV.BO_MOI) & ~la_moi).sum())}
    for lg in ("vi", "en"):
        a, b = (tn.lang == lg) & dung, cu & (np.array([t.bo[-2:] if t.bo.startswith("scrape") else "vi" for t in ng.teps]) == lg)
        for ho, (d, pv) in HO.items():
            co = {c: K[d].co_diem(c) for c in luoi(pv)}
            do = lambda c, ma, mb: (*chi_so(co[c][0], y_tn, ma), *chi_so(co[c][1], ng.y, mb))                   # noqa: E731
            dev = {c: do(c, a, b) for c in co}
            if lg == "en":
                kq["cung"][ho] = [chi_so(v[1], ng.y, la_moi) for v in co.values()]
            c = tot_nhat(dev)
            kq["chon"][(lg, ho)] = {"c": c, "dev": dev.get(c), "n_dat": sum(luat(v) is not None for v in dev.values())}
            kq["long"][(lg, ho)] = chon_long(co, do, a, b, tn.fold, ng.fold, y_tn, ng.y)
            if c is None:
                continue
            nh = K[d].nhan_ngoai(c)
            kq["nhan"][(lg, ho)] = nh
            kq["tn"][(lg, ho)] = K[d].chi_so_tn(c)[lg]
            x = np.array([nh[t.id][0] in HC.ED for t in ng.teps])
            kq["khop"] = {k: (a + int((x == co[c][1])[nhom_k[k]].sum()), b + int(nhom_k[k].sum())) for k, (a, b) in kq["khop"].items()}
            kq["lech_tn"] = max(kq["lech_tn"], abs(kq["tn"][(lg, ho)]["4"] - dev[c][0]), abs(kq["tn"][(lg, ho)]["2"] - dev[c][1]))
            print(lg, ho, ten_c(c), [round(v, 3) for v in dev[c]], {k: round(v, 3) for k, v in kq["tn"][(lg, ho)].items()}, flush=True)
    tap = {"en mới": [t for t in ng.teps if t.bo in CV.BO_MOI and t.lang == "en"]}
    lanh = [t for t in ng.teps if t.bo in BO_LANH]
    kq["dk"] = {}
    for bo in BO_LANH:
        with open(os.path.join(BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8") as fh:
            ids = {e["id"] for e in json.load(fh)}
        kq["dk"].update({i: dieu_kien(i) for i in ids})
    from sklearn.metrics import roc_auc_score
    m = la_moi
    auc = {d: (float(roc_auc_score(ng.y[m], K[d].s[1][m])), *(float(roc_auc_score(tn.y[tn.lang == g], K[d].s[0][tn.lang == g])) for g in ("vi", "en"))) for d in DAU}
    with open(OUT_PKL, "wb") as fh:
        pickle.dump({"kq": kq, "s": {d: K[d].s for d in DAU}, "ids_tn": tn.ids, "ids_ng": [t.id for t in ng.teps], "auc": auc}, fh)
    L = bao_cao(kq, tap, lanh)
    L.insert(5, "AUC của cổng (47 nhóm en mới · natvi · naten): " + "; ".join(f"đầu {'cũ' if d == 'goc' else 'mới'} " + " · ".join(CV.phay(f"{x:.3f}") for x in auc[d]) for d in DAU) + ".")
    with open(OUT_MD, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L))
    print("->", OUT_MD)


def dieu_kien(i: str) -> str:
    """p2x_lanhen_aac_32_000 -> aac_32."""
    return i.split("_", 2)[2].rsplit("_", 1)[0]


def chon_long(co: dict, do, a, b, f_tn, f_ng, y_tn, y_ng) -> tuple[tuple, str]:
    """Chon diem tren cac fold khac k, gom co cua fold k; tra chi so gop va cac fold khong co diem dat (fold do tinh 0 bao = khong bao gi)."""
    g_tn, g_ng, thieu = np.zeros(len(f_tn), bool), np.zeros(len(f_ng), bool), []
    for k in range(5):
        c = tot_nhat({c: do(c, a & (f_tn != k), b & (f_ng != k)) for c in co})
        if c is None:
            thieu.append(str(k))
            continue
        g_tn[f_tn == k], g_ng[f_ng == k] = co[c][0][f_tn == k], co[c][1][f_ng == k]
    return (*chi_so(g_tn, y_tn, a), *chi_so(g_ng, y_ng, b)), ", ".join(thieu)


def selftest() -> None:
    T, F_ = np.array([True]), np.array([False])
    assert co_tep(T, F_, F_, F_, "03")[0] == False and co_tep(T, T, F_, F_, "03")[0] == True and co_tep(T, T, T, F_, "moi")[0] == False   # noqa: E712
    assert co_tep(T, T, F_, F_, "doan")[0] == False and co_tep(F_, F_, T, F_, "doan")[0] == True                                            # noqa: E712
    assert co_tep(T, F_, F_, None, "khong")[0] == True                                                                                    # noqa: E712
    assert luat((0.031, 1, 0, 1)) is None and luat((0.03, 1, 0.09, 1)) is None and luat((0.03, 0.5, 0.08, 0.7)) == (0.6, -0.03)
    assert tot_nhat({"a": (0.01, 0.5, 0, 0.5), "b": (0.02, 0.6, 0, 0.6), "c": (0.2, 1, 0, 1)}) == "b" and tot_nhat({"c": (0.2, 1, 0, 1)}) is None
    assert dieu_kien("p2x_lanhen_aac_32_000") == "aac_32" and dieu_kien("p2x_lanhvi_goc_011") == "goc"
    t = MP.Tep("i", "p2x_caoen", "01", "x", "g", 1, "en", "01", False, False, [{"pb": np.ones((3, 2)), "pr": np.ones((3, 4)), "head": {"nen": 0.5, "giong": 0.5}}])
    assert chi_phan(t, "03").kenh[0]["pr"].sum() == 0 and chi_phan(t, "bo03").kenh[0]["head"]["nen"] == 0.5 and chi_phan(t, "02").kenh[0]["head"]["nen"] < 0
    assert chi_phan(t, "dau").kenh[0]["pr"].sum() == 0 and chi_phan(t, "dau").kenh[0]["head"]["nen"] == 0.5
    assert t.kenh[0]["pr"].sum() == 12 and thay_dau([t], {"nen": {"i": 0.9}, "giong": {"i": 0.1}})[0].kenh[0]["head"]["nen"] == 0.9 and t.kenh[0]["head"]["nen"] == 0.5
    assert len(luoi("khong")) == 2 * 8 * 36 and len(luoi("03")) == 2 * 12 * 36
    print("he selftest dat")


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        selftest()
    else:
        chay()
