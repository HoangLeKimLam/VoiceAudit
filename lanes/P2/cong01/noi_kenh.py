# -*- coding: utf-8 -*-
"""P2 — NOI KENH + CONG CHAT (15/12, THAM DO, GPU fp32): tang Req 2 ma khong tang vu oan?

Cac phep truoc chi GO nhan (nang nguong kenh, «max», cong) nen Req 2 chi giam. O day noi ngan sach 6 kenh (nhieu ung vien hon) roi de cong 01
loc: quet hai chieu (ngan sach kenh x phan vi cong Q). Cong = ban v1 cua cong_v2.py (khong hoc p2x_caoen / p2x_caoensua), nguong tu nhien.

Luat chon, DAT TRUOC khi chay, rieng tung ngon ngu, CHI tren OOF tu nhien (natvi / naten):
  trong cac diem co Req 4 <= 3 %, lay diem co Req 2 cao nhat; hoa thi lay Req 4 thap hon. Ap luat nay rieng cho nhom «co cong» va «khong cong».
Sau do cham diem da chon tren p2x_caoen + p2x_caoensua (47 nhom en; khong vao mo hinh, nguong hay luat chon), kem hieu ghep cap theo nhom kenh.
Luu y trung thuc: cong v1 va mot phan luoi (ns3 / F, Q <= 95 %) da duoc xem tren chinh 47 nhom do hom 14/12 va goi y huong nay
-> phep thu khong mu. Sau luot chay dau va review: ben «khong cong» duoc them 24 ngan sach min (co loi cho moc cu, so ung vien ngang nhau).
Voi Q >= 97 % rang buoc Req 4 <= 3 % gan nhu tu thoa (cong chi cho ~3 % tep that tu nhien qua) -> luat chon thuc chat lay ngan sach noi nhat. Bo cao cu nam trong du lieu hoc cua cong (OOF theo nhom): chi de tham khao.

Chay: PYTHONPATH="$PWD/.cache/gpu_lib" bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/cong01/noi_kenh.py
      .venv/Scripts/python.exe lanes/P2/cong01/noi_kenh.py selftest"""
from __future__ import annotations

import json
import os
import pickle
import random
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cong_quet_v2 as CQ  # noqa: E402

CV, HC, MP = CQ.CV, CQ.HC, CQ.MP
OUT_MD = os.path.join(HERE, "KET_QUA_NOI_KENH.md")
OUT_PKL = os.path.join(HC.CACHE, "p2_noi_kenh.pkl")
F_ = MP.NGAN_SACH["F"]
NS3 = MP.NGAN_SACH["ns3"]
NGAN = {"ns3 / 2": {k: v / 2 for k, v in NS3.items()}, "ns3": NS3, "F": F_, **{f"{m} × F": {k: v * m for k, v in F_.items()} for m in (2, 4, 8)}}
N_MIN = 24                                                              # so ngan sach min cho ben khong cong (bang so ung vien ben co cong)
TU, DEN = {k: v / 4 for k, v in NS3.items()}, F_
NGAN_MIN = {f"mịn {i + 1}": {k: TU[k] * (DEN[k] / TU[k]) ** (i / (N_MIN - 1)) for k in F_} for i in range(N_MIN)}   # hinh hoc ns3 / 4 -> F
Q_CONG = (None, 0.90, 0.95, 0.97, 0.99)
DICH_REQ4 = 0.03
CHI_SO = ("1", "2", "3", "4", "10", "11")
N_BOOT = 2000


def chon(diem: dict[tuple, dict], co_cong: bool) -> tuple | None:
    """Luat dat truoc: Req 4 <= dich, Req 2 lon nhat, hoa -> Req 4 nho hon. diem {(ngan sach, Q): chi so OOF tu nhien}. Ham thuan."""
    ok = [k for k, v in diem.items() if (k[1] is not None) == co_cong and v["4"] <= DICH_REQ4]
    return max(ok, key=lambda k: (diem[k]["2"], -diem[k]["4"])) if ok else None


def tu_nhien(ctx, recs: list, gate: dict | None) -> dict[str, dict]:
    """Chi so req_check tren OOF natvi / naten sau khi cam cong (giong hoc_cong.he_thong_tn, them Req 1 / 3 / 10 / 11)."""
    from v6.boundary import fusion as F
    from v6.natural import req_check as RC
    by = defaultdict(list)
    for r in recs:
        if gate is not None and not gate.get(r["id"], True) and r["final"] in HC.ED:
            r = F.make_record(r["id"], ctx.items[r["id"]], [], "01", [])
        by[r["set"][-2:]].append(r)
    out = {}
    for lg in ("vi", "en"):
        m = RC.metrics(by[lg])
        out[lg] = {k: float(m[k]) for k in CHI_SO}
    return out


def khoang_tn(ctx, ns: dict, gate: dict | None, lg: str) -> dict[str, tuple[float, float]]:
    """Khoang 95 % Req 2 / Req 4 OOF tu nhien (bootstrap theo nguoi noi, req_check.evaluate)."""
    from v6.boundary import fusion as F
    from v6.natural import req_check as RC
    rs = [F.make_record(x["id"], ctx.items[x["id"]], [], "01", []) if gate is not None and not gate.get(x["id"], True) and x["final"] in HC.ED else x
          for x in ctx.records(**ns, ftts=0.0) if x["set"][-2:] == lg]
    e = RC.evaluate(rs, clusters=[RC.person_of(x) for x in rs], n_boot=MP.N_BOOT, seed=0)
    return {k: tuple(map(float, e["ci"][k])) for k in ("2", "4")}


def tot_nhat(diem: dict[tuple, tuple[float, float]], tran: float) -> tuple | None:
    """Diem (vu oan, bat) co muc bat cao nhat voi vu oan <= tran. Ham thuan."""
    ok = [k for k, v in diem.items() if v[0] <= tran + 1e-12]
    return max(ok, key=lambda k: (diem[k][1], -diem[k][0])) if ok else None


def ngoai_doi(teps: list, nhan: dict) -> dict:
    m = MP.chi_tieu(teps, nhan)["m"]
    sua = [t for t in teps if t.exp in HC.ED]
    return {"1": m["req1"], "2": m["req2"], "3": m["req3"], "4": m["req4"], "9": m["req9"],
            "dung_nhan": (sum(nhan[t.id][0] == t.exp for t in sua), len(sua))}


def hieu_ghep_cap(teps: list, A: dict, B: dict, exp_ed: bool) -> tuple[float, float, float]:
    """Ti le gan 02 / 03 cua A tru cua B tren cung tep, khoang 95 % lay mau lai theo nhom kenh. Ham thuan."""
    g = defaultdict(list)
    for t in teps:
        if (t.exp in HC.ED) == exp_ed:
            g[t.nhom].append((A[t.id][0] in HC.ED) - (B[t.id][0] in HC.ED))
    if not g:
        raise ValueError("khong co tep nao thuoc lop can so")
    keys, rng, bs = sorted(g), random.Random(0), []
    for _ in range(N_BOOT):
        v = [x for _ in keys for x in g[keys[rng.randrange(len(keys))]]]
        bs.append(sum(v) / len(v))
    bs.sort()
    tat = [x for v in g.values() for x in v]
    return sum(tat) / len(tat), bs[int(0.025 * N_BOOT)], bs[int(0.975 * N_BOOT) - 1]


# ------------------------------------------------------------------ bao cao
def pc(x: float) -> str:
    return CV.phay(f"{100 * x:.1f} %")


def ty(kn: tuple[int, int]) -> str:
    return pc(kn[0] / kn[1]) if kn[1] else "—"


def ten(k: tuple | None) -> str:
    return "không có điểm đạt" if k is None else f"{k[0]}, {'không cổng' if k[1] is None else 'cổng ' + CQ.ten_q(k[1])}"


def o_hieu(h: tuple[float, float, float]) -> str:
    return CV.phay(f"{100 * h[0]:+.1f} điểm ({100 * h[1]:+.1f} đến {100 * h[2]:+.1f})")


def chon_het(KQ: dict) -> tuple[dict, dict]:
    TN = {lg: {k: v["tn"][lg] for k, v in KQ.items()} for lg in ("vi", "en")}
    return TN, {lg: {c: chon(TN[lg], c) for c in (False, True)} for lg in ("vi", "en")}


def bang_cung_vu_oan(KQ: dict) -> list[str]:
    """Muc bat cao nhat o cung tran vu oan tren 47 nhom moi, tach loi cua cong va loi cua viec noi kenh."""
    d = {k: tuple(a / b for a, b in (v["ng"]["en mới"]["4"], v["ng"]["en mới"]["2"])) for k, v in KQ.items()}
    nhom = {"không cổng (24 + 6 ngân sách)": lambda k: k[1] is None, "kênh chặt (≤ ns3) + cổng": lambda k: k[1] is not None and k[0] in ("ns3 / 2", "ns3"),
            "kênh F + cổng": lambda k: k[1] is not None and k[0] == "F", "kênh nới (≥ 2 × F) + cổng": lambda k: k[1] is not None and "×" in k[0]}
    L = ["| Trần vu oan ngoài đời | " + " | ".join(nhom) + " |", "|---|" + "---|" * len(nhom)]
    for tran in (0.045, 0.065, 0.08, 0.10):
        o = []
        for f in nhom.values():
            k = tot_nhat({x: y for x, y in d.items() if f(x)}, tran)
            o.append("—" if k is None else f"{pc(d[k][1])} (vu oan {pc(d[k][0])}; {ten(k)})")
        L.append(f"| ≤ {pc(tran)} | " + " | ".join(o) + " |")
    return L


def lap_bao_cao(KQ: dict, tap: dict[str, list], KH: dict) -> list[str]:
    TN, C = chon_het(KQ)
    moi = tap["en mới"]
    L = ["# Nới kênh + cổng chặt — có tăng Req 2 mà không tăng vu oan? (THĂM DÒ, GPU fp32)", "",
         "Sinh bởi `lanes/P2/cong01/noi_kenh.py`. Nới ngân sách sáu kênh rồi lọc bằng cổng 01 (bản v1 của `cong_v2.py`, không học 47 nhóm mới; "
         "ngưỡng cổng = phân vị Q điểm tệp thật tự nhiên cùng ngôn ngữ, fold khác).", "",
         "**Luật chọn đặt trước**, chỉ trên OOF tự nhiên, riêng từng ngôn ngữ: Req 4 ≤ 3 %, lấy Req 2 cao nhất. Áp riêng cho «không cổng» và «có cổng».",
         "Bên «không cổng» có thêm 24 ngân sách mịn (hình học từ ns3 / 4 tới F), thêm sau lượt chạy đầu để số ứng viên hai bên ngang nhau; việc này có lợi cho mốc cũ.", "",
         "- **Không phải phép thử mù:** cổng v1 và một phần lưới (ns3 / F, Q ≤ 95 %) đã được chấm trên chính 47 nhóm này hôm 14/12 và gợi ra hướng này.",
         "- Với Q ≥ 97 %, cổng chỉ cho khoảng 1 − Q tệp thật tự nhiên đi qua, nên Req 4 ≤ 3 % gần như tự thoả: luật chọn thực chất lấy ngân sách nới nhất. "
         "Số tự nhiên của điểm chọn là cực đại trên lưới nên lạc quan.",
         "- Tự nhiên giải mã bằng `fuse9` (không lencal, không luật hồ sơ); 47 nhóm giải mã như sản phẩm (có cả hai). Hai cột không so trực tiếp với nhau.",
         "- «8 × F» là tên ngân sách, không phải 8 lần vu oan: bộ giải mã bỏ vùng dài quá 8 s và giới hạn số dòng mỗi khúc.", "",
         "## 1. Điểm được chọn (OOF tự nhiên)", "",
         "| Ngôn ngữ | Nhóm | Điểm chọn | Req 4 | Req 2 | Req 1 | Req 3 | Req 10 mốc | Req 11 IoU | Khoảng 95 % Req 4 | Khoảng 95 % Req 2 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for lg in ("vi", "en"):
        for c in (False, True):
            k = C[lg][c]
            o = " | ".join(pc(TN[lg][k][x]) if x in ("4", "2", "3", "10") else CV.phay(f"{TN[lg][k][x]:.3f}") for x in ("4", "2", "1", "3", "10", "11")) if k else "— | — | — | — | — | —"
            o += "".join(f" | {pc(KH[(lg, c)][x][0])[:-2]}–{pc(KH[(lg, c)][x][1])}" for x in ("4", "2")) if k else " | — | —"
            L.append(f"| {lg} | {'có cổng' if c else 'không cổng'} | {ten(k)} | {o} |")
    L += ["", "## 2. Điểm chọn tiếng Anh trên 47 nhóm chưa thấy", ""]
    k0, k1 = C["en"][False], C["en"][True]
    if k0 and k1:
        L += ["| Điểm | Vu oan | Bắt bản sửa | Đúng cả nhãn 02 / 03 | Req 1 | Req 3 |", "|---|---|---|---|---|---|"]
        for k in (k0, k1):
            m = KQ[k]["ng"]["en mới"]
            L.append(f"| {ten(k)} | {ty(m['4'])} | {ty(m['2'])} | {ty(m['dung_nhan'])} | {CV.phay(format(m['1'], '.3f'))} | {ty(m['3'])} |")
        a, b = KQ[k1]["nhan"], KQ[k0]["nhan"]
        L += ["", f"Hiệu ghép cặp (có cổng − không cổng), khoảng 95 % theo nhóm kênh: bắt bản sửa {o_hieu(hieu_ghep_cap(moi, a, b, True))}; "
              f"vu oan {o_hieu(hieu_ghep_cap(moi, a, b, False))}."]
        from bat_sua_en import LOAI
        L += ["", "| Loại sửa | " + " | ".join(ten(k) for k in (k0, k1)) + " |", "|---|---|---|"]
        for loai in LOAI:
            xs = [t for t in moi if t.kind == loai]
            L.append(f"| {loai} ({len(xs)}) | " + " | ".join(ty((sum(KQ[k]["nhan"][t.id][0] in HC.ED for t in xs), len(xs))) for k in (k0, k1)) + " |")
        L += ["", "### Cùng trần vu oan ngoài đời: lợi đến từ đâu", "",
              "Mỗi ô là mức bắt cao nhất trên 47 nhóm mới trong nhóm cấu hình đó. Chọn ngay trên tập đo nên chỉ để **giải thích**, không để chọn điểm.", ""] + bang_cung_vu_oan(KQ)
    else:
        L.append("Một bên không có điểm đạt luật chọn, không so sánh.")
    L += ["", "## 3. Toàn lưới (vu oan · bắt)", "",
          "| Ngân sách kênh | Cổng | natvi | naten | " + " | ".join(tap) + " | en mới: đúng cả nhãn |", "|---|---|---|---|" + "---|" * (len(tap) + 1)]
    for k, v in KQ.items():
        L.append(f"| {k[0]} | {CQ.ten_q(k[1])} | " + " | ".join(f"{pc(v['tn'][lg]['4'])} · {pc(v['tn'][lg]['2'])}" for lg in ("vi", "en")) + " | "
                 + " | ".join(f"{ty(v['ng'][b]['4'])} · {ty(v['ng'][b]['2'])}" for b in tap) + f" | {ty(v['ng']['en mới']['dung_nhan'])} |")
    L += ["", "Đọc bảng:",
          "- «Bắt» = gán 02 hoặc 03; «đúng cả nhãn» đòi đúng loại. Nới kênh có thể thêm dòng báo sai loại, nên phải xem cả hai.",
          "- Req 10 tính cả đoạn bị bỏ sót nên tự tăng khi bắt nhiều hơn; Req 11 (IoU) chỉ tính trên đoạn đã bắt. Không dùng riêng Req 10 để kết luận về định vị.",
          "- Cột bộ cào cũ: các bộ này nằm trong dữ liệu học của cổng (OOF theo nhóm kênh), lạc quan hơn nguồn chưa thấy.", ""]
    return L


# ------------------------------------------------------------------ chay
def chay() -> None:
    from giu_rieng import la_giu_rieng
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
    ctx = MP.tao_ctx()
    tn, ng = CV.nap_tn(ctx), CV.nap_ngoai(teps, la_giu_rieng)
    s_tn, s_ng = CV.oof(tn, ng, "v1")
    print("cong v1 xong", flush=True)
    tap = {"en mới": [t for t in ng.teps if t.bo in CV.BO_MOI and t.lang == "en"], "en cũ": [t for t in ng.teps if t.bo == "scrapeen"],
           "vi cũ": [t for t in ng.teps if t.bo == "scrapevi"], "vi mới": [t for t in ng.teps if t.bo in ("p2x_caovi", "p2x_caovisua")]}
    G: dict = {None: None}
    for q in Q_CONG[1:]:
        th = CQ.nguong_cong_q(tn.y, tn.lang, tn.fold, s_tn, q)
        G[q] = {**dict(zip(tn.ids, map(bool, CQ.cong_bao(th, tn.lang, tn.fold, s_tn)))),
                **dict(zip([t.id for t in ng.teps], map(bool, CQ.cong_bao(th, ng.lang, ng.fold, s_ng))))}
    ctx.dat_ngoai(None, "tn")
    KQ: dict = {}
    for n, ns in {**NGAN_MIN, **NGAN}.items():
        ctx.dat_ngoai(None, "tn")                                       # xoa cache dong cua ngan sach truoc
        T = MP.nguong_bang(ctx, ns)
        nh = MP.cham_het(ng.teps, lambda t, _, T=T: T[(t.lang, t.fold)], False, lencal, calib)
        recs = ctx.records(**ns, ftts=0.0)
        for q in (Q_CONG if n in NGAN else (None,)):
            nc = HC.ap_cong_nhan(nh, G[q])
            KQ[(n, q)] = {"tn": tu_nhien(ctx, recs, G[q]), "ng": {b: ngoai_doi(ts, nc) for b, ts in tap.items()}, "nhan": nc}
        print(n, "xong", flush=True)
    _, C = chon_het(KQ)
    KH = {(lg, c): khoang_tn(ctx, {**NGAN_MIN, **NGAN}[k[0]], G[k[1]], lg) for lg, v in C.items() for c, k in v.items() if k}
    with open(OUT_PKL, "wb") as fh:
        pickle.dump({"s_tn": s_tn, "s_ng": s_ng, "ids_tn": tn.ids, "ids_ng": [t.id for t in ng.teps], "KQ": KQ}, fh)
    with open(OUT_MD, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lap_bao_cao(KQ, tap, KH)))
    print("->", OUT_MD)


def selftest() -> None:
    d = {("a", None): {"2": 0.6, "4": 0.02}, ("b", None): {"2": 0.9, "4": 0.031}, ("a", 0.9): {"2": 0.7, "4": 0.03}, ("b", 0.9): {"2": 0.7, "4": 0.01}}
    assert chon(d, False) == ("a", None) and chon(d, True) == ("b", 0.9) and chon({("b", None): d[("b", None)]}, False) is None
    mk = lambda i, e, g: MP.Tep(i, "p2x_caoen", e, "x", g, 0, "en", "01", False, False)      # noqa: E731
    ts = [mk("x", "02", "g1"), mk("y", "03", "g2"), mk("z", "01", "g1")]
    A, B = {"x": ("02", []), "y": ("02", []), "z": ("01", [])}, {"x": ("01", []), "y": ("01", []), "z": ("01", [])}
    assert hieu_ghep_cap(ts, A, B, True) == (1.0, 1.0, 1.0) and hieu_ghep_cap(ts, A, B, False) == (0.0, 0.0, 0.0)
    assert ngoai_doi(ts, A)["dung_nhan"] == (1, 2)
    assert tot_nhat({"a": (0.05, 0.5), "b": (0.06, 0.7), "c": (0.09, 0.9)}, 0.06) == "b" and tot_nhat({"a": (0.05, 0.5)}, 0.01) is None
    assert len(NGAN_MIN) == N_MIN and abs(NGAN_MIN["mịn 24"]["f03"] - F_["f03"]) < 1e-12
    assert all(v < 0.5 for ns in NGAN.values() for v in ns.values())
    print("noi_kenh selftest dat")


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        selftest()
    else:
        chay()
