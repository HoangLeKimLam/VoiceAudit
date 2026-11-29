# -*- coding: utf-8 -*-
"""P2 — PHEP THU «dat nguong kenh doan tren ca tep that NGOAI DOI»: khong ai hoc lai mo hinh, chi doi tap tep that dung de dat nguong cho 4 kenh
doan (ghep, xoa, khu on doan, doi giong doan). Dong duoc giai ma bang DUNG ham cua he thong (detect.decode_file, fusion.decode_regions) va nguong
duoc dieu chinh theo do dai (lencal) nhu san pham; chi bo qua cac luat o tang ho so (cat mep) va luat toi da 2 dong / khuc (cap_rows: co the doi 03 -> 02
khi hai dong 02 diem cao day mot dong 03 ra; o nguong san pham chi 3 / 2134 tep khac).

Bien the nguong kenh doan (luat chung: phan vi 1 - ngan sach cua diem lon nhat moi tep that, cung ngon ngu, cac fold KHAC):
  sp      = nguong san pham dang dung (doc tu scores.npz cua luot e2e; chi co cho bo cao) -> kiem xem mo phong co khop san pham khong
  tn      = chi tep that tu nhien (tu tinh lai; doi chung cua cac bien the duoi)
  tn+cao  = gop tep that tu nhien va tep that cao (nhom kenh khac fold)
  max     = lay nguong lon hon giua «tn» va «chi tep that cao»
Dau ca tep: giu quyet dinh hien co (tu nhien: diem >= nguong; cao: dong cua san pham trong luot e2e). Hai dong cuoi thay dau doi giong ca tep bang
ban hoc lai «that_x5» (lanes/P2/dau_ca_tep/hoc_lai_giong.py) de uoc luong khi ket hop ca hai thay doi.
scrape* la tap kiem thu cua nhom: THAM DO.

  bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/chuan_hoa/nguong_ngoai_doi.py        ·        ... selftest"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, BASE)
import numpy as np  # noqa: E402

CACHE = os.path.join(BASE, ".tmp_v6", "cache")
RES = os.path.join(BASE, ".tmp_v6", "results")
DOAN = ("ghep", "xoa", "den", "voi")
Q_DOAN = {"ghep": 0.01, "xoa": 0.01, "den": 0.03, "voi": 0.03}
Q_DAU = 0.005
L2 = {"ghep": "03_ghep_giong_that", "xoa": "03_ghep_giong_that", "den": "02_nen_cuc_bo", "voi": "02_giong_cuc_bo"}
L2_NEN, L2_GIONG = "02_nen_toan_cuc", "02_giong_toan_cuc"
C04 = ("04", "tu_choi")
FA = ("02", "03")
DT = 0.02


def kenh_no(P: np.ndarray, T: dict) -> dict[str, bool]:
    """Kenh doan nao cho it nhat mot dong, theo dung ham giai ma cua he thong."""
    from v6.boundary import detect as D
    from v6.boundary import fusion as F
    rows = D.decode_file(P, (T["ghep"], T["xoa"]), len(P) * DT)
    via = {r["via"] for r in rows}
    reg = {r["level2"] for r in F.decode_regions([P[:, 2], P[:, 3]], [T["den"], T["voi"]], (L2["den"], L2["voi"]))}
    return {"ghep": "ranh_gioi_ghep" in via, "xoa": "ranh_gioi_xoa" in via, "den": L2["den"] in reg, "voi": L2["voi"] in reg}


def nhan_tep(no: dict[str, bool], dau_no: bool, nhan_cu: str = "01", xam: bool = False) -> str:
    """03 neu ghep / xoa co dong; 02 neu con dong nao (kenh doan 02 hoac dau ca tep); het dong: 04 neu tep dang o vung xam, khong thi 01."""
    if nhan_cu not in ("01", "04") + FA:
        return nhan_cu
    if no["ghep"] or no["xoa"]:
        return "03"
    if no["den"] or no["voi"] or dau_no:
        return "02"
    return "04" if nhan_cu == "04" and xam else "01"


def nap_tu_nhien() -> dict:
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    ctx = F9.Ctx9("fuse1", "fuse1", "h2", F.NAT_SETS)
    recs = pickle.load(open(os.path.join(CACHE, "p2_recs_ngansach3.pkl"), "rb"))
    exp = np.array([r["expected"] for r in recs])
    ids = [r["id"] for r in recs]
    return {"ids": ids, "P": [ctx.PB[i] for i in ids], "mx": np.stack([r["mx"][:4] for r in recs]), "hp": np.stack([r["hp"][:2] for r in recs]),
            "fold": np.array([r["fold"] for r in recs]), "lang": np.array([r["lang"] for r in recs]), "exp": exp, "that": exp == "01",
            "hoc": (exp == "01") & ~np.array([bool(r["chuyen"]) for r in recs]), "dur": np.array([len(ctx.PB[i]) * DT for i in ids])}


def nap_cao(tag: str) -> dict:
    rows = json.load(open(os.path.join(RES, f"e2e_v9F{tag}.json"), encoding="utf-8"))["rows"]
    root = os.path.join(BASE, ".tmp_v6", "e2e9", f"e2e_v9F{tag}_s0of1")
    man = {e["id"]: set(e["meta"].get("level2") or []) for s in ("scrapevi", "scrapeen")
           for e in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8"))}
    keep = [r for r in rows if r.get("k1") not in C04]
    P, Tsp, ops, xam_khac, xam = [], [], [], [], []
    for r in keep:
        z = np.load(os.path.join(root, r["id"], "scores.npz"), allow_pickle=True)
        P.append(z["pb0"].astype(np.float32))
        Tsp.append(json.loads(z["T0"].item()))
        oc = json.load(open(os.path.join(root, r["id"], "ho_so.json"), encoding="utf-8"))["output_chinh"]
        ops.append([t.get("nhan_cap2") for t in oc.get("thao_tac", [])])
        g = [x["noi_dung"] for x in oc.get("ly_do_04") or [] if x.get("duong") == "K3_vung_xam"]
        xam.append(bool(g))
        xam_khac.append(any("đổi giọng" not in x for x in g))
    exp = np.array([r["exp"] for r in keep])
    return {"ids": [r["id"] for r in keep], "P": P, "Tsp": Tsp, "ops": ops, "xam": np.array(xam), "xam_khac": np.array(xam_khac),
            "mx": np.stack([p[:, :4].max(0) for p in P]), "fold": np.array([r["fold"] for r in keep]), "lang": np.array([r["set"][-2:] for r in keep]),
            "exp": exp, "that": exp == "01", "hoc": np.array([r["kind"] == "nguyen_ban" for r in keep]), "got": np.array([r["got"] for r in keep]),
            "dur": np.array([float(r["dur"]) for r in keep]), "l2": [man[r["id"]] for r in keep]}


def nguong_goc(N: dict, C: dict, kieu: str) -> dict:
    """{(ngon ngu, k): {kenh doan: nguong}} — phan vi 1 - q cua diem lon nhat moi tep that cung ngon ngu, fold khac k."""
    out = {}
    for lg in ("vi", "en"):
        for k in range(5):
            mn = N["hoc"] & (N["lang"] == lg) & (N["fold"] != k)
            mc = C["hoc"] & (C["lang"] == lg) & (C["fold"] != k)
            d = {}
            for c, ten in enumerate(DOAN):
                tn, cao = np.quantile(N["mx"][mn, c], 1 - Q_DOAN[ten]), np.quantile(C["mx"][mc, c], 1 - Q_DOAN[ten])
                gop = np.quantile(np.concatenate([N["mx"][mn, c], C["mx"][mc, c]]), 1 - Q_DOAN[ten])
                d[ten] = float({"tn": tn, "tn+cao": gop, "max": max(tn, cao)}[kieu])
            out[(lg, k)] = d
    return out


def theo_do_dai(T: dict, lang: str, fold: int, dur: float, cal: dict | None) -> dict:
    if cal is None:
        return T
    from v6.product import lencal as LC
    return LC.adjust(T, float(dur), LC.sigma_for(cal, lang, int(fold)), cal["d_ref"], bool(cal.get("two_sided")))


def cham(D_: dict, Tg: dict | None, cal: dict | None) -> list[dict]:
    """Kenh doan no / khong cho tung tep. Tg None: dung nguong san pham ghi trong scores.npz (e2e luu nguong GOC, chua dieu chinh do dai -> dieu chinh o day)."""
    out = []
    for n, P in enumerate(D_["P"]):
        goc = D_["Tsp"][n] if Tg is None else Tg[(D_["lang"][n], int(D_["fold"][n]))]
        out.append(kenh_no(P, theo_do_dai(goc, D_["lang"][n], D_["fold"][n], D_["dur"][n], cal)))
    return out


def ti_le(m) -> str:
    m = np.asarray(m, bool)
    return f"{int(m.sum())}/{len(m)} = {m.mean() * 100:.1f} %" if len(m) else "—"


def dau_tu_nhien(N: dict) -> np.ndarray:
    """Dau khu on / doi giong ca tep no tren tep tu nhien: diem OOF >= phan vi 1 - 0,005 cua tep that cung ngon ngu fold khac. Tra (n, 2) bool."""
    out = np.zeros((len(N["ids"]), 2), bool)
    for lg in ("vi", "en"):
        for k in range(5):
            m = (N["lang"] == lg) & (N["fold"] == k)
            thr = np.quantile(N["hp"][N["hoc"] & (N["lang"] == lg) & (N["fold"] != k)], 1 - Q_DAU, axis=0)
            out[m] = N["hp"][m] >= thr
    return out


def giong_hoc_lai(N: dict, C: dict, bien_the: str = "that_x5") -> tuple[np.ndarray, np.ndarray]:
    """Quyet dinh cua ban hoc lai dau doi giong ca tep (diem >= nguong cua chinh no) cho tep tu nhien va tep cao."""
    k = pickle.load(open(os.path.join(CACHE, "p2_giong_hoclai.pkl"), "rb"))
    kq = k["kq"][bien_the]
    out = []
    for D_, ids, p in ((N, k["ids_n"], kq["pn"]), (C, k["ids_s"], kq["ps"])):
        pos = {i: n for n, i in enumerate(ids)}
        out.append(np.array([p[pos[i]] >= kq["T"][(lg, int(f))] for i, lg, f in zip(D_["ids"], D_["lang"], D_["fold"])]))
    return out[0], out[1]


def dong_bang(ten: str, N: dict, C: dict, no_n: list | None, no_c: list, dau_n: np.ndarray | None, giong_c: np.ndarray | None) -> str:
    """Mot dong bang 1. dau_n: (n,) dau ca tep no tren tep tu nhien. giong_c None: dung dong doi giong cua san pham; khac None: thay bang quyet dinh nay."""
    o = []
    if no_n is None:
        o += ["—", "—"]
    else:
        ln = np.array([nhan_tep(no_n[n], bool(dau_n[n])) for n in range(len(no_n))])
        o += [" · ".join(ti_le(np.isin(ln[N["that"] & (N["lang"] == lg)], FA)) for lg in ("vi", "en")),
              " · ".join(ti_le(np.isin(ln[~N["that"] & (N["lang"] == lg)], FA)) for lg in ("vi", "en"))]
    lc = []
    for n in range(len(no_c)):
        nen = L2_NEN in C["ops"][n]
        if giong_c is None:
            lc.append(nhan_tep(no_c[n], nen or L2_GIONG in C["ops"][n], C["got"][n], bool(C["xam"][n])))
        else:
            lc.append(nhan_tep(no_c[n], nen or bool(giong_c[n]), C["got"][n], bool(C["xam_khac"][n])))
    lc = np.array(lc)
    o += [" · ".join(ti_le(np.isin(lc[C["that"] & (C["lang"] == lg)], FA)) for lg in ("vi", "en")) + f" · **{ti_le(np.isin(lc[C['that']], FA))}**",
          f"**{ti_le(np.isin(lc[~C['that']], FA))}**"]
    return f"| {ten} | " + " | ".join(o) + " |"


def bang_kenh(C: dict, KQ: dict) -> list[str]:
    L = ["\n## 2. Từng kênh đoạn trên bộ cào: số tệp thật bị báo (trên " + str(int(C["that"].sum())) + ") · tỷ lệ bắt tệp có đúng loại thao tác đó\n",
         "| Ngưỡng | " + " | ".join(DOAN) + " |", "|---|" + "---|" * len(DOAN)]
    for ten, no in KQ.items():
        o = []
        for k in DOAN:
            f = np.array([x[k] for x in no])
            pos = np.array([L2[k] in s for s in C["l2"]]) & ~C["that"]
            o.append(f"{int(f[C['that']].sum())} · {f[pos].mean() * 100:.0f} %")
        L.append(f"| {ten} | " + " | ".join(o) + " |")
    L.append("\nCột ghep và xoa dùng chung mẫu số «tệp có ghép hoặc xoá» (nhãn không tách hai loại), nên tỷ lệ bắt của từng kênh thấp là bình thường.")
    return L


def bang_nguong(Ts: dict) -> list[str]:
    L = ["\n## 3. Ngưỡng trung bình trên 5 fold (trước khi chỉnh theo độ dài)\n", "| Ngưỡng | Ngôn ngữ | " + " | ".join(DOAN) + " |", "|---|---|" + "---|" * len(DOAN)]
    for ten, T in Ts.items():
        for lg in ("vi", "en"):
            L.append(f"| {ten} | {lg} | " + " | ".join(f"{np.mean([T[(lg, k)][c] for k in range(5)]):.3f}" for c in DOAN) + " |")
    return L


def selftest() -> None:
    P = np.zeros((500, 6), np.float32)
    T = {"ghep": 0.9, "xoa": 0.9, "den": 0.5, "voi": 0.5}
    assert not any(kenh_no(P, T).values())
    P[100:140, 2] = 0.9                                              # 0,8 s vuot nguong khu on doan -> co dong
    P[300:305, 3] = 0.9                                              # 0,1 s vuot nguong doi giong doan -> qua ngan, khong co dong
    P[200, 0] = 0.99
    k = kenh_no(P, T)
    assert k["den"] and not k["voi"] and k["ghep"] and not k["xoa"]
    f = {"ghep": False, "xoa": False, "den": False, "voi": False}
    assert nhan_tep(f, False) == "01" and nhan_tep(f, True) == "02" and nhan_tep({**f, "xoa": True}, True) == "03" and nhan_tep({**f, "voi": True}, False) == "02"
    assert nhan_tep(f, False, "04", xam=True) == "04" and nhan_tep(f, False, "04", xam=False) == "01" and nhan_tep(f, True, "04", xam=True) == "02"
    assert theo_do_dai(T, "vi", 0, 10.0, None) is T and ti_le([True, False, False, False]) == "1/4 = 25.0 %"
    print("selftest dat")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="chay", choices=("chay", "selftest"))
    ap.add_argument("--tag-e2e", default="_p2_scrape_all_gpu")
    ap.add_argument("--out", default=os.path.join(BASE, "lanes", "P2", "chuan_hoa", "KET_QUA_NGUONG.md"))
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        selftest()
        return 0
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    N, C = nap_tu_nhien(), nap_cao(a.tag_e2e)
    lp = os.path.join(RES, "lencal_v9F.json")
    cal = json.load(open(lp, encoding="utf-8")) if os.path.exists(lp) else None
    print(f"tu nhien {len(N['ids'])} tep · cao {len(C['ids'])} tep · lencal {'co' if cal else 'KHONG co'} · nap {time.time() - t0:.0f} s", flush=True)
    Ts = {k: nguong_goc(N, C, k) for k in ("tn", "tn+cao", "max")}
    no_c = {"sp": cham(C, None, cal), **{k: cham(C, T, cal) for k, T in Ts.items()}}
    no_n = {k: cham(N, T, cal) for k, T in Ts.items()}
    print(f"giai ma xong ({time.time() - t0:.0f} s)", flush=True)
    dau_n = dau_tu_nhien(N).any(1)
    nen_n = dau_tu_nhien(N)[:, 0]
    gn, gc = giong_hoc_lai(N, C)
    sp_ops = np.array([nhan_tep(no_c["sp"][n], L2_NEN in C["ops"][n] or L2_GIONG in C["ops"][n], C["got"][n], bool(C["xam"][n])) for n in range(len(C["ids"]))])
    L = ["# Đặt ngưỡng kênh đoạn trên cả tệp thật ngoài đời — THĂM DÒ\n",
         f"Sinh bởi `lanes/P2/chuan_hoa/nguong_ngoai_doi.py`. Tự nhiên: {len(N['ids'])} tệp natvi + naten (điểm khung OOF). Cào: {len(C['ids'])} tệp của lượt e2e `{a.tag_e2e}` (GPU fp32). "
         "Mô hình và ngưỡng của fold k không thấy người nói / nhóm kênh fold k. Bộ cào là tập kiểm thử của nhóm.",
         f"\n**Kiểm mô phỏng:** giải mã lại bằng ngưỡng sản phẩm cho đúng nhãn của lượt e2e ở {int((sp_ops == C['got']).sum())}/{len(C['ids'])} tệp "
         f"(vu oan mô phỏng {ti_le(np.isin(sp_ops[C['that']], FA))}, sản phẩm {ti_le(np.isin(C['got'][C['that']], FA))}).\n",
         "## 1. Nhãn tệp theo từng cách đặt ngưỡng kênh đoạn\n",
         "| Ngưỡng kênh đoạn · đầu cả tệp | Tự nhiên: vu oan tệp thật vi · en (OOF) | Tự nhiên: bắt tệp sửa vi · en (OOF) | **Cào: vu oan tệp thật vi · en · chung** | **Cào: bắt tệp sửa** |", "|---|---|---|---|---|",
         dong_bang("sp (ngưỡng sản phẩm) · đầu như sản phẩm", N, C, None, no_c["sp"], None, None)]
    for k in ("tn", "tn+cao", "max"):
        L.append(dong_bang(f"{k} · đầu như sản phẩm", N, C, no_n[k], no_c[k], dau_n, None))
    for k in ("tn", "tn+cao", "max"):
        L.append(dong_bang(f"{k} · đầu đổi giọng học lại (`that_x5`)", N, C, no_n[k], no_c[k], nen_n | gn, gc))
    L += bang_kenh(C, no_c) + bang_nguong(Ts)
    open(a.out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
