# -*- coding: utf-8 -*-
"""P2 (THAM DO, GPU fp32) — CONG CU LA: muc tang cua cac cau hinh trong KET_QUA_HE.md (tieng Anh) con khong khi gap ho cong cu chua hoc?
Ba luot; moi luot GIAU han mot nhom ho cong cu (V1..V6 doi giong, N1..N5 khu on) khoi MOI du lieu hoc cua hai dau ca tep va cua cong
(tap tu nhien, cap doi chung, bo cao cu), hoc lai, roi cham tep sua bang dung cac ho bi giau. Moc cung bi giau nhu vay de so cong bang.
Diem van hanh GIU NGUYEN nhu he.py da chon (doc tu p2_he.pkl), khong chon lai.
Gioi han: kenh doan (ghep / xoa / den / voi) la cua san pham, da hoc moi ho.

  PYTHONPATH="$PWD/.cache/gpu_lib" bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/he_de_nghi/cong_cu_la.py
  .venv/Scripts/python.exe lanes/P2/he_de_nghi/cong_cu_la.py selftest"""
from __future__ import annotations

import json
import os
import pickle
import sys
from dataclasses import replace

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(BASE, "lanes", "P2", "dau_ca_tep"))
import numpy as np  # noqa: E402

import dau_moi as DM  # noqa: E402
import he as HE  # noqa: E402

CV, HC, MP, CQ, NK = HE.CV, HE.HC, HE.MP, HE.CQ, HE.NK
CAP = DM.HC
GR = DM.GR
OUT_MD = os.path.join(HERE, "KET_QUA_CONG_CU_LA.md")
OUT_PKL = os.path.join(HC.CACHE, "p2_cong_cu_la.pkl")
LUOT = (("V1", "V2", "N1"), ("V3", "V4", "N2"), ("V5", "V6", "N3", "N5"))
CAU_HINH = (HE.MOC, "đầu mới, cổng mọi kênh", "đầu cũ, cổng kênh đoạn", "đầu mới, cổng kênh đoạn")
HO_BIET = {f"V{n}" for n in range(1, 7)} | {f"N{n}" for n in (1, 2, 3, 4, 5, 7)} | {"VC (VSASV)"}
LOAI_02 = ("giong_toan_cuc", "giong_cuc_bo", "nen_toan_cuc", "nen_cuc_bo")


def ho_cua(meta: dict) -> frozenset:
    """Cac ho cong cu 02 co trong mot tep. Ham thuan."""
    return frozenset(str(x.get("family") or x.get("tool_family")) for x in meta.get("edits") or [] if str(x.get("level2", "")).startswith("02"))


def ho_bo(cac_bo) -> dict[str, frozenset]:
    out = {}
    for bo in cac_bo:
        with open(os.path.join(BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8") as fh:
            out.update({e["id"]: ho_cua(e["meta"]) for e in json.load(fh)})
    return out


def hoc_dau(N: dict, C: dict, an_n: np.ndarray, an_c: np.ndarray, dich: list, dt: str = DM.DT, them: str | None = DM.THEM) -> tuple[dict, dict]:
    """Hoc lai hai dau (mac dinh cong thuc cap_3t; dt = L12, them = None la cong thuc dau san pham) bo cac tep an_*; tra ({dau: {id: diem}} cho cac bo trong dich, {dau: {id: diem OOF tu nhien}})."""
    from v6.boundary import heads2 as H2
    cot, n_pca = CAP.DAC_TRUNG[dt]
    diem, tn = {d: {} for d in CAP.DAU}, {}
    for dau in CAP.DAU:
        p = np.zeros(len(N["ids"]))
        for k in range(5):
            mn, yn, mc, yc = CAP.tap_hoc(N, C, dau, them, k)
            mn, mc = mn & ~an_n, mc & ~an_c
            m = H2.fit_final(np.concatenate([N["X"][mn][:, cot], C["X"][mc][:, cot]]), np.concatenate([yn[mn], yc[mc]]), n_pca)
            te = N["fold"] == k
            p[te] = H2.predict_final(m, N["X"][te][:, cot])
            for ids, X, fold in dich:
                i_te = np.flatnonzero(fold == k)
                if len(i_te):
                    diem[dau].update({str(ids[i]): float(x) for i, x in zip(i_te, H2.predict_final(m, X[i_te][:, cot]))})
        tn[dau] = {str(i): float(x) for i, x in zip(N["ids"], p)}
        print("   dau", dau, "xong", flush=True)
    return diem, tn


def oof_cong(tn, ng, an_tn: np.ndarray, an_ng: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nhu cong_v2.oof ban v1, bo them cac tep an_* khoi tap hoc. Khong giau gi thi trung cong_v2.oof."""
    s_tn, s_ng = np.zeros(len(tn.ids), np.float32), np.zeros(len(ng.teps), np.float32)
    n = tn.Xk.shape[1]
    for k in range(5):
        a, b = (tn.fold != k) & ~an_tn, CV.mat_na_hoc(ng, "v1") & (ng.fold != k) & ~an_ng
        X, y = np.concatenate([tn.Xk[a], ng.X[b]]), np.concatenate([tn.y[a], ng.y[b]])
        nhom = np.concatenate([[f"tn|{g}" for g in tn.lang[a]], [f"ngoai|{g}" for g in ng.lang[b]]])
        for s, D, te in ((s_tn, tn.Xk, tn.fold == k), (s_ng, ng.X, ng.fold == k)):
            s[te] = np.mean([HC.hoc_du_doan(X, y, HC.trong_so(y, nhom), D[te], n, CV.KIEU, sd) for sd in HC.SEEDS], 0)
    return s_tn, s_ng


def cham_he(ctx, ng0, HP0, dau: tuple[dict, dict] | None, c: tuple, an_tn: set, an_ng: set, nen: tuple) -> tuple[dict, dict]:
    """(nhan ngoai doi, co bao tu nhien) cua he o diem c = (pham vi cong, kieu nguong, f03, Q, freg, fh). dau None = dau san pham.
    an_tn / an_ng: id khong duoc vao hoc cong. nen = (lencal, calib)."""
    pv, kieu, f03, q, freg, fh = c
    if pv not in ("khong", "moi", "doan"):
        raise ValueError(pv)
    ctx.HP = HP0 if dau is None else {i: np.array([dau[1]["nen"][i], dau[1]["giong"][i], HP0[i][2]], np.float32) for i in ctx.ids}
    ts = ng0.teps if dau is None else HE.thay_dau(ng0.teps, dau[0])
    ctx.dat_ngoai(MP.quan_the_cao([t for t in ts if t.bo in MP.BO_THAT], nen[0]) if kieu == "max" else None, kieu)
    T = MP.nguong_bang(ctx, HE.ngan(f03, freg, fh))
    qua_tn, qua_ng = {}, {t.id: True for t in ts}
    if pv != "khong":
        tn = CV.nap_tn(ctx)
        ng = replace(ng0, teps=ts, X=np.stack([CV.dac_trung_tep(t) for t in ts]))
        s = oof_cong(tn, ng, np.array([i in an_tn for i in tn.ids]), np.array([t.id in an_ng for t in ts]))
        th = CQ.nguong_cong_q(tn.y, tn.lang, tn.fold, s[0], q)
        qua_tn = dict(zip(tn.ids, map(bool, CQ.cong_bao(th, tn.lang, tn.fold, s[0]))))
        qua_ng = {t.id: bool(x) for t, x in zip(ts, CQ.cong_bao(th, ng.lang, ng.fold, s[1]))}
    ts2 = [HE.chi_phan(t, "dau") if pv == "doan" and not qua_ng[t.id] else t for t in ts]
    nh = HC.ap_cong_nhan(MP.cham_het(ts2, lambda t, _: T[(t.lang, t.fold)], False, *nen), qua_ng if pv == "moi" else None)
    PB, PR = ctx.PB, ctx.PR
    if pv == "doan":
        ctx.PB, ctx.PR = ({i: (x if qua_tn.get(i, True) else np.zeros_like(x)) for i, x in P.items()} for P in (PB, PR))
    try:
        tn_ = {r["id"]: r["final"] in HC.ED and (pv != "moi" or qua_tn.get(r["id"], True)) for r in ctx.records(f03, freg, fh, 0.0)}
    finally:
        ctx.PB, ctx.PR = PB, PR
    return nh, tn_


# ------------------------------------------------------------------ bao cao
def ti(ids: list, co: dict) -> tuple[int, int]:
    return sum(bool(co[i]) for i in ids), len(ids)


def gop_giau(teps: list, HO: dict, L: list) -> dict:
    """{id: nhan} cua he giau, moi tep 02 lay tu luot da giau ho cua no. Ham thuan."""
    out = {}
    for t in teps:
        for giau, nh in zip(LUOT, L):
            if HO[t.id] & set(giau):
                out[t.id] = nh[t.id]
    return out


def bao_cao(ng, HO, kq, KQ, ids_en) -> list[str]:
    """KQ = {ho cau hinh: {"du": (nhan, co tn), "giau": [(nhan, co tn)] * 3}}."""
    moi = [t for t in ng.teps if t.bo in CV.BO_MOI and t.lang == "en"]
    that, s03 = [t.id for t in moi if t.exp == "01"], [t.id for t in moi if t.kind in ("xoa_loi", "ghep_thay", "ghep_chen")]
    sua = [t for t in moi if any(HO[t.id] & set(g) for g in LUOT)]
    G = {h: gop_giau(sua, HO, [x[0] for x in v["giau"]]) for h, v in KQ.items()}
    ed = lambda nh: {i: v[0] in HC.ED for i, v in nh.items()}                                                       # noqa: E731
    ty, hs = NK.ty, list(KQ)
    cot = "".join(f" {h}: đã học | **bị giấu** |" for h in hs)
    hang = lambda ids, x, y: "".join(f" {ty(ti(ids, x[h]))} | {ty(ti(ids, y[h]))} |" for h in hs)                    # noqa: E731
    D1, G1 = {h: ed(v["du"][0]) for h, v in KQ.items()}, {h: ed(v) for h, v in G.items()}
    o = ["# Công cụ lạ: cấu hình nào còn lợi khi chưa từng học họ công cụ đó? — THĂM DÒ (GPU fp32)", "",
         "Sinh bởi `lanes/P2/he_de_nghi/cong_cu_la.py`. Ba lượt, mỗi lượt giấu một nhóm họ công cụ (" + "; ".join(" + ".join(x) for x in LUOT) + ") khỏi mọi dữ liệu học của hai đầu cả tệp và của cổng, "
         "học lại, rồi đo trên đúng các họ bị giấu. Điểm vận hành giữ nguyên như `KET_QUA_HE.md`.", "",
         "- Cấu hình «đầu cũ»: cột «đã học» dùng đầu sản phẩm; cột «bị giấu» dùng bản sao do P2 học lại cùng công thức (XLS-R tầng 12, chỉ dữ liệu tự nhiên).",
         "- Các kênh đoạn là mô hình sản phẩm, đã học mọi họ, có mặt ở mọi cấu hình: đây chưa phải công cụ lạ với cả hệ thống. Các họ N4, N7 và VC (VSASV) luôn có trong dữ liệu học.",
         "- «Bắt» = gán 02 hoặc 03.", "", f"## 1. 47 nhóm kênh tiếng Anh mới — bản sửa 02 ({len(sua)} tệp)", "", "| Loại |" + cot, "|---|" + "---|---|" * len(hs)]
    for k in LOAI_02 + ("mọi loại 02",):
        ids = [t.id for t in sua if k in (t.kind, "mọi loại 02")]
        o.append(f"| {k} ({len(ids)}) |" + hang(ids, D1, G1))
    tb = lambda ids, v: sum(ti(ids, ed(x[0]))[0] for x in v["giau"]) / (3 * len(ids))                                # noqa: E731
    o.append(f"| loại 03 ({len(s03)}; «bị giấu» = trung bình ba lượt) |" + "".join(f" {ty(ti(s03, D1[h]))} | {NK.pc(tb(s03, KQ[h]))} |" for h in hs))
    o.append(f"| **vu oan** ({len(that)} tệp thật; «bị giấu» = trung bình ba lượt) |" + "".join(f" {ty(ti(that, D1[h]))} | {NK.pc(tb(that, KQ[h]))} |" for h in hs))
    o += ["", "Hiệu ghép cặp so với mốc khi cả hai đều bị giấu, trên mọi loại 02 (khoảng 95 % theo nhóm kênh):", ""]
    o += [f"- {h}: " + NK.o_hieu(NK.hieu_ghep_cap(sua, G[h], G[HE.MOC], True)) for h in hs if h != HE.MOC]
    o += ["", "## 2. naten (OOF người nói)", "", "| Loại |" + cot, "|---|" + "---|---|" * len(hs)]
    tn_d = {h: v["du"][1] for h, v in KQ.items()}
    tn_g = {h: {i: v["giau"][n][1][i] for i in ids_en["sua"] for n, g in enumerate(LUOT) if ids_en["ho"][i] & set(g)} for h, v in KQ.items()}
    for ten, loc in (("khử ồn", "N"), ("đổi giọng", "V")):
        ids = [i for i in tn_g[HE.MOC] if any(x.startswith(loc) for x in ids_en["ho"][i])]
        o.append(f"| {ten} ({len(ids)}) |" + hang(ids, tn_d, tn_g))
    r4 = lambda v: NK.pc(sum(ti(ids_en["that"], x[1])[0] for x in v["giau"]) / (3 * len(ids_en["that"])))            # noqa: E731
    o.append(f"| **Req 4** ({len(ids_en['that'])} tệp 01) |" + "".join(f" {ty(ti(ids_en['that'], tn_d[h]))} | {r4(KQ[h])} |" for h in hs))
    return o + [""]


def chay() -> None:
    from v6.boundary import detect as D
    from v6.boundary import fusion as F
    from v6.product import calib as CB
    sys.stdout.reconfigure(encoding="utf-8")
    with open(HE.OUT_PKL, "rb") as fh:
        kq = pickle.load(fh)["kq"]
    C_ = {h: kq["chon"][("en", h)]["c"] for h in CAU_HINH if kq["chon"][("en", h)]["c"]}
    MP.TAGS = {**MP.TAGS, CV.TAG_EN: ("p2x_caoen",), CV.TAG_SUA: ("p2x_caoensua",)}
    with open(os.path.join(MP.RES, "lencal_v9F.json"), encoding="utf-8") as fh:
        nen = (json.load(fh), CB.load("h2"))
    ng0 = CV.nap_ngoai(MP.nap_cao()[0], GR.la_giu_rieng)
    ctx = MP.tao_ctx()
    HP0 = ctx.HP
    items = D.load_items(keep=("edits",))
    N, C = CAP.nap_tu_nhien(), CAP.nap_cap()
    C["giu"] = C["giu"] | np.array([s == "en_cu" and GR.la_giu_rieng(g) for s, g in zip(C["nguon"], C["nhom"])])
    ho_n = [ho_cua(items[i]["meta"]) for i in N["ids"]]
    la = {h for x in ho_n for h in x} - HO_BIET
    if la:
        raise SystemExit(f"ho cong cu khong nhan ra (khong giau duoc): {la}")
    bos = sorted({t.bo for t in ng0.teps})
    HO, dich = ho_bo(bos), [DM.nap_bo(b) for b in bos]
    ho_tn = {i: ho_cua(items[i]["meta"]) for i in ctx.ids}
    with open(HE.DAU_PKL, "rb") as fh:
        D3 = pickle.load(fh)
    KQ = {h: {"giau": []} for h in C_}
    for h, c in C_.items():
        KQ[h]["du"] = cham_he(ctx, ng0, HP0, (D3["diem"], D3["tu_nhien"]) if HE.HO[h][0] == "cap_3t" else None, c, set(), set(), nen)
        cu = kq["nhan"][("en", h)]
        en = [t.id for t in ng0.teps if t.lang == "en"]
        lech = sum((KQ[h]["du"][0][i][0] in HC.ED) != (cu[i][0] in HC.ED) for i in en)
        print("kiem", h, "lech so voi he.py:", lech, "/", len(en), flush=True)
        if lech > 0.005 * len(en):
            raise SystemExit("khong tai tao duoc he.py")
    for giau in LUOT:
        an = set(giau)
        print("giau", giau, flush=True)
        a_n, a_c = np.array([bool(x & an) for x in ho_n]), np.isin(C["ho"], giau)
        dau = {"cap_3t": hoc_dau(N, C, a_n, a_c, dich), "goc": hoc_dau(N, C, a_n, a_c, dich, "L12", None)}
        a_tn, a_ng = {i for i, x in ho_tn.items() if x & an}, {i for i, x in HO.items() if x & an}
        for h, c in C_.items():
            KQ[h]["giau"].append(cham_he(ctx, ng0, HP0, dau[HE.HO[h][0]], c, a_tn, a_ng, nen))
    en = [i for i in ctx.ids if ctx.lang[i] == "en"]
    ids_en = {"sua": [i for i in en if ho_tn[i]], "ho": ho_tn, "that": [i for i in en if F.expected_of(ctx.items[i]["meta"]) == "01"]}
    with open(OUT_PKL, "wb") as fh:
        pickle.dump(KQ, fh)
    with open(OUT_MD, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(bao_cao(ng0, HO, kq, KQ, ids_en)))
    print("->", OUT_MD)


def selftest() -> None:
    assert ho_cua({"edits": [{"level2": "02_nen_cuc_bo", "family": "N1"}, {"level2": "03_x"}, {"level2": "02_giong_cuc_bo", "tool_family": "V2"}]}) == {"N1", "V2"}
    assert ho_cua({}) == frozenset() and len({h for x in LUOT for h in x}) == sum(len(x) for x in LUOT)
    t = [MP.Tep(i, "b", "02", "k", "g", 1, "en", "02", False, False, []) for i in "ab"]
    g = gop_giau(t, {"a": frozenset({"V3"}), "b": frozenset({"N4"})}, [{"a": 0, "b": 0}, {"a": 1, "b": 1}, {"a": 2, "b": 2}])
    assert g == {"a": 1}, g
    assert ti(["x", "y"], {"x": True, "y": False}) == (1, 2)
    print("cong_cu_la selftest dat")


if __name__ == "__main__":
    selftest() if sys.argv[1:] == ["selftest"] else chay()
