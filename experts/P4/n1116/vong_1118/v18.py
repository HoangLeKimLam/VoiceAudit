# -*- coding: utf-8 -*-
"""vong_1118 (lanes/P4/moi_1116/BAO_vong_1118.md). Moc so: FBGME3_FTBE3 (oof/fbgme3_<s> cot 0, oof/h6ftbe3_<s> cot 1).
  gvi --g G --ra R      : VIEC 1. cot 0 vi = kh.fbg (day.py day + thanh vien bg) voi cong g (thay 0,1) -> MEPD (kh.mep) ->
                          moi tep KHONG phai vi natvi goc lay tu fbgme3_<s> (en giu ung vien) -> oof/<R>_<s>. g 0,1 phai trung fbgme3_<s>.
  gen --g G --ra R      : VIEC 3b. = ghep_en/ge.py nat voi cong g cho bg phia en (W da gop o 0,1 giu nguyen) -> MEPD -> oof/<R>_<s>. g 0,1 phai trung fbgme3_<s>.
  bang --cong vi1|en3b  : thuoc cuoi (cache tc.py) + cong dat truoc (BAO §1 / §3b) -> --md, cache/CONG_<tag>.json
  giai11 --md M         : VIEC 3a. 11g en FBGM3 vs FBGME3: thao tac ghep en (i) ca hai co dong giao (ii) chi FBGME3 (iii) chi FBGM3
  day --tag _bg_s1 --bo : (GPU) cham DAY LoRA bg seed khac tren tep EN bo thuc te -> cache/day_bg_en<tag>_<bo>.pkl (= ge.day)
  tt --md M --bo ..     : VIEC 3b + 3c. harness bao_kv (tau vi bo VSS): FBG_FTBE, FBGE_FTBE (bg s0/s1/s2 en, g 0,1), FBGEg002 / FBGEg0 (bg s0, g)"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import sys

import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
for p in ("", "experts/P4/h6i8_v1", "experts/P4/n1116/ket_hop", "experts/P4/n1116/ghep_en"):
    sys.path.insert(0, os.path.join(KHO, p))
import kh as K  # noqa: E402
import ge as GE  # noqa: E402
import score as S  # noqa: E402
from experts.P4 import common as C  # noqa: E402

CD = os.path.join(C.P4, "cache", "n1118_vong")
SEEDS = K.SEEDS
BGT = {"vft4v": "bg", "vft4vs1": "bg_s1", "vft4vs2": "bg_s2"}
oof = K.oof


def vi_nat(it) -> bool:
    return it is not None and it["meta"].get("lang") == "vi" and it["set"] in C.NAT and it["cfg"] == "goc"


def kiem_trung(ra: str, s: str) -> None:
    x, y = oof(f"{ra}_{s}"), oof(f"fbgme3_{s}")
    d = max(float(np.abs(np.asarray(x[i], np.float32) - np.asarray(y[i], np.float32)).max()) for i in y)
    print(f"kiem {ra}_{s} (g 0,1) vs fbgme3_{s}: max|Δ| {d:.2e}", flush=True); assert d < 1e-3 and set(x) == set(y)


# ---------------------------------------------------------------- VIEC 1: cong g cot 0 vi
def gvi(a) -> None:
    os.environ["M01_CD"] = K.M01
    from experts.P4.n1111.q06_i8_day import day as DY
    from experts.P4.n1111.q06_rtf import thanh_vien as TV
    assert TV.A1.CD == K.M01
    u = pickle.load(open(os.path.join(K.M01, "ung.pkl"), "rb")); nm0, gop0 = TV.nap_mem, TV.gop; items = C.items_nat()
    gs = f"{a.g:g}".replace(".", "")
    for s in a.s:
        w = np.load(GE.BG[s])[: len(u["id"])]
        TV.nap_mem = lambda ten, w=w: w if ten == "w2b" else nm0(ten)
        TV.gop = lambda nen, mem, g, ra: gop0(nen, list(mem) + ["w2b"], g, ra)
        al = os.path.join(C.OOF_DIR, f"{s}h_v18g{gs}.pkl")                  # bi danh rieng -> tep trung gian q06i8d_zw_<s>h_v18g<g> cua minh
        if not os.path.lexists(al):
            os.symlink(f"{s}h.pkl", al)
        DY.day(f"{s}h_v18g{gs}", f"{a.ra}0_{s}", a.g)
    K.mep(argparse.Namespace(s=a.s, vao=f"{a.ra}0", ra=f"{a.ra}0m", kiem=False))
    for s in a.s:
        v, ref = oof(f"{a.ra}0m_{s}"), oof(f"fbgme3_{s}")
        out = {i: (v[i] if vi_nat(items.get(i)) else ref[i]) for i in ref}
        dv = [i for i in ref if vi_nat(items.get(i)) and float(np.abs(np.asarray(v[i], np.float32)[:, 0] - np.asarray(ref[i], np.float32)[:, 0]).max()) > 0]
        print(f"gvi {s} g {a.g}: {len(dv)} tep vi natvi doi cot 0 so fbgme3 -> {C.save_oof(f'{a.ra}_{s}', out)}", flush=True)
        for t in (f"{a.ra}0_{s}", f"{a.ra}0m_{s}", f"q06i8d_zw_{s}h_v18g{gs}"):     # trung gian cua minh (~18 MB moi tep)
            os.remove(os.path.join(C.OOF_DIR, f"{t}.pkl"))
        if a.g == 0.1:
            kiem_trung(a.ra, s)


# ---------------------------------------------------------------- VIEC 3b: cong g cua bg phia en
def en_cot0(c0: np.ndarray, D, add_at, g: float) -> np.ndarray:
    return S.gop(c0, D, add_at, g)


def gen(a) -> None:
    t6 = GE.tab(); n = len(t6["id"]); items = C.items_nat()
    key = {(i, int(t)): k for k, (i, t) in enumerate(zip(t6["id"], t6["t"]))}
    for s in a.s:
        w = np.load(GE.BG[s])[:n]; H, pv = GE.hs_en(w, f"{s}h")
        add = np.full(n, np.nan); ok = (pv > 2e-4) & ~np.isnan(w)
        for f in range(5):
            m = (t6["fold"] == f) & ok; add[m] = GE.LAM * S.zs(w[m], H[f])
        v = oof(f"fbg3_{s}"); out = {}; dem = dict(thay=0, cong_bo=0, thieu=0)
        for i, sc in v.items():
            it = items.get(i); sc = np.asarray(sc, np.float32).copy()
            if it is not None and it["meta"].get("lang") == "en" and it["set"] in C.NAT and it["cfg"] == "goc":
                c0 = sc[:, 0].copy(); D = S.P.dinh(c0); A = np.full(len(D), np.nan)
                for j, t in enumerate(D):
                    k = next((key[(i, int(t) + d)] for d in (0, 1, -1, 2, -2) if (i, int(t) + d) in key), None)
                    if k is None or np.isnan(add[k]):
                        dem["thieu"] += 1; continue
                    dem["cong_bo" if c0[t] < a.g else "thay"] += 1; A[j] = add[k]
                sc[:, 0] = en_cot0(c0, D, A, a.g)
            out[i] = sc
        print(f"gen {s} g {a.g}: {dem} -> {C.save_oof(f'{a.ra}0_{s}', out)}", flush=True)
    K.mep(argparse.Namespace(s=a.s, vao=f"{a.ra}0", ra=a.ra, kiem=False))
    for s in a.s:
        os.remove(os.path.join(C.OOF_DIR, f"{a.ra}0_{s}.pkl"))
        if a.g == 0.1:
            kiem_trung(a.ra, s)


# ---------------------------------------------------------------- bang + cong natvi
MET = ("7a", "7b", "10g", "10x", "11g", "vg", "v03")


def bang(a) -> None:
    TC = os.path.join(C.P4, "cache", "n1113_thuoc_cuoi")
    arms = [x.split("=", 1) for x in a.arms]
    R = {(nm, s): json.load(open(os.path.join(TC, f"cuoi_{p.format(s=s)}.json"))) for nm, p in arms for s in SEEDS}
    L = [f"# {a.tieu_de}", "", "Thước cuối (`tc.py --thuoc cuoi`, A2X @ 0,5 %/kênh; vi = (b) không VSS, en = naten). Ô = TB 3 seed (vg, v03 = tổng 3 seed) · dưới là vft4v / vft4vs1 / vft4vs2.", ""]
    for lg in ("vi", "en"):
        L += [f"**{lg}**", "", "| bản | " + " | ".join(MET) + " |", "|---|" + "---|" * len(MET)]
        for nm, _ in arms:
            c = []
            for k in MET:
                xs = [R[(nm, s)][lg][k] for s in SEEDS]; dm = k in ("vg", "v03")
                c.append((f"{np.sum(xs):.0f}" if dm else f"{np.mean(xs):.4f}") + "<br>" + " / ".join(f"{x:.0f}" if dm else f"{x:.3f}" for x in xs))
            L.append(f"| {nm} | " + " | ".join(c) + " |")
        L.append("")
    g = lambda nm, k, lg: np.array([R[(nm, s)][lg][k] for s in SEEDS], float)  # noqa: E731
    kq = {}
    for moi in a.moi:
        dd = lambda k, lg: g(moi, k, lg) - g(a.ref, k, lg)  # noqa: E731
        d = lambda k, lg: float(dd(k, lg).mean())  # noqa: E731
        t = lambda k, lg: float(g(moi, k, lg).sum() - g(a.ref, k, lg).sum())  # noqa: E731
        sd = lambda k, lg: " / ".join(f"{x:+.3f}" for x in dd(k, lg))  # noqa: E731
        if a.cong == "vi1":
            khac = max(float(np.abs(dd(k, "en")).max()) for k in MET)
            ok = [("en không đổi", khac == 0, f"max|Δ| {khac:.4f}"),
                  ("**10g vi TB ≥ +0,015**", d("10g", "vi") >= 0.015, f"{d('10g', 'vi'):+.4f} (seed {sd('10g', 'vi')})"),
                  ("10g vi không seed nào giảm > 0,01", dd("10g", "vi").min() >= -0.01, sd("10g", "vi")),
                  ("7a vi TB giảm ≤ 0,005", d("7a", "vi") >= -0.005, f"{d('7a', 'vi'):+.4f}"),
                  ("11g vi TB giảm ≤ 0,005", d("11g", "vi") >= -0.005, f"{d('11g', 'vi'):+.4f}"),
                  ("7b vi TB giảm ≤ 0,01 (BRIEF)", d("7b", "vi") >= -0.01, f"{d('7b', 'vi'):+.4f}"),
                  ("vg vi (tổng 3 seed) ≤ +1", t("vg", "vi") <= 1, f"{t('vg', 'vi'):+.0f}"),
                  ("v03 vi (tổng 3 seed) ≤ +1", t("v03", "vi") <= 1, f"{t('v03', 'vi'):+.0f}")]
            chon = d("10g", "vi")
        else:
            khac = max(float(np.abs(dd(k, "vi")).max()) for k in MET)
            ok = [("vi không đổi", khac == 0, f"max|Δ| {khac:.4f}"),
                  ("**10g en TB không giảm**", d("10g", "en") >= 0, f"{d('10g', 'en'):+.4f} (seed {sd('10g', 'en')})"),
                  ("7a en TB giảm ≤ 0,005", d("7a", "en") >= -0.005, f"{d('7a', 'en'):+.4f}"),
                  ("11g en TB giảm ≤ 0,005", d("11g", "en") >= -0.005, f"{d('11g', 'en'):+.4f} (seed {sd('11g', 'en')})"),
                  ("7b en TB giảm ≤ 0,01 (BRIEF)", d("7b", "en") >= -0.01, f"{d('7b', 'en'):+.4f}"),
                  ("vg en (tổng 3 seed) ≤ +1", t("vg", "en") <= 1, f"{t('vg', 'en'):+.0f}"),
                  ("v03 en (tổng 3 seed) ≤ +1", t("v03", "en") <= 1, f"{t('v03', 'en'):+.0f}")]
            chon = d("10g", "en")
        qua = all(o for _, o, _ in ok); kq[moi] = {"qua": qua, "truot": [k for k, o, _ in ok if not o], "d10g": chon}
        L += [f"**Cổng natvi (đặt trước, BAO_vong_1118): {moi} − {a.ref}**", ""] + [f"- {k}: {v} {'✅' if o else '❌'}" for k, o, v in ok] + \
             ["", f"⇒ **{moi}: {'QUA' if qua else 'TRƯỢT'}**", ""]
    q = [m for m in a.moi if kq[m]["qua"]]                              # luat chon dat truoc: 10g TB cao hon, hoa -> ban dau danh sach (g 0,02)
    best = max(q, key=lambda m: (round(kq[m]["d10g"], 6), -a.moi.index(m))) if q else None
    L += [f"⇒ **Bản chọn (luật đặt trước: qua cổng, 10g TB cao hơn, hoà → {a.moi[0]}): {best or 'KHÔNG'}**", ""]
    s_ = "\n".join(L); print(s_)
    open(os.path.join(KHO, a.md), "w", encoding="utf-8").write(s_ + "\n")
    os.makedirs(CD, exist_ok=True); kq["chon"] = best
    json.dump(kq, open(os.path.join(CD, f"CONG_{a.tag}.json.tmp"), "w"), ensure_ascii=False); os.replace(os.path.join(CD, f"CONG_{a.tag}.json.tmp"), os.path.join(CD, f"CONG_{a.tag}.json"))


# ---------------------------------------------------------------- VIEC 3a: giai phau 11g en
def iou_tung(r: dict) -> list:
    """= do_dinh_vi.contrib1011 nhung tra tung thao tac ghep: [(chi so, max IoU voi dong cung loai, 0 neu khong giao)]."""
    from experts.P4 import do_dinh_vi as DV
    from v6.natural import req_check as RC
    rows = RC.live_rows(r); out = []
    for j, (e, typ) in enumerate(DV._edits03(r)):
        if typ != "ghep":
            continue
        ov = [RC.iou((x["start"], x["end"]), (e["start"], e["end"])) for x in DV._same(rows, typ)]
        out.append((j, max(ov) if ov and max(ov) > 0 else 0.0, float(e["end"]) - float(e["start"])))
    return out


def giai11(a) -> None:
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    from experts.P4.n1111.q02_req10_en import wx
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
    from v6.natural import req_check as RC
    F9.PHAN_VI, F.TACH_XOA = "higher", True                             # thuoc cuoi
    arms = {"A": "gt_p4_kh_fbgm3f3_{s}_ns005", "B": "gt_p4_ge_fbgme3f3_{s}_ns005"}
    L = ["# N1118 — giải phẫu 11g en: FBGM3_FTBE3 (A) vs FBGME3_FTBE3 (B)", "",
         "Thước cuối (higher + tách xoá, A2X @ 0,5 %, en = naten), mẫu số như req_check (bỏ tệp Constraint 04). Thao tác ghép en có dòng giao (IoU > 0) với dòng ghép:",
         "(i) cả A và B · (ii) chỉ B · (iii) chỉ A. 11g = TB IoU trên thao tác có giao. Luật kết luận đặt trước: phần Δ do nhóm (i) = n_i·(TB_B(i) − TB_A(i)) / n_B; "
         "nếu |phần (i)| ≥ 50 % |Δ| → lệch mép, ngược lại → chọn mẫu.", "",
         "| seed | 11g A → B (Δ) | n A / n B | (i) n · TB A → TB B | (ii) n · TB B | (iii) n · TB A | phần Δ do (i) | phần còn lại (chọn mẫu) | (ii) dài TB s · (i) dài TB s |", "|---" * 9 + "|"]
    tong = {"i": 0.0, "con": 0.0}
    for s in SEEDS:
        P = {}
        for k, pat in arms.items():
            b = pat.format(s=s); ctx = F9.Ctx9(b, b, "h2", F.NAT_SETS, drop_real_src=("vss",))
            ids = [i for i in ctx.ids if ctx.items[i]["set"] == "v6naten"]
            u = wx.giai_ma("A2X", KCD.Q2)
            try:
                R = {r["id"]: r for r in ctx.records(0.005, 0.005, 0.0025, 0.0)}
            finally:
                u()
            P[k] = {(i, j): (v, du) for i in ids if RC.constraint_reasons(R[i]) is None for j, v, du in iou_tung(R[i])}
            del ctx
        A, B = P["A"], P["B"]; ka = {k for k, v in A.items() if v[0] > 0}; kb = {k for k, v in B.items() if v[0] > 0}
        gi, gii, giii = ka & kb, kb - ka, ka - kb
        m = lambda X, ks: float(np.mean([X[k][0] for k in ks])) if ks else float("nan")  # noqa: E731
        a11, b11 = m(A, ka), m(B, kb); dlt = b11 - a11
        pi = len(gi) * (m(B, gi) - m(A, gi)) / max(len(kb), 1); con = dlt - pi; tong["i"] += pi; tong["con"] += con
        dl = lambda ks: float(np.mean([B.get(k, A.get(k))[1] for k in ks])) if ks else float("nan")  # noqa: E731
        L.append(f"| {s} | {a11:.4f} → {b11:.4f} ({dlt:+.4f}) | {len(ka)} / {len(kb)} | {len(gi)} · {m(A, gi):.4f} → {m(B, gi):.4f} | {len(gii)} · {m(B, gii):.4f} | "
                 f"{len(giii)} · {m(A, giii):.4f} | {pi:+.4f} | {con:+.4f} | {dl(gii):.2f} · {dl(gi):.2f} |")
        assert len(set(A)) == len(set(B)), "hai ban khac tap thao tac"
    kl = "lệch mép" if abs(tong["i"]) >= 0.5 * abs(tong["i"] + tong["con"]) else "chọn mẫu"
    L += ["", f"Tổng 3 seed: phần (i) {tong['i'] / 3:+.4f}, phần còn lại {tong['con'] / 3:+.4f} (TB / seed) ⇒ **nguyên nhân chính: {kl}**", ""]
    s_ = "\n".join(L); print(s_); open(os.path.join(KHO, a.md), "w", encoding="utf-8").write(s_ + "\n")
    json.dump({"ket_luan": kl, **tong}, open(os.path.join(CD, "GIAI11.json"), "w"), ensure_ascii=False)


# ---------------------------------------------------------------- VIEC 3c: cham day bg seed khac (GPU)
def day(a) -> None:
    sys.path.insert(0, K.TTD); import tt
    sys.path.insert(0, os.path.join(C.P4, "n1116", "ssl_ft")); import ssl_ft as SF
    tmp = os.path.join(CD, "tmp"); os.makedirs(tmp, exist_ok=True)
    for f in range(5):
        lk = os.path.join(tmp, f"m{a.tag}_f{f}.pt")
        if not os.path.lexists(lk):
            os.symlink(os.path.join(K.CDK, f"m{a.tag}_f{f}.pt"), lk)
    SF.CD = tmp
    for b in a.bo:
        ra = os.path.join(CD, f"day_bg_en{a.tag}_{b}.pkl")
        if os.path.exists(ra):
            print("da co", ra, flush=True); continue
        en = {i: {"wav": v[0], "fold": v[2]} for i, v in tt.tep_bo(b).items() if str(v[1].get("lang", ""))[:2] == "en"}
        if not en:
            print(f"{b}: khong co tep en -> bo qua", flush=True); continue
        SF.tap_day = lambda _a, en=en: en
        SF.day(argparse.Namespace(lim=a.lim, tag=a.tag, bo=b))
        if a.lim:
            print("smoke: khong doi ten", flush=True); continue
        os.replace(os.path.join(tmp, f"day_ft{a.tag}_{b}.pkl"), ra)


# ---------------------------------------------------------------- VIEC 3b + 3c: bo thuc te (bao_kv, che do san pham, nen vft4v)
BAN = {"FBGE_FTBE": ("bg", 0.1), "FBGE1_FTBE": ("bg_s1", 0.1), "FBGE2_FTBE": ("bg_s2", 0.1), "FBGEg002_FTBE": ("bg", 0.02), "FBGEg0_FTBE": ("bg", 0.0)}
O_ = GE.O_
VU_EN = GE.VU_EN


def tt_bang(a) -> None:
    sys.path.insert(0, os.path.join(C.P4, "n1116", "nen_cuc_bo")); import bao_kv as B
    import tt
    nat0, diem0 = B.nat, B.bo_diem
    t6 = GE.tab(); n = len(t6["id"]); items = C.items_nat()
    key = {(i, int(t)): k for k, (i, t) in enumerate(zip(t6["id"], t6["t"]))}
    W = {s: np.load(GE.BG[s])[:n] for s in SEEDS}; Hen = {BGT[s]: GE.hs_en(W[s], "vft4vh")[0] for s in SEEDS}
    pv = GE.hs_en(W["vft4v"], "vft4vh")[1]

    def nat_(ban):                                                       # natvi OOF cung che do: nen vft4v + bg seed k tren en, cong g, KHONG MEPD
        if ban not in BAN:
            return nat0(ban)
        tg, g = BAN[ban]; w = W[[s for s in SEEDS if BGT[s] == tg][0]]; H = Hen[tg]
        add = np.full(n, np.nan); ok = (pv > 2e-4) & ~np.isnan(w)
        for f in range(5):
            m = (t6["fold"] == f) & ok; add[m] = GE.LAM * S.zs(w[m], H[f])
        base = nat0("FBG_FTBE"); out = {}
        for i, sc in base.items():
            it = items.get(i); sc = sc.copy()
            if it is not None and it["meta"].get("lang") == "en" and it["set"] in C.NAT and it["cfg"] == "goc":
                c0 = sc[:, 0].copy(); D = S.P.dinh(c0); A = np.full(len(D), np.nan)
                for j, t in enumerate(D):
                    k = next((key[(i, int(t) + d)] for d in (0, 1, -1, 2, -2) if (i, int(t) + d) in key), None)
                    if k is not None:
                        A[j] = add[k]
                sc[:, 0] = S.gop(c0, D, A, g)
            out[i] = sc
        return out

    def bo_diem(ban, bo):
        if ban not in BAN:
            return diem0(ban, bo)
        tg, g = BAN[ban]; P, R, tb = diem0("FBG_FTBE", bo), tt.gop_bo(bo), tt.tep_bo(bo)
        pe = os.path.join(GE.CD, f"day_bg_en_{bo}.pkl") if tg == "bg" else os.path.join(CD, f"day_bg_en_{tg}_{bo}.pkl")
        E = pickle.load(open(pe, "rb")) if os.path.exists(pe) else {}; thieu = 0
        for i in P:
            if str(tb[i][1].get("lang", ""))[:2] != "en":
                continue
            if i not in E:
                thieu += 1; continue
            r = np.asarray(R[i]["P"], np.float32); wd = np.asarray(E[i], np.float32); c0 = r[:, 0].copy(); D = S.P.dinh(c0)
            c = S.gop(c0, D, GE.LAM * S.zs(np.array([wd[min(int(t), len(wd) - 1)] for t in D], np.float64), Hen[tg][tb[i][2]]), g)
            m = min(len(c), len(P[i])); P[i][:m, 0] = c[:m]
        if thieu:
            print(f"  CANH BAO {ban} {bo}: thieu diem day bg en {thieu} tep -> giu cot 0 TR3", flush=True)
        return P
    B.nat, B.bo_diem = nat_, bo_diem
    md = os.path.join(KHO, a.md); bans = ["FBG_FTBE", *a.ban]
    sys.argv = ["bao_kv.py", "--ban", *bans, "--md", md, "--bo", *a.bo]
    B.main()
    rows = {}
    for ln in open(md, encoding="utf-8"):
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c) == 11 and c[1] in bans:
            rows[(c[0], c[1])] = [tuple(map(int, m.groups())) if (m := re.match(r"(\d+)/(\d+)=", x)) else None for x in c[3:]]
    json.dump({f"{k[0]}|{k[1]}": v for k, v in rows.items()}, open(os.path.join(CD, f"tt_rows{a.tag}.json"), "w"))
    L = []
    for ban in a.cong:                                                   # cong 3b (dat truoc): so FBGE_FTBE (= FBGME3 phia en trong harness)
        ref = "FBGE_FTBE"; tut = []
        for (bo, b_), v in rows.items():
            if b_ != ban or (bo, ref) not in rows:
                continue
            r0 = rows[(bo, ref)]
            for j, nm in enumerate(O_):
                if v[j] is None or r0[j] is None or not v[j][1] or not r0[j][1]:
                    continue
                d = v[j][0] / v[j][1] - r0[j][0] / r0[j][1]; dk = v[j][0] - r0[j][0]
                if ("vu oan" in nm and d > 0.02 and dk > 1) or ("vu oan" not in nm and d < -0.02 and dk < -1):
                    tut.append(f"{bo} {nm}: {r0[j][0]}/{r0[j][1]} → {v[j][0]}/{v[j][1]}")
        cl = [(rows[("p4_catlang_B", b)][4], rows[("p4_catlang_B", b)][5]) for b in (ref, ban)]
        rt = [(x[0] + y[0]) / (x[1] + y[1]) for x, y in cl]; dcl = rt[1] - rt[0]
        vu = [sum(rows[(b0, b)][7][0] for b0 in VU_EN if (b0, b) in rows and rows[(b0, b)][7]) for b in (ref, ban)]
        ok = [("catlang_B en thay + chèn tăng ≥ +5 điểm %", dcl >= 0.05, f"{cl[0][0][0] + cl[0][1][0]}/{cl[0][0][1] + cl[0][1][1]} → {cl[1][0][0] + cl[1][1][0]}/{cl[1][0][1] + cl[1][1][1]} ({dcl:+.1%})"),
              ("không ô nào tụt > 2 điểm % và > 1 tệp (vu oan: tăng)", not tut, f"{len(tut)} ô" + "".join(f"\n  - {x}" for x in tut)),
              ("vu oan en tệp thật ngoài (ICSI + cven + tệp dài en) tăng ≤ 1 tệp", vu[1] - vu[0] <= 1, f"{vu[0]} → {vu[1]}")]
        qua = all(o for _, o, _ in ok)
        L += ["", f"**Cổng thực tế 3b (đặt trước): {ban} − {ref}** (nền vft4v, LoRA bg seed 0, chế độ sản phẩm, harness bao_kv, không MEPD)", ""] + \
             [f"- {k}: {v} {'✅' if o else '❌'}" for k, o, v in ok] + ["", f"⇒ **{ban} thực tế: {'QUA' if qua else 'TRƯỢT'}**", ""]
        json.dump({"qua": qua, "tut": tut, "catlang": dcl, "vu": vu}, open(os.path.join(CD, f"CONG_tt_{ban}.json"), "w"), ensure_ascii=False)
    if L:
        open(md, "a", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["gvi", "gen", "bang", "giai11", "day", "tt"])
    ap.add_argument("--g", type=float, default=0.1); ap.add_argument("--ra", default=""); ap.add_argument("--s", nargs="+", default=list(SEEDS))
    ap.add_argument("--arms", nargs="+"); ap.add_argument("--moi", nargs="+"); ap.add_argument("--ref"); ap.add_argument("--cong", nargs="*", default=[])
    ap.add_argument("--md"); ap.add_argument("--tieu_de", default="N1118 vong_1118"); ap.add_argument("--tag", default="")
    ap.add_argument("--bo", nargs="+", default=[]); ap.add_argument("--ban", nargs="+", default=[]); ap.add_argument("--lim", type=int, default=0)
    a = ap.parse_args(); os.makedirs(CD, exist_ok=True)
    if a.cmd == "bang":
        a.cong = a.cong[0]
    {"gvi": gvi, "gen": gen, "bang": bang, "giai11": giai11, "day": day, "tt": tt_bang}[a.cmd](a)
