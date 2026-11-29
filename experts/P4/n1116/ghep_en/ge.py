# -*- coding: utf-8 -*-
"""ghep_en (lanes/P4/moi_1116/BAO_ghep_en.md): them thanh vien LoRA ben w2v-BERT 'bg' (3 seed co san, KHONG hoc lai) vao COT 0 EN.
Cach = KBE (ghep_khac/kb.py en) voi bg thay Zipformer: tren cot 0 en da co W, tai dinh dinh(W): p = sigma(lg W[t] + 0,5 z(bg)),
z = sv_en (p99 - trung vi lg nen <s>h) * (bg - trung vi) / (p99 - trung vi), hang so theo fold tren ung vien tep THAT en fold khac
(bang h32_bag3, ok = p nen > 2e-4 & bg co), cong W[t] >= 0,1, khop bang +-1/+-2 khung (nhu thanh_vien.gop / kb.en). vi KHONG doi.
  nat                      : fbg3_<s> (cot 0 vi = FBG seed s) -> fbge3_<s> (en doi) -> MEPD (kh.mep) -> fbgme3_<s>; kiem vi trung fbgm3_<s>
  bang --md M              : thuoc cuoi (cache tc.py) FBGM3_FTBE3 vs FBGME3_FTBE3 + cong natvi (BAO §0) -> M, cache/CONG_nat.json
  day --bo B ..            : (GPU) cham DAY bg seed 0 tren tep EN cua bo thuc te -> cache/day_bg_en_<B>.pkl
  tt --md M --bo B ..      : harness thuc_te: FTBE / FBG_FTBE (= ket_hop) / FBGE_FTBE (+ bg en) + cong thuc te -> M, cache/CONG_tt.json"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import sys

import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "h6i8_v1"))
sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1116", "ket_hop"))
import kh as K  # noqa: E402  (ket_hop: chi import ham, khong sua)
import score as S  # noqa: E402
from experts.P4 import common as C  # noqa: E402

CD = os.path.join(C.P4, "cache", "n1118_ghep_en")
SEEDS = K.SEEDS
BG = {"vft4v": os.path.join(K.FBCD, "oof_ft_bg.npy"), "vft4vs1": os.path.join(K.CDK, "oof_ft_bg_s1.npy"), "vft4vs2": os.path.join(K.CDK, "oof_ft_bg_s2.npy")}
LAM = 0.5
oof = K.oof


def tab():
    return pickle.load(open(os.path.join(K.M01, "ung.pkl"), "rb"))


def hs_en(w: np.ndarray, nen: str) -> dict:
    """{fold 0-5: [sv_en, trung vi bg, p99 bg]} tren ung vien tep that EN fold khac (nhu kb.hang_so 'sv_en' / 'zf_en')."""
    t6 = tab(); n = len(t6["id"]); w = w[:n]
    vh = oof(nen); pv = np.array([float(vh[i][t, 0]) if (i in vh and t < len(vh[i])) else np.nan for i, t in zip(t6["id"], t6["t"])])
    lv = S.P.lg_x(pv); en = ~t6["vi"] & t6["real"] & (pv > 2e-4) & ~np.isnan(w)
    out = {}
    for f in range(6):
        r = en & (t6["fold"] != f)
        out[f] = [float(np.percentile(lv[r], 99) - np.median(lv[r])), float(np.median(w[r])), float(np.percentile(w[r], 99))]
    return out, pv


# ---------------------------------------------------------------- 1. OOF natvi
def nat(a) -> None:
    t6 = tab(); n = len(t6["id"]); items = C.items_nat()
    key = {(i, int(t)): k for k, (i, t) in enumerate(zip(t6["id"], t6["t"]))}
    for s in a.s:
        w = np.load(BG[s])[:n]; H, pv = hs_en(w, f"{s}h")
        add = np.full(n, np.nan); ok = (pv > 2e-4) & ~np.isnan(w)
        for f in range(5):
            m = (t6["fold"] == f) & ok; add[m] = LAM * S.zs(w[m], H[f])
        v, ref = oof(f"fbg3_{s}"), oof(f"h32tr3_{s}"); out = {}; dem = dict(thay=0, cong_bo=0, thieu=0, tep=0); dref = 0.0
        for i, sc in v.items():
            it = items.get(i); sc = np.asarray(sc, np.float32).copy()
            if it is not None and it["meta"].get("lang") == "en" and it["set"] in C.NAT and it["cfg"] == "goc":
                c0 = sc[:, 0].copy(); dref = max(dref, float(np.abs(c0 - np.asarray(ref[i], np.float32)[:len(c0), 0]).max()))
                D = S.P.dinh(c0); A = np.full(len(D), np.nan); dem["tep"] += 1
                for j, t in enumerate(D):
                    k = next((key[(i, int(t) + d)] for d in (0, 1, -1, 2, -2) if (i, int(t) + d) in key), None)
                    if k is None or np.isnan(add[k]):
                        dem["thieu"] += 1; continue
                    dem["cong_bo" if c0[t] < S.G_CONG else "thay"] += 1; A[j] = add[k]
                sc[:, 0] = S.gop(c0, D, A, S.G_CONG)
            out[i] = sc
        assert dref < 1e-3, f"fbg3_{s} cot 0 en khac h32tr3_{s}: {dref}"
        print(f"nat {s}: bg {os.path.basename(BG[s])}, hang so fold 0 {np.round(H[0], 3).tolist()}, {dem}; fbg3 en == h32tr3 en (max|Δ| {dref:.1e}) -> {C.save_oof(f'fbge3_{s}', out)}", flush=True)
    K.mep(argparse.Namespace(s=a.s, vao="fbge3", ra="fbgme3", kiem=False))
    for s in a.s:                                                       # vi (va moi tep khong phai en natvi goc) phai TRUNG fbgm3
        x, y = oof(f"fbgme3_{s}"), oof(f"fbgm3_{s}"); d, de, ne = 0.0, 0.0, 0
        for i in y:
            it = items.get(i); dd = float(np.abs(np.asarray(x[i], np.float32) - np.asarray(y[i], np.float32)).max())
            if it is not None and it["meta"].get("lang") == "en" and it["set"] in C.NAT and it["cfg"] == "goc":
                de = max(de, dd); ne += dd > 0
            else:
                d = max(d, dd)
        print(f"kiem {s}: ngoai en max|Δ| vs fbgm3 {d:.1e}; en {ne} tep doi, max|Δ| {de:.3f}", flush=True)
        assert d == 0.0 and set(x) == set(y)


def x(a) -> None:
    """bien the (b), chon SAU khi xem so: tep en (meta lang en) = fbge3_<s> (KHONG MEPD), moi tep khac = fbgm3_<s> -> fbgme3x_<s>."""
    items = C.items_nat()
    for s in a.s:
        e, m = oof(f"fbge3_{s}"), oof(f"fbgm3_{s}"); assert set(e) == set(m)
        isen = lambda i: (it := items.get(i)) is not None and it["meta"].get("lang") == "en"  # noqa: E731
        out = {i: (e[i] if isen(i) else m[i]) for i in m}; n = sum(map(isen, m))
        print(f"x {s}: {n} tep en tu fbge3, {len(m) - n} tep khac tu fbgm3 -> {C.save_oof(f'fbgme3x_{s}', out)}", flush=True)


# ---------------------------------------------------------------- 1b. bang thuoc cuoi + cong natvi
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
    d = lambda k: float((g(a.moi, k, "en") - g(a.ref, k, "en")).mean())  # noqa: E731
    t = lambda k: float(g(a.moi, k, "en").sum() - g(a.ref, k, "en").sum())  # noqa: E731
    vi_dv = max(float(np.abs(g(a.moi, k, "vi") - g(a.ref, k, "vi")).max()) for k in MET)
    ok = [("vi không đổi (mọi chỉ số, mọi seed)", vi_dv == 0, f"max|Δ| {vi_dv:.4f}"),
          ("7a en TB giảm ≤ 0,005", d("7a") >= -0.005, f"{d('7a'):+.4f}"),
          ("10g en TB giảm ≤ 0,005", d("10g") >= -0.005, f"{d('10g'):+.4f}"),
          ("11g en TB giảm ≤ 0,005", d("11g") >= -0.005, f"{d('11g'):+.4f}"),
          ("7b en TB giảm ≤ 0,01", d("7b") >= -0.01, f"{d('7b'):+.4f}"),
          ("vg en (tổng 3 seed) ≤ +1", t("vg") <= 1, f"{t('vg'):+.0f}"),
          ("v03 en (tổng 3 seed) ≤ +1", t("v03") <= 1, f"{t('v03'):+.0f}"),
          ("**cải thiện: 7a en ≥ +0,01 HOẶC 10g en ≥ +0,02**", d("7a") >= 0.01 or d("10g") >= 0.02,
           f"7a {d('7a'):+.4f} (seed {' / '.join(f'{x:+.3f}' for x in g(a.moi, '7a', 'en') - g(a.ref, '7a', 'en'))}), "
           f"10g {d('10g'):+.4f} (seed {' / '.join(f'{x:+.3f}' for x in g(a.moi, '10g', 'en') - g(a.ref, '10g', 'en'))})")]
    qua = all(o for _, o, _ in ok)
    L += [f"**Cổng natvi (đặt trước, BAO_ghep_en §0): {a.moi} − {a.ref}**", ""] + [f"- {k}: {v} {'✅' if o else '❌'}" for k, o, v in ok] + ["", f"⇒ **natvi: {'QUA' if qua else 'TRƯỢT'}**", ""]
    s = "\n".join(L); print(s)
    open(os.path.join(KHO, a.md), "w", encoding="utf-8").write(s + "\n")
    os.makedirs(CD, exist_ok=True)
    json.dump({"qua": qua, "truot": [k for k, o, _ in ok if not o]}, open(os.path.join(CD, f"CONG_nat{a.tag}.json"), "w"), ensure_ascii=False)


# ---------------------------------------------------------------- 2. cham day bg (seed 0) tren tep EN bo thuc te
def day(a) -> None:
    sys.path.insert(0, K.TTD); import tt
    sys.path.insert(0, os.path.join(C.P4, "n1116", "ssl_ft")); import ssl_ft as SF
    tmp = os.path.join(CD, "tmp"); os.makedirs(tmp, exist_ok=True)
    for f in range(5):
        lk = os.path.join(tmp, f"m_bg_f{f}.pt")
        if not os.path.lexists(lk):
            os.symlink(os.path.join(K.FBCD, f"m_bg_f{f}.pt"), lk)
    SF.CD = tmp
    for b in a.bo:
        ra = os.path.join(CD, f"day_bg_en_{b}.pkl")
        if os.path.exists(ra):
            print("da co", ra, flush=True); continue
        en = {i: {"wav": v[0], "fold": v[2]} for i, v in tt.tep_bo(b).items() if str(v[1].get("lang", ""))[:2] == "en"}
        if not en:
            print(f"{b}: khong co tep en -> bo qua", flush=True); continue
        SF.tap_day = lambda _a, en=en: en
        SF.day(argparse.Namespace(lim=a.lim, tag="_bg", bo=b))
        if a.lim:
            print("smoke: khong doi ten", flush=True); continue
        os.replace(os.path.join(tmp, f"day_ft_bg_{b}.pkl"), ra)


# ---------------------------------------------------------------- 3. harness thuc te + cong
O_ = ("vi thay", "vi chen", "vi xoa", "vi vu oan", "en thay", "en chen", "en xoa", "en vu oan")
VU_EN = ("p4_that_ngoai_icsi", "p4_that_ngoai_cven", "p4_tepdai_dev_en")


def tt_bang(a) -> None:
    sys.path.insert(0, K.TTD); import bao as B
    import tt
    nat0, diem0 = B.nat, B.bo_diem
    t6 = tab(); n = len(t6["id"]); w0 = np.load(BG["vft4v"])[:n]
    Hvi = K.hang_so(w0); Hen, _ = hs_en(w0, "vft4vh")

    def nat_(ban):
        if ban not in ("FBG_FTBE", "FBGE_FTBE"):
            return nat0(ban)
        g, x = oof("fbg_vft4v" if ban == "FBG_FTBE" else "fbge3_vft4v"), oof("h6ftbe_vft4v"); out = {}
        for i in g:
            p, q = np.asarray(g[i], np.float32)[:, 0], np.asarray(x[i], np.float32)[:, 1]; m = min(len(p), len(q)); out[i] = np.c_[p[:m], q[:m]]
        return out

    def bo_diem(ban, bo):                                                # FBG_FTBE = chep kh.tt_bang; FBGE_FTBE = FBG_FTBE + bg tren cot 0 en (KBE)
        if ban not in ("FBG_FTBE", "FBGE_FTBE"):
            return diem0(ban, bo)
        P, R, tb = diem0("FTBE", bo), tt.gop_bo(bo), tt.tep_bo(bo)
        pw = os.path.join(K.CDK, f"day_ft_bg_{bo}.pkl"); W = pickle.load(open(pw, "rb")) if os.path.exists(pw) else {}
        pe = os.path.join(CD, f"day_bg_en_{bo}.pkl"); E = pickle.load(open(pe, "rb")) if os.path.exists(pe) else {}
        thieu = [0, 0]
        for i in P:
            lang = str(tb[i][1].get("lang", ""))[:2]; r = np.asarray(R[i]["P"], np.float32)
            if lang == "vi":
                if i not in W:
                    thieu[0] += 1; continue
                wd = np.asarray(W[i], np.float32)
                c = K.cot0_moi(r[:, 2], r[:, 0], lambda D, wd=wd: np.array([wd[min(int(t), len(wd) - 1)] for t in D], np.float64), Hvi[tb[i][2]])
            elif lang == "en" and ban == "FBGE_FTBE":
                if i not in E:
                    thieu[1] += 1; continue
                wd = np.asarray(E[i], np.float32); c0 = r[:, 0].copy(); D = S.P.dinh(c0)
                c = S.gop(c0, D, LAM * S.zs(np.array([wd[min(int(t), len(wd) - 1)] for t in D], np.float64), Hen[tb[i][2]]), S.G_CONG)
            else:
                continue
            m = min(len(c), len(P[i])); P[i][:m, 0] = c[:m]
        if any(thieu):
            print(f"  CANH BAO {ban} {bo}: thieu diem day bg vi {thieu[0]}, en {thieu[1]} tep -> giu cot 0 TR3", flush=True)
        return P
    B.nat, B.bo_diem = nat_, bo_diem
    md = os.path.join(KHO, a.md)
    sys.argv = ["bao.py", "--ban", "FTBE", "FBG_FTBE", "FBGE_FTBE", "--md", md, "--bo", *a.bo]
    B.main()
    rows = {}
    for ln in open(md, encoding="utf-8"):
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c) == 11 and c[1] in ("FBG_FTBE", "FBGE_FTBE"):
            rows[(c[0], c[1])] = [tuple(map(int, m.groups())) if (m := re.match(r"(\d+)/(\d+)=", x)) else None for x in c[3:]]
    tut = []
    for (bo, ban), v in rows.items():
        if ban != "FBGE_FTBE" or (bo, "FBG_FTBE") not in rows:
            continue
        r0 = rows[(bo, "FBG_FTBE")]
        for j, nm in enumerate(O_):
            if v[j] is None or r0[j] is None or not v[j][1] or not r0[j][1]:
                continue
            d = v[j][0] / v[j][1] - r0[j][0] / r0[j][1]; dk = v[j][0] - r0[j][0]
            if ("vu oan" in nm and d > 0.02 and dk > 1) or ("vu oan" not in nm and d < -0.02 and dk < -1):
                tut.append(f"{bo} {nm}: {r0[j][0]}/{r0[j][1]} → {v[j][0]}/{v[j][1]}")
    cl = [(rows[("p4_catlang_B", b)][4], rows[("p4_catlang_B", b)][5]) for b in ("FBG_FTBE", "FBGE_FTBE")]
    rt = [(x[0] + y[0]) / (x[1] + y[1]) for x, y in cl]; dcl = rt[1] - rt[0]
    vu = [(sum(rows[(b0, b)][7][0] for b0 in VU_EN if (b0, b) in rows and rows[(b0, b)][7])) for b in ("FBG_FTBE", "FBGE_FTBE")]
    ok = [(f"catlang_B en thay + chèn tăng ≥ +10 điểm %", dcl >= 0.10, f"{cl[0][0][0] + cl[0][1][0]}/{cl[0][0][1] + cl[0][1][1]} → {cl[1][0][0] + cl[1][1][0]}/{cl[1][0][1] + cl[1][1][1]} ({dcl:+.1%})"),
          ("không ô nào tụt > 2 điểm % và > 1 tệp (vu oan: tăng)", not tut, f"{len(tut)} ô" + "".join(f"\n  - {x}" for x in tut)),
          ("vu oan en tệp thật ngoài (ICSI + cven + tệp dài en) tăng ≤ 1 tệp", vu[1] - vu[0] <= 1, f"{vu[0]} → {vu[1]}")]
    qua = all(o for _, o, _ in ok)
    L = ["", "**Cổng thực tế (đặt trước, BAO_ghep_en §0): FBGE_FTBE − FBG_FTBE** (seed vft4v, chế độ sản phẩm, ngưỡng tệp thật gốc fold khác 0,5 %/kênh)", ""] + \
        [f"- {k}: {v} {'✅' if o else '❌'}" for k, o, v in ok] + ["", f"⇒ **thực tế: {'QUA' if qua else 'TRƯỢT'}**", ""]
    open(md, "a", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
    json.dump({"qua": qua, "tut": tut, "catlang": dcl, "vu": vu}, open(os.path.join(CD, "CONG_tt.json"), "w"), ensure_ascii=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["nat", "x", "bang", "day", "tt"])
    ap.add_argument("--s", nargs="+", default=list(SEEDS)); ap.add_argument("--arms", nargs="+"); ap.add_argument("--moi"); ap.add_argument("--ref")
    ap.add_argument("--md"); ap.add_argument("--tieu_de", default="N1118 GHÉP EN — bg vào cột 0 en (FBGME3_FTBE3)"); ap.add_argument("--bo", nargs="+", default=[])
    ap.add_argument("--lim", type=int, default=0); ap.add_argument("--tag", default="")
    a = ap.parse_args(); os.makedirs(CD, exist_ok=True)
    {"nat": nat, "x": x, "bang": bang, "day": day, "tt": tt_bang}[a.cmd](a)
