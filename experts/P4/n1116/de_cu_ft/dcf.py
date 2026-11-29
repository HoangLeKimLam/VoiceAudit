# -*- coding: utf-8 -*-
"""de_cu_ft (lanes/P4/moi_1116/BAO_de_cu_ft.md): cot xoa moi = luat HOAC don dieu giua cot 1 FTBE3 (H6 + ft tai ung vien) va diem DAY LoRA FTBE.
Sua 2 loi cua DCDQ (de_cu_day §7.4): (1) anh xa phan vi lam trong mien LOGIT, ngoai suy duoi doc 1 (khong kep ve max fold hoc);
(2) cot 1 lay ban FLOAT (chay lai h6ft.py, bat save_oof) roi nen don dieu p > 0,5: sigma(logit / K_NEN) truoc khi ghi fp16 -> duoi khong bao hoa.
  g_(lang, f): Q-Q max logit diem day -> max logit cot 1 tren tep THAT goc (vi bo VSS) fold != f, khong nhan.
  dang o : L = max(L_c1, g(D)) moi khung                        (chinh, khai truoc)
  dang k : nhu o nhung chi o khung cach moi dinh cot 1 >= 0,02 hon 15 khung (+-0,3 s)   (phu, khai truoc)
  dang n : chi nen (doi chung tach tac dung cua nen fp16; khong phai ung vien)
  day --seed S         : (GPU) cham day LoRA seed S tren tep goc natvi / naten CHUA co diem -> cache/day_s<S>.pkl
  c1                   : (CPU) cot 1 float FTBE3 ca 3 nen (kiem fp16 == h6ftbe3) -> cache/c1_<s>.pkl
  nat --dang o k n --sd 0|3 : oof/dcf<dang><sd>_<s>.pkl + kiem phu / kiem duoi fp16 -> cache/kiem_<sd>.md
  bang --sd 0|3 --md M : thuoc cuoi + cong natvi -> M, cache/CONG_<sd>.json
  tt --dang o --md M --bo ... : bo thuc te (bao_kv / v18 FBGE_FTBE, nen vft4v, day seed 0) + cong -> M, cache/CONG_tt.json
  selftest"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import sys

import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, KHO)
for p in ("ssl_ft", "nen_cuc_bo", "vong_1118", "thuc_te"):
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1116", p))
from experts.P4 import common as C  # noqa: E402

CD = os.path.join(C.P4, "cache", "n1118_de_cu_ft")
FTCD = os.path.join(C.P4, "cache", "n1116_ssl_ft")
SEEDS = ("vft4v", "vft4vs1", "vft4vs2")
FTAG = {"vft4v": "", "vft4vs1": "_s1", "vft4vs2": "_s2"}
K_NEN, KC, SAN = 3.0, 15, 0.02          # nen p > 0,5; +-15 khung = +-0,3 s; san dinh ung vien
REF = "FBGME3_FTBE3=gt_p4_ge_fbgme3f3_{s}_ns005"


def lgt(p):
    p = np.clip(np.asarray(p, np.float64), 1e-7, 1 - 1e-7); return np.log(p / (1 - p))


def nen(L):
    L = np.asarray(L, np.float64); return 1 / (1 + np.exp(-np.where(L > 0, L / K_NEN, L)))


def gmap(x, xs, ys):
    """Q-Q tuyen tung khuc trong mien logit; ngoai [xs0, xs-1] ngoai suy doc 1 (KHONG kep)."""
    y = np.interp(x, xs, ys)
    return np.where(x > xs[-1], ys[-1] + x - xs[-1], np.where(x < xs[0], ys[0] + x - xs[0], y))


def gan_ung(c1):
    c = np.asarray(c1, np.float32); l = np.r_[-1, c[:-1]]; r = np.r_[c[1:], -1]
    ind = ((c >= SAN) & (c >= l) & (c >= r)).astype(float)
    return np.convolve(ind, np.ones(2 * KC + 1), "same") > 0


def cot(c1, d, mp, dang):
    """c1: cot 1 (xac suat, float) mot tep; d: diem day (logit theo khung) | None; mp = (xs, ys). Tra xac suat float64 (da nen)."""
    c1 = np.asarray(c1, np.float64); p = c1.copy(); hi = c1 > 0.5; p[hi] = nen(lgt(c1[hi]))
    if dang == "n" or d is None:
        return p
    m = min(len(c1), len(d)); g = gmap(np.asarray(d[:m], np.float64), *mp); w = g > lgt(c1[:m])
    if dang == "k":
        w &= ~gan_ung(c1)[:m]
    q = p[:m]; q[w] = nen(g[w])
    return p


def tham_chieu(items, dd):
    """tep THAT goc natvi / naten co diem day; vi bo VSS -> {id: (lang, fold)}."""
    return {i: (v["meta"]["lang"], v["fold"]) for i, v in items.items() if v["set"] in C.NAT and v["cfg"] == "goc" and v["real"] and i in dd
            and v["meta"].get("lang") in ("vi", "en") and not (v["meta"]["lang"] == "vi" and v["meta"].get("source") == "vss")}


def hoc_map(c1, dd, ref):
    """{(lang, f): (xs, ys)} — max logit diem day vs max logit cot 1 tren tep that fold != f (khong nhan)."""
    mc = {i: float(lgt(np.max(c1[i]))) for i in ref}; md = {i: float(np.max(np.asarray(dd[i], np.float32))) for i in ref}
    out = {}
    for lg in ("vi", "en"):
        for f in range(5):
            r = [i for i, (l, ff) in ref.items() if l == lg and ff != f]
            out[(lg, f)] = (np.sort([md[i] for i in r]), np.sort([mc[i] for i in r]))
    return out


# ---------------------------------------------------------------- nap
def nap_day(sd: int) -> dict:
    """seed 0: day_ft.pkl cua ssl_ft (tep that + co moc xoa) + phan bu cua minh; seed 1 / 2: tron bo cua minh."""
    d = {}
    if sd == 0:
        d.update(pickle.load(open(os.path.join(FTCD, "day_ft.pkl"), "rb")))
    p = os.path.join(CD, f"day_s{sd}.pkl")
    if os.path.exists(p):
        d.update(pickle.load(open(p, "rb")))
    return d


def nap_c1(s: str) -> dict:
    return pickle.load(open(os.path.join(CD, f"c1_{s}.pkl"), "rb"))


# ---------------------------------------------------------------- GPU: cham day phan con thieu
def day(a) -> None:
    import ssl_ft as SF
    tag = f"_s{a.seed}" if a.seed else ""; tmp = os.path.join(CD, "tmp"); os.makedirs(tmp, exist_ok=True)
    for f in range(5):
        lk = os.path.join(tmp, f"m{tag}_f{f}.pt")
        if not os.path.lexists(lk):
            os.symlink(os.path.join(FTCD, f"m{tag}_f{f}.pt"), lk)
    co = pickle.load(open(os.path.join(FTCD, "day_ft.pkl"), "rb")) if a.seed == 0 else {}
    items = C.items_nat()
    ids = {i: {"wav": v["wav"], "fold": v["fold"]} for i, v in items.items() if v["set"] in C.NAT and v["cfg"] == "goc" and v.get("wav")
           and v["meta"].get("lang") in ("vi", "en") and i not in co}
    print(f"day seed {a.seed}: {len(ids)} tep can cham (da co {len(co)})", flush=True)
    SF.CD = tmp; SF.tap_day = lambda _a: ids
    SF.day(argparse.Namespace(lim=a.lim, tag=tag, bo=""))
    if a.lim:
        print("smoke: khong doi ten", flush=True); return
    os.replace(os.path.join(tmp, f"day_ft{tag}.pkl"), os.path.join(CD, f"day_s{a.seed}.pkl"))


# ---------------------------------------------------------------- cot 1 float
def c1(a) -> None:
    import h6ft as H
    for s in a.s:
        cap = {}; old = C.save_oof
        C.save_oof = lambda arm, out: (cap.update(out), "(bat, khong ghi)")[1]
        os.environ["FT_TAG"] = FTAG[s]
        sys.argv = ["h6ft", "--vi", "a2z,x1x,x1g,ft", "--en", "--enm", "ft", "--ra", "h6ftbe3", "--seeds", s]
        try:
            H.main()
        finally:
            C.save_oof = old
        ref = pickle.load(open(os.path.join(C.OOF_DIR, f"h6ftbe3_{s}.pkl"), "rb"))
        lech = sum(not np.array_equal(np.asarray(cap[i], np.float32)[:, 1].astype(np.float16), np.asarray(ref[i])[:, 1]) for i in ref)
        assert set(cap) == set(ref) and lech == 0, f"{s}: cot 1 float khong tai lap h6ftbe3 ({lech} tep lech)"
        out = {i: np.asarray(v, np.float32)[:, 1].copy() for i, v in cap.items()}
        p = os.path.join(CD, f"c1_{s}.pkl"); pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
        print(f"c1 {s}: {len(out)} tep, fp16 == h6ftbe3 ({lech} tep lech) -> {p}", flush=True)


# ---------------------------------------------------------------- nat
def kiem_duoi(cols: dict, ref: dict, ten: str) -> list:
    """label-free: tau = phan vi 0,995 'higher' max tep that fold khac (nhu Ctx9.th, fp16); dem tep that fold f co max >= tau_f."""
    L = []
    for lg in ("vi", "en"):
        mx = {i: float(np.max(cols[i].astype(np.float16))) for i, (l, _) in ref.items() if l == lg}
        n_ge, taus = 0, []
        for f in range(5):
            tr = [mx[i] for i, (l, ff) in ref.items() if l == lg and ff != f]; t = float(np.quantile(tr, 0.995, method="higher")); taus.append(t)
            n_ge += sum(mx[i] >= t for i, (l, ff) in ref.items() if l == lg and ff == f)
        top = np.sort(list(mx.values()))[-10:]
        L.append(f"| {ten} | {lg} | {len(mx)} | {' / '.join(f'{t:.5f}' for t in taus)} | {n_ge} ({n_ge / len(mx):.2%}) | {int(np.sum(np.array(list(mx.values())) >= 0.99951))} | {len(set(top.tolist()))} / 10 |")
    return L


def nat(a) -> None:
    items = C.items_nat(); dd = nap_day(a.sd); goc = [i for i, v in items.items() if v["set"] in C.NAT and v["cfg"] == "goc"]
    ref = tham_chieu(items, dd)
    phu = {}
    for st in ("v6natvi", "v6naten"):
        g = [i for i in goc if items[i]["set"] == st]
        phu[st] = (sum(i in dd for i in g), len(g), sum(items[i]["real"] for i in g if i in dd), sum(items[i]["real"] for i in g))
    K = ["", f"## Kiem phu + kiem duoi (diem day seed {a.sd}{' (ghep seed nen)' if a.sd == 3 else ''}; label-free)", "",
         "| bo | tep goc co diem day | tep that co diem day |", "|---|---|---|"] + [f"| {st} | {x[0]} / {x[1]} | {x[2]} / {x[3]} |" for st, x in phu.items()]
    K += ["", f"Tep that tham chieu anh xa (vi bo VSS): vi {sum(l == 'vi' for l, _ in ref.values())}, en {sum(l == 'en' for l, _ in ref.values())}.", "",
          "| cot | lang | tep that | tau fp16 fold 0-4 | tep that max >= tau (fold minh) | max >= 0,99951 (dinh fp16) | gia tri khac nhau trong top 10 |", "|---|---|---|---|---|---|---|"]
    for s in SEEDS:
        if a.sd == 3:
            dd = nap_day(SEEDS.index(s)); ref = tham_chieu(items, dd)
        X = nap_c1(s); mp = hoc_map(X, dd, ref)
        K += kiem_duoi({i: X[i] for i in ref}, ref, f"FTBE3 {s} (goc)")
        for dang in a.dang:
            out, thang = {}, 0
            for i, c in X.items():
                v = items.get(i); lg, f = (v["meta"].get("lang"), v["fold"]) if v else (None, 0)
                d = dd.get(i) if lg in ("vi", "en") else None
                q = cot(c, None if d is None else np.asarray(d, np.float32), mp.get((lg, f)), dang)
                if i in ref and d is not None and dang != "n":
                    thang += bool(np.max(q) > np.max(cot(c, None, None, "n")))
                out[i] = np.c_[np.zeros(len(q), np.float32), q.astype(np.float32)]
            K += kiem_duoi({i: out[i][:, 1] for i in ref}, ref, f"dcf{dang}{a.sd} {s}")
            if dang != "n":
                K.append(f"| ↳ dcf{dang}{a.sd} {s}: tep that co max do diem day quyet dinh | {thang} / {len(ref)} |" + " |" * 5)
            print(f"dcf{dang}{a.sd}_{s} ->", C.save_oof(f"dcf{dang}{a.sd}_{s}", out), flush=True)
    p = os.path.join(CD, f"kiem_{a.sd}.md"); open(p, "w", encoding="utf-8").write("\n".join(K) + "\n"); print("\n".join(K))


# ---------------------------------------------------------------- bang + cong natvi
MET = ("7a", "7b", "10g", "10x", "11g", "vg", "v03")


def bang(a) -> None:
    TC = os.path.join(C.P4, "cache", "n1113_thuoc_cuoi")
    arms = [REF.split("=", 1)] + [x.split("=", 1) for x in a.arms]
    R = {(nm, s): json.load(open(os.path.join(TC, f"cuoi_{p.format(s=s)}.json"))) for nm, p in arms for s in SEEDS}
    L = [f"# {a.tieu_de}", "", "Thuoc cuoi (`tc.py --thuoc cuoi`, A2X @ 0,5 %/kenh; vi = (b) khong VSS, en = naten). O = TB 3 nen (vg, v03 = tong 3 nen) · duoi la vft4v / vft4vs1 / vft4vs2.", ""]
    for lg in ("vi", "en"):
        L += [f"**{lg}**", "", "| ban | " + " | ".join(MET) + " |", "|---|" + "---|" * len(MET)]
        for nm, _ in arms:
            c = []
            for k in MET:
                xs = [R[(nm, s)][lg][k] for s in SEEDS]; dm = k in ("vg", "v03")
                c.append((f"{np.sum(xs):.0f}" if dm else f"{np.mean(xs):.4f}") + "<br>" + " / ".join(f"{x:.0f}" if dm else f"{x:.3f}" for x in xs))
            L.append(f"| {nm} | " + " | ".join(c) + " |")
        L.append("")
    g = lambda nm, k, lg: np.array([R[(nm, s)][lg][k] for s in SEEDS], float)  # noqa: E731
    ref = arms[0][0]; kq = {}
    for nm, _ in arms[1:]:
        if nm in a.khong_cong:
            continue
        d = lambda k, lg: g(nm, k, lg) - g(ref, k, lg)  # noqa: E731
        ok = [("**7b vi TB ≥ +0,02 HOẶC 7b en TB ≥ +0,02**", d("7b", "vi").mean() >= 0.02 or d("7b", "en").mean() >= 0.02,
               f"vi {d('7b', 'vi').mean():+.4f} ({' / '.join(f'{x:+.3f}' for x in d('7b', 'vi'))}), en {d('7b', 'en').mean():+.4f} ({' / '.join(f'{x:+.3f}' for x in d('7b', 'en'))})")]
        ok.append(("không nền nào giảm 7b > 0,01 (vi và en)", min(d("7b", "vi").min(), d("7b", "en").min()) >= -0.01, f"min vi {d('7b', 'vi').min():+.3f}, en {d('7b', 'en').min():+.3f}"))
        for k in ("7a", "10g", "11g"):
            for lg in ("vi", "en"):
                ok.append((f"{k} {lg} TB không giảm > 0,005", d(k, lg).mean() >= -0.005, f"{d(k, lg).mean():+.4f}"))
        for k in ("vg", "v03"):
            for lg in ("vi", "en"):
                ok.append((f"{k} {lg} (tổng 3 nền) ≤ +1", d(k, lg).sum() <= 1, f"{d(k, lg).sum():+.0f}"))
        qua = all(o for _, o, _ in ok); kq[nm] = {"qua": qua, "truot": [k for k, o, _ in ok if not o],
                                                    "d7b": {lg: float(d("7b", lg).mean()) for lg in ("vi", "en")}}
        L += [f"**Cổng natvi (đặt trước, BAO_de_cu_ft §0): {nm} − {ref}**", ""] + [f"- {k}: {v} {'✅' if o else '❌'}" for k, o, v in ok] + ["", f"⇒ **{nm}: {'QUA' if qua else 'TRƯỢT'}**", ""]
    s = "\n".join(L); print(s); open(os.path.join(KHO, a.md), "w", encoding="utf-8").write(s + "\n")
    p = os.path.join(CD, f"CONG_{a.tag}.json"); json.dump(kq, open(p + ".tmp", "w"), ensure_ascii=False); os.replace(p + ".tmp", p)


# ---------------------------------------------------------------- bo thuc te
COT = ["vi thay", "vi chen", "vi xoa", "vi vu oan", "en thay", "en chen", "en xoa", "en vu oan"]
NGOAI = ("p4_that_ngoai_", "p4_tepdai_dev_")
TREF = "FBGE_FTBE"


def tt(a) -> None:
    import bao_kv as B
    import ft as FT
    import tt as T
    import v18
    v18.CD = CD
    main0 = B.main; items = C.items_nat(); dd = nap_day(0); ref = tham_chieu(items, dd)
    mp = hoc_map(nap_c1("vft4v"), dd, ref); bans = {f"DCF{x}": x for x in a.dang}

    def main_x():
        nat1, bo1 = B.nat, B.bo_diem                                       # da la ban va cua v18 (FBGE_FTBE)

        def nat_(ban):
            if ban not in bans:
                return nat1(ban)
            X = pickle.load(open(os.path.join(C.OOF_DIR, f"dcf{bans[ban]}0_vft4v.pkl"), "rb")); out = {}
            for i, sc in nat1(TREF).items():
                if i in X:
                    q = np.asarray(X[i], np.float32)[:, 1]; m = min(len(sc), len(q)); sc = np.c_[sc[:m, 0], q[:m]]
                out[i] = sc
            return out

        def bo_(ban, bo):
            if ban not in bans:
                return bo1(ban, bo)
            P, tb = bo1(TREF, bo), T.tep_bo(bo); pf = os.path.join(FT.FD, f"day_ft_{bo}.pkl"); D = pickle.load(open(pf, "rb")) if os.path.exists(pf) else {}
            thieu = 0
            for i, sc in P.items():
                lg, f = str(tb[i][1].get("lang", ""))[:2], int(tb[i][2])
                if lg not in ("vi", "en"):
                    continue
                d = D.get(i); thieu += d is None
                P[i] = np.c_[sc[:, 0], cot(sc[:, 1], None if d is None else np.asarray(d, np.float32), mp[(lg, f)], bans[ban]).astype(np.float32)]
            if thieu:
                print(f"  CANH BAO {ban} {bo}: {thieu} tep thieu diem day -> cot 1 cu (da nen)", flush=True)
            return P
        B.nat, B.bo_diem = nat_, bo_
        return main0()
    B.main = main_x
    md = os.path.join(KHO, a.md)
    v18.tt_bang(argparse.Namespace(md=a.md, bo=a.bo, ban=[TREF, *bans], cong=[], tag="_dcf"))
    rows = {}
    for ln in open(md, encoding="utf-8"):
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c) == 11 and (c[1] == TREF or c[1] in bans):
            rows[(c[0], c[1])] = [tuple(map(int, m.groups())) if (m := re.match(r"(\d+)/(\d+)=", x)) else None for x in c[3:]]
    L, kq = [], {}
    for ban in bans:
        tut, vu = [], [0, 0]
        for (bo, b_), v in rows.items():
            if b_ != ban or (bo, TREF) not in rows:
                continue
            r0 = rows[(bo, TREF)]
            for j, nm in enumerate(COT):
                if v[j] is None or r0[j] is None or not v[j][1] or not r0[j][1]:
                    continue
                d = v[j][0] / v[j][1] - r0[j][0] / r0[j][1]; dk = v[j][0] - r0[j][0]
                if ("vu oan" in nm and d > 0.02 and dk > 1) or ("vu oan" not in nm and d < -0.02 and dk < -1):
                    tut.append(f"{bo} {nm}: {r0[j][0]}/{r0[j][1]} → {v[j][0]}/{v[j][1]}")
                if "vu oan" in nm and bo.startswith(NGOAI):
                    vu[0] += r0[j][0]; vu[1] += v[j][0]
        x0, x1 = rows[("p4_tepdai_dev_vi", TREF)][2], rows[("p4_tepdai_dev_vi", ban)][2]
        ok = [("xoá tệp dài vi không giảm", x1[0] >= x0[0], f"{x0[0]}/{x0[1]} → {x1[0]}/{x1[1]}"),
              ("không ô nào tụt > 2 điểm % và > 1 tệp (vu oan: tăng)", not tut, f"{len(tut)} ô" + "".join(f"\n  - {x}" for x in tut)),
              ("vu oan tệp thật ngoài + tệp dài (vi + en) tăng ≤ 1 tệp", vu[1] - vu[0] <= 1, f"{vu[0]} → {vu[1]}")]
        qua = all(o for _, o, _ in ok); kq[ban] = {"qua": qua, "tut": tut, "vu": vu, "tepdai_xoa": [x0, x1]}
        L += ["", f"**Cổng thực tế (đặt trước, BAO_de_cu_ft §0): {ban} − {TREF}** (nền vft4v, điểm dày seed 0, harness bao_kv τ vi bỏ VSS)", ""] + \
             [f"- {k}: {v} {'✅' if o else '❌'}" for k, o, v in ok] + ["", f"⇒ **{ban} thực tế: {'QUA' if qua else 'TRƯỢT'}**", ""]
    open(md, "a", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
    p = os.path.join(CD, "CONG_tt.json"); json.dump(kq, open(p + ".tmp", "w"), ensure_ascii=False); os.replace(p + ".tmp", p)


def qua(a) -> None:
    """in cac dang qua cong (exit 0); khong dang nao -> in rong."""
    k = json.load(open(os.path.join(CD, f"CONG_{a.tag}.json")))
    print(" ".join(re.sub(r"^DCF(\w)\d.*$", r"\1", m) for m, v in k.items() if v["qua"]))


def selftest() -> None:
    xs, ys = np.array([0.0, 1.0, 2.0]), np.array([3.0, 5.0, 6.0])
    assert np.allclose(gmap(np.array([-1.0, 0.5, 2.0, 4.0]), xs, ys), [2.0, 4.0, 6.0, 8.0])     # ngoai suy doc 1, khong kep
    L = np.array([-3.0, 0.0, 2.0, 9.0, 20.0]); p = nen(L)
    assert np.all(np.diff(p) > 0) and p[1] == 0.5 and np.isclose(p[0], 1 / (1 + np.exp(3)))
    assert len(set(np.float16(nen(np.array([8.0, 9.0, 10.0, 12.0, 15.0]))).tolist())) == 5, "duoi khong duoc bao hoa fp16"
    c1 = np.r_[np.full(40, 0.001), 0.3, np.full(40, 0.001)]; d = np.full(81, 5.0); mp = (np.array([0.0, 10.0]), np.array([0.0, 10.0]))
    o, k = cot(c1, d, mp, "o"), cot(c1, d, mp, "k")
    assert np.allclose(o, nen(5.0)) and np.allclose(k[:40 - KC], nen(5.0)) and np.allclose(k[40 - KC:41 + KC], c1[40 - KC:41 + KC])
    assert np.allclose(cot(c1, d, mp, "n"), c1) and np.allclose(cot(c1, None, mp, "o"), c1)
    print("dcf selftest dat")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["day", "c1", "nat", "bang", "tt", "qua", "selftest"])
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--lim", type=int, default=0); ap.add_argument("--s", nargs="+", default=list(SEEDS))
    ap.add_argument("--dang", nargs="+", default=["o", "k", "n"]); ap.add_argument("--sd", type=int, default=0)
    ap.add_argument("--arms", nargs="+", default=[]); ap.add_argument("--khong_cong", nargs="*", default=[]); ap.add_argument("--md")
    ap.add_argument("--tieu_de", default="N1118 DE_CU_FT"); ap.add_argument("--tag", default="sang"); ap.add_argument("--bo", nargs="+", default=[])
    a = ap.parse_args(); os.makedirs(CD, exist_ok=True)
    {"day": day, "c1": c1, "nat": nat, "bang": bang, "tt": tt, "qua": qua, "selftest": lambda a: selftest()}[a.cmd](a)
