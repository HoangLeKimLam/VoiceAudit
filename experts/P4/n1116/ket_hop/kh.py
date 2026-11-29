# -*- coding: utf-8 -*-
"""ket_hop (lanes/P4/moi_1116/BAO_ket_hop.md): FBG (LoRA ben w2v-BERT cot ghep 'bg', ft_ben) + MEPD (mep_ghep) + FTBE3.
  mep  --vao fbg --ra fbgm [--s ..] [--kiem]  = mep_ghep/doi.py day (bo doan d24 da hoc, chi ap) nhung cot 0 vao = oof/<vao>_<s> (doi.py co dinh h32tr3)
                                              --kiem: vao h32tr3, so voi oof/mepd_<s>, khong ghi
  bang --arms A=pat .. --moi X --ref Y --md M : thuoc cuoi (cache tc.py) 7a/7b/10g/10x/11g/vg/v03 vi + en theo seed + cong G-nat -> M, cache/CONG_nat<tag>.json
  day  --tag _bg --bo B ..                    : (GPU) cham DAY dau LoRA cot ghep tren tep VI cua bo thuc te (ssl_ft.day) -> cache/day_ft<tag>_<B>.pkl
  kiem                                        : phat lai fbg_vft4v[:,0] tu h32tr3 + vft4vh + oof_ft_bg BANG CACH thuc te dung (khoi phuc add cu tu cot da gop f16)
  tt   --md M                                 : bang thuc te TR3 / FTBE / FBG_FTBE (thuc_te/bao.py, chi them ban FBG_FTBE) + cong G-tt -> M, cache/CONG_tt.json
  cong                                        : CONG_nat + CONG_tt -> cache/CONG = 'qua' | 'dung <ly do>'
  oof  --tag bg_s1                            : oof_<tag>_f*.npz (ft_ben_s.py hoc) -> cache/oof_ft_<tag>.npy
  fbg  --tag bg_s1 --s vft4vs1 --ra fbg3      : = ft_ben/sg_fb.py day voi oof cua minh, bi danh nen rieng <s>h_kh -> oof/<ra>_<s>.pkl"""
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
from experts.P4 import common as C  # noqa: E402

CDK = os.path.join(C.P4, "cache", "n1117_ket_hop")
FBCD = os.path.join(C.P4, "cache", "n1116_ft_ben")
M01 = os.path.join(C.P4, "cache", "n1115_tr_zip", "zc", "h32_bag3")
TTD = os.path.join(C.P4, "n1116", "thuc_te")
SEEDS = ("vft4v", "vft4vs1", "vft4vs2")
oof = lambda n: pickle.load(open(os.path.join(C.OOF_DIR, f"{n}.pkl"), "rb"))  # noqa: E731


# ---------------------------------------------------------------- 1. MEPD tren cot 0 bat ky
def mep(a) -> None:
    from experts.P4.n1116.mep_ghep import doi as D
    from experts.P4.n1111.m01_nen_vi.a1 import dinh
    u = pickle.load(open(D.UNG, "rb")); P = np.load(os.path.join(D.CD, "doi_oof_d24.npy"))[: len(u["id"])]; OFF = D.off(D.BIEN["_d24"][0])
    key = {(i, int(t)): k for k, (i, t) in enumerate(zip(u["id"], u["t"]))}
    for s in a.s:
        v = oof(f"{'h32tr3' if a.kiem else a.vao}_{s}"); out = {}; n = [0, 0, 0]
        for i, sc in v.items():
            sc = np.asarray(sc, np.float32).copy(); c0 = sc[:, 0].copy(); nc = c0.copy(); T = len(c0)
            for t in dinh(c0):
                k = next((key[(i, int(t) + d)] for d in (0, 1, -1, 2, -2) if (i, int(t) + d) in key), None)
                if k is None:
                    n[2] += 1; continue
                if P[k, 0] >= D.PMIN:
                    n[1] += 1; continue
                q = int(t) + OFF[int(P[k, 1:].argmax())]; v0 = D.ALPHA * c0[t]
                for d, f in ((0, 1.0), (-1, .7), (1, .7)):
                    if 0 <= q + d < T and abs(q + d - t) > 1:
                        nc[q + d] = max(nc[q + d], f * v0)
                n[0] += 1
            sc[:, 0] = nc; out[i] = sc
        if a.kiem:
            ref = oof(f"mepd_{s}"); d = max(float(np.abs(out[i].astype(np.float16).astype(np.float32) - np.asarray(ref[i], np.float32)).max()) for i in ref)
            print(f"kiem mep {s}: tai lap mepd tu h32tr3, max|Δ| {d:.2e} -> {'DAT' if d < 1e-3 and set(out) == set(ref) else 'BAI'}", flush=True)
            assert d < 1e-3
            continue
        p = C.save_oof(f"{a.ra}_{s}", out)
        print(f"mep {a.vao}_{s}: dinh phu {n[0]}, khong (P>=PMIN) {n[1]}, khong khop ung vien {n[2]} -> {p}", flush=True)


# ---------------------------------------------------------------- 1. bang thuoc cuoi + cong G-nat
MET = ("7a", "7b", "10g", "10x", "11g", "vg", "v03")
DEM = ("vg", "v03")                                               # dem tep -> tong 3 seed


def bang(a) -> None:
    TC = os.path.join(C.P4, "cache", "n1113_thuoc_cuoi")
    arms = [x.split("=", 1) for x in a.arms]
    R = {(nm, s): json.load(open(os.path.join(TC, f"cuoi_{p.format(s=s)}.json"))) for nm, p in arms for s in SEEDS}
    L = [f"# {a.tieu_de}", "", "Thước cuối (`tc.py --thuoc cuoi`: phân vị higher + tách xoá, A2X @ 0,5 %/kênh; vi = (b) không VSS, en = naten). "
         "Ô = TB 3 seed (vg, v03 = tổng số tệp thật 3 seed) · dưới là vft4v / vft4vs1 / vft4vs2.", ""]
    for lg in ("vi", "en"):
        L += [f"**{lg}**", "", "| bản | " + " | ".join(MET) + " |", "|---|" + "---|" * len(MET)]
        for nm, _ in arms:
            c = []
            for k in MET:
                xs = [R[(nm, s)][lg][k] for s in SEEDS]
                c.append((f"{np.sum(xs):.0f}" if k in DEM else f"{np.mean(xs):.4f}") + "<br>" + " / ".join(f"{x:.0f}" if k in DEM else f"{x:.3f}" for x in xs))
            L.append(f"| {nm} | " + " | ".join(c) + " |")
        L.append("")
    g = lambda nm, k, lg: np.array([R[(nm, s)][lg][k] for s in SEEDS], float)  # noqa: E731
    d = lambda k, lg: float((g(a.moi, k, lg) - g(a.ref, k, lg)).mean())  # noqa: E731
    t = lambda k, lg: float(g(a.moi, k, lg).sum() - g(a.ref, k, lg).sum())  # noqa: E731
    ok = [("7a vi TB giảm ≤ 0,005", d("7a", "vi") >= -0.005, f"{d('7a', 'vi'):+.4f}"),
          ("7b vi TB giảm ≤ 0,01", d("7b", "vi") >= -0.01, f"{d('7b', 'vi'):+.4f}"),
          ("7b en TB giảm ≤ 0,01", d("7b", "en") >= -0.01, f"{d('7b', 'en'):+.4f}"),
          ("vg vi (tổng 3 seed) ≤ +1", t("vg", "vi") <= 1, f"{t('vg', 'vi'):+.0f}"),
          ("v03 vi (tổng 3 seed) ≤ +1", t("v03", "vi") <= 1, f"{t('v03', 'vi'):+.0f}"),
          ("11g vi TB giảm ≤ 0,005", d("11g", "vi") >= -0.005, f"{d('11g', 'vi'):+.4f}"),
          ("**10g vi TB ≥ +0,02**", d("10g", "vi") >= 0.02, f"{d('10g', 'vi'):+.4f} (theo seed {' / '.join(f'{x:+.3f}' for x in g(a.moi, '10g', 'vi') - g(a.ref, '10g', 'vi'))})")]
    qua = all(o for _, o, _ in ok)
    L += [f"**Cổng G-nat (đặt trước, BAO_ket_hop §0): {a.moi} − {a.ref}**", ""] + [f"- {k}: {v} {'✅' if o else '❌'}" for k, o, v in ok] + \
         ["", f"⇒ **G-nat: {'QUA' if qua else 'TRƯỢT'}**", ""]
    s = "\n".join(L); print(s)
    open(os.path.join(KHO, a.md), "w", encoding="utf-8").write(s + "\n")
    os.makedirs(CDK, exist_ok=True)
    json.dump({"qua": qua, "truot": [k for k, o, _ in ok if not o]}, open(os.path.join(CDK, f"CONG_nat{a.tag}.json"), "w"), ensure_ascii=False)


# ---------------------------------------------------------------- 2. cot 0 FBG o che do san pham
def hang_so(w: np.ndarray) -> dict:
    """{fold 0-5: [sv, trung vi w, p99 w]} = TV.he_so (ref = tep that vi khong VSS fold khac, ok = p nen > 2e-4 & wh, zf, w khong NaN)."""
    sys.path.insert(0, os.path.join(C.P4, "n1115", "dong_goi"))
    import hang_so as H
    from experts.P4.n1111.m01_nen_vi.a1 import _lg
    t6 = H.tab_(M01); n = len(t6["id"]); wh, zf = H.nap_pred(M01, n), H.nap_pred(os.path.join(M01, "a2z"), n); w = w[:n]
    vh = oof("vft4vh"); pv = H.lay(vh, t6, 0); lv = _lg(pv)
    ok = (pv > 2e-4) & ~np.isnan(wh) & ~np.isnan(zf) & ~np.isnan(w); thatvi = t6["vi"] & t6["real"] & ~t6["vss"] & ok
    out = {}
    for f in range(6):
        r = thatvi & (t6["fold"] != f)
        out[f] = [float(np.percentile(lv[r], 99) - np.median(lv[r])), float(np.median(w[r])), float(np.percentile(w[r], 99))]
    return out


def cot0_moi(c0: np.ndarray, cu: np.ndarray, w_at, c: list) -> np.ndarray:
    """cot 0 = gop(c0, dinh, add_cu + 0,5 z(w)). add_cu khoi phuc tu cot da gop (f16): lg(cu) - lg(c0) tai dinh (cu == c0 -> thanh vien NaN -> giu)."""
    from experts.P4.n1111.q06_rtf.thanh_vien import LAM
    import score as S
    c0 = np.asarray(c0, np.float32); cu = np.asarray(cu, np.float32); D = S.P.dinh(c0); w = w_at(D); add = np.full(len(D), np.nan)
    for j, t in enumerate(D):
        if c0[t] < S.G_CONG or cu[t] == c0[t] or np.isnan(w[j]):
            continue
        add[j] = S.P.lg_x(cu[t]) - S.P.lg_x(c0[t]) + LAM * S.zs(w[j], c)   # ponytail: cu f16 = 1,0 -> lg_x kep 1e-4 (add cu ≈ chan duoi), do sai so o kiem
    return S.gop(c0, D, add, S.G_CONG)


def kiem(a) -> None:
    sys.path.insert(0, TTD); import tt  # noqa: F401  (dat duong cho score)
    u = pickle.load(open(os.path.join(M01, "ung.pkl"), "rb")); w = np.load(os.path.join(FBCD, "oof_ft_bg.npy"))[: len(u["id"])]; H = hang_so(w)
    key = {(i, int(t)): k for k, (i, t) in enumerate(zip(u["id"], u["t"]))}; items = C.items_nat()
    vh, g, fb = oof("vft4vh"), oof("h32tr3_vft4v"), oof("fbg_vft4v"); d, dm, bh = [], [], 0
    for i in fb:
        it = items.get(i)
        if not (it and it["meta"].get("lang") == "vi" and it["set"] in C.NAT and it["cfg"] == "goc"):
            continue
        def w_at(D, i=i):
            ks = [next((key[(i, int(t) + e)] for e in (0, 1, -1, 2, -2) if (i, int(t) + e) in key), None) for t in D]
            return np.array([w[k] if k is not None else np.nan for k in ks])
        c0, cu = np.asarray(vh[i], np.float32)[:, 0], np.asarray(g[i], np.float32)[:, 0]; m = min(len(c0), len(cu))
        nw = cot0_moi(c0[:m], cu[:m], w_at, H[it["fold"]]).astype(np.float16).astype(np.float32); ref = np.asarray(fb[i], np.float32)[:m, 0]
        d.append(float(np.abs(nw - ref).max())); dm.append(abs(float(nw.max()) - float(ref.max()))); bh += int((cu[:m] >= 1.0).sum())
    d, dm = np.array(d), np.array(dm)
    print(f"kiem cot 0 FBG (khoi phuc add cu tu h32tr3 f16) vs fbg_vft4v: {len(d)} tep vi, khung max|Δ| {d.max():.2e}, tep lech > 1e-3: {(d > 1e-3).sum()}, "
          f"max tep |Δ| > 1e-3: {(dm > 1e-3).sum()} (max {dm.max():.2e}); khung cot cu bao hoa 1,0: {bh}", flush=True)
    assert (dm > 1e-3).mean() < 0.01, "khoi phuc lech o > 1 % tep"


def day(a) -> None:
    sys.path.insert(0, TTD); import tt
    sys.path.insert(0, os.path.join(C.P4, "n1116", "ssl_ft")); import ssl_ft as SF
    tmp = os.path.join(CDK, "tmp"); os.makedirs(tmp, exist_ok=True); src = FBCD if a.tag == "_bg" else CDK
    for f in range(5):
        lk = os.path.join(tmp, f"m{a.tag}_f{f}.pt")
        if not os.path.lexists(lk):
            os.symlink(os.path.join(src, f"m{a.tag}_f{f}.pt"), lk)
    SF.CD = tmp
    for b in a.bo:
        ra = os.path.join(CDK, f"day_ft{a.tag}_{b}.pkl")
        if os.path.exists(ra):
            print("da co", ra, flush=True); continue
        vi = {i: {"wav": v[0], "fold": v[2]} for i, v in tt.tep_bo(b).items() if str(v[1].get("lang", ""))[:2] == "vi"}
        if not vi:
            print(f"{b}: khong co tep vi -> bo qua", flush=True); continue
        SF.tap_day = lambda _a, vi=vi: vi
        SF.day(argparse.Namespace(lim=0, tag=a.tag, bo=b))
        os.replace(os.path.join(tmp, f"day_ft{a.tag}_{b}.pkl"), ra)


# ---------------------------------------------------------------- 2. bang thuc te + cong G-tt
O_ = ("vi thay", "vi chen", "vi xoa", "vi vu oan", "en thay", "en chen", "en xoa", "en vu oan")


def tt_bang(a) -> None:
    sys.path.insert(0, TTD); import bao as B
    import tt
    nat0, diem0 = B.nat, B.bo_diem
    u = pickle.load(open(os.path.join(M01, "ung.pkl"), "rb")); H = hang_so(np.load(os.path.join(FBCD, "oof_ft_bg.npy"))[: len(u["id"])])

    def nat(ban):
        if ban != "FBG_FTBE":
            return nat0(ban)
        g, x = oof("fbg_vft4v"), oof("h6ftbe_vft4v"); out = {}
        for i in g:
            p, q = np.asarray(g[i], np.float32)[:, 0], np.asarray(x[i], np.float32)[:, 1]; m = min(len(p), len(q)); out[i] = np.c_[p[:m], q[:m]]
        return out

    def bo_diem(ban, bo):
        if ban != "FBG_FTBE":
            return diem0(ban, bo)
        P, R, tb = diem0("FTBE", bo), tt.gop_bo(bo), tt.tep_bo(bo)
        pw = os.path.join(CDK, f"day_ft_bg_{bo}.pkl"); W = pickle.load(open(pw, "rb")) if os.path.exists(pw) else {}
        thieu = 0
        for i in P:
            if str(tb[i][1].get("lang", ""))[:2] != "vi":
                continue
            if i not in W:
                thieu += 1; continue
            r = np.asarray(R[i]["P"], np.float32); wd = np.asarray(W[i], np.float32)
            c = cot0_moi(r[:, 2], r[:, 0], lambda D, wd=wd: np.array([wd[min(int(t), len(wd) - 1)] for t in D], np.float64), H[tb[i][2]])
            m = min(len(c), len(P[i])); P[i][:m, 0] = c[:m]
        if thieu:
            print(f"  CANH BAO {bo}: {thieu} tep vi thieu diem day bg -> giu cot 0 TR3", flush=True)
        return P
    B.nat, B.bo_diem = nat, bo_diem
    sys.argv = ["bao.py", "--ban", "TR3", "FTBE", "FBG_FTBE", "--md", os.path.join(KHO, a.md), "--bo", *a.bo]
    B.main()
    # cong G-tt: FBG_FTBE vs FTBE
    rows = {}
    for ln in open(os.path.join(KHO, a.md), encoding="utf-8"):
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c) == 11 and c[1] in ("FTBE", "FBG_FTBE"):
            rows[(c[0], c[1])] = [tuple(map(int, m.groups())) if (m := re.match(r"(\d+)/(\d+)=", x)) else None for x in c[3:]]
    tut, vu = [], []
    for (bo, ban), v in rows.items():
        if ban != "FBG_FTBE" or (bo, "FTBE") not in rows:
            continue
        r0 = rows[(bo, "FTBE")]
        for j, nm in enumerate(O_):
            if v[j] is None or r0[j] is None or not v[j][1] or not r0[j][1]:
                continue
            if "vu oan" in nm:
                if (bo.startswith("p4_that_ngoai_") or bo.startswith("p4_tepdai_dev_")) and v[j][0] > r0[j][0]:
                    vu.append(f"{bo} {nm}: {r0[j][0]}/{r0[j][1]} → {v[j][0]}/{v[j][1]}")
            elif r0[j][0] / r0[j][1] - v[j][0] / v[j][1] > 0.02 and r0[j][0] - v[j][0] > 1:
                tut.append(f"{bo} {nm}: {r0[j][0]}/{r0[j][1]} → {v[j][0]}/{v[j][1]}")
    qua = not tut and not vu
    vu_dai = [x for x in vu if x.startswith("p4_tepdai_dev_")]
    L = ["", "**Cổng G-tt (đặt trước, BAO_ket_hop §0): FBG_FTBE − FTBE**", "",
         f"- ô tụt > 2 điểm % và > 1 tệp: {len(tut)} {'✅' if not tut else '❌'}"] + [f"  - {x}" for x in tut] + \
        [f"- vu oan tệp thật ngoài / tệp dài tăng: {len(vu)} {'✅' if not vu else '❌'}"] + [f"  - {x}" for x in vu] + ["", f"⇒ **G-tt: {'QUA' if qua else 'TRƯỢT'}**", ""]
    open(os.path.join(KHO, a.md), "a", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
    json.dump({"qua": qua, "tut": tut, "vu": vu, "chi_vu_tep_dai": bool(vu) and not tut and len(vu_dai) == len(vu)},
              open(os.path.join(CDK, "CONG_tt.json"), "w"), ensure_ascii=False)


def cong(a) -> None:
    n, t = (json.load(open(os.path.join(CDK, f), encoding="utf-8")) for f in ("CONG_nat.json", "CONG_tt.json"))
    if n["qua"] and t["qua"]:
        kq = "qua"
    else:
        ly = ([f"G-nat truot: {', '.join(n['truot'])}"] if not n["qua"] else []) + ([f"G-tt truot: {len(t['tut'])} o tut, {len(t['vu'])} vu oan tang"] if not t["qua"] else [])
        kq = "dung " + ("CHI_VU_OAN_TEP_DAI " if n["qua"] and t.get("chi_vu_tep_dai") else "") + "; ".join(ly)
    open(os.path.join(CDK, "CONG.tmp"), "w").write(kq + "\n"); os.replace(os.path.join(CDK, "CONG.tmp"), os.path.join(CDK, "CONG"))
    print("CONG =", kq)


# ---------------------------------------------------------------- 3. seed LoRA moi -> OOF cot 0
def oof_ft(a) -> None:
    N = len(pickle.load(open(os.path.join(C.P4, "cache", "n1116_ssl_ghep", "tam.pkl"), "rb"))["id"]); o = np.full(N, np.nan, np.float32)
    for f in range(5):
        z = np.load(os.path.join(CDK, f"oof_{a.tag}_f{f}.npz")); m = z["kb"] == 0; o[z["kr"][m]] = z["sach"][m]
    assert not np.isnan(o).any(), "thieu hang OOF"
    np.save(os.path.join(CDK, f"oof_ft_{a.tag}.npy"), o); print(f"oof_ft_{a.tag}: {N} hang")


def fbg(a) -> None:
    os.environ["M01_CD"] = M01
    from experts.P4.n1111.q06_i8_day import day as DY
    from experts.P4.n1111.q06_rtf import thanh_vien as TV
    assert TV.A1.CD == M01
    u = pickle.load(open(os.path.join(M01, "ung.pkl"), "rb"))
    w = np.load(os.path.join(FBCD if a.tag == "bg" else CDK, f"oof_ft_{a.tag}.npy"))[: len(u["id"])]
    nm0, gop0 = TV.nap_mem, TV.gop
    TV.nap_mem = lambda ten: w if ten == "w2b" else nm0(ten)
    TV.gop = lambda nen, mem, g, ra: gop0(nen, list(mem) + ["w2b"], g, ra)
    for s in a.s:
        al = os.path.join(C.OOF_DIR, f"{s}h_kh.pkl")                     # bi danh rieng -> tep trung gian q06i8d_zw_<s>h_kh la cua ket_hop
        if not os.path.lexists(al):
            os.symlink(f"{s}h.pkl", al)
        DY.day(f"{s}h_kh", f"{a.ra}_{s}", 0.1)
        if a.tag == "bg":                                                  # phep thu: tag goc phai tai lap fbg_<s> cua ft_ben
            x, y = oof(f"{a.ra}_{s}"), oof(f"fbg_{s}"); d = max(float(np.abs(np.asarray(x[i], np.float32) - np.asarray(y[i], np.float32)).max()) for i in y)
            print(f"kiem fbg {s}: vs fbg_{s} max|Δ| {d:.2e}", flush=True); assert d < 1e-3


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["mep", "bang", "day", "kiem", "tt", "cong", "oof", "fbg"])
    ap.add_argument("--vao", default="fbg"); ap.add_argument("--ra", default="fbgm"); ap.add_argument("--s", nargs="+", default=list(SEEDS))
    ap.add_argument("--kiem", action="store_true"); ap.add_argument("--arms", nargs="+"); ap.add_argument("--moi"); ap.add_argument("--ref")
    ap.add_argument("--md"); ap.add_argument("--tieu_de", default="N1117 KẾT HỢP — FBG + MEPD + FTBE3"); ap.add_argument("--tag", default="")
    ap.add_argument("--bo", nargs="+", default=[])
    a = ap.parse_args(); os.makedirs(CDK, exist_ok=True)
    {"mep": mep, "bang": bang, "day": day, "kiem": kiem, "tt": tt_bang, "cong": cong, "oof": oof_ft, "fbg": fbg}[a.cmd](a)
