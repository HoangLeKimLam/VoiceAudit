# -*- coding: utf-8 -*-
"""Luong Y (BAO_Y.md §3): dung bound _y. Cac lenh cham/a1r/pb/rec CHAY TRONG CAY VA_i8du (job chep file nay vao cay bang sed); chac + cong o KHO GOC.
  cham          (GPU, cay) W6B2Y 3 seed (m_w6b2y{,_s1,_s2}_f*.pt o cache/n1211_y KHO GOC, chi doc) cham lai hang (a) tam_b2 cay DU
                -> cache/n1118_vong/ft8/oof_ft_w6b2y{,_s1,_s2}.npy + TB logit oof_ft_w6b2ym3.npy (y het w6b2_cham.py, chi doi mo hinh)
  a1r --s S     (cay) giai_ma_hoc.hoc tren gt_p4_w6b2m3mulcqg_y_<S>_ns005
  pb            (cay) = n1209/len5/pb.py tren bound _y -> cache/n1211_y/pb_<s>.pkl
  rec           (cay) records A2X + A1R f03 0,5 % (on_dinh.ghi_rec) -> cache/n1211_y/rec_y_<s>.pkl
  chac          (KHO GOC) them LEN (vi LEN7V-R1, en LEN2) nhu n1210/chac/chac.py cham + bang -> experts/P4/n1211/y/out/chac_y.md; cong G1-G4 -> N1211_Y.md"""
import argparse, json, os, pickle, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, KHO)
GOC = "/data/work/longvnm/local/VoiceAudit_longvnm"
S3 = ("vft4v", "vft4vs1", "vft4vs2"); SFX = ("", "_s1", "_s2"); BND = "gt_p4_w6b2m3mulcqg_y_{s}_ns005"
YCD = os.path.join(KHO, "experts", "P4", "cache", "n1211_y")


def cham(a):
    import torch
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1116", "vong_1118"))
    assert (os.environ.get("FT8_K"), os.environ.get("FT8_DOAN"), os.environ.get("FT8_TAM"), os.environ.get("FT8_ONLINE")) == ("6", "6", "0.75", "1")
    import ssl_ft8 as S8
    torch.set_num_threads(2); dev = "cuda"
    T = S8.nap_tam(); N = len(T["id"]); A = T["nhom"] == "a"; n = int(A.sum()); assert A[:n].all()
    n_, P, lay = S8.truc_tuyen(T, n, dev); fold = T["fold"][:n]
    layers, head = S8.mo_hinh(dev, torch.float16); W = S8.trainable(layers, head); layers.eval(); head.eval()
    O = {s: np.full(N, np.nan, np.float32) for s in SFX}; t0 = time.time()
    for f in range(5):
        M = {s: torch.load(os.path.join(GOC, "experts", "P4", "cache", "n1211_y", f"m_w6b2y{s}_f{f}.pt"), map_location=dev) for s in SFX}
        te = np.where(fold == f)[0]
        with torch.no_grad(), torch.autocast(dev, torch.float16, cache_enabled=False):
            for i in range(0, len(te), 64):
                b = te[i:i + 64]; x = lay(b)
                for s in SFX:
                    for k, v in M[s].items():
                        W[k].data.copy_(v)
                    O[s][b] = head(S8.cua_so(S8.chay_tren(layers, x), P[b]).float()).float().cpu().numpy()
        print(f"fold {f}: {len(te)} hang, {time.time() - t0:.0f}s", flush=True)
    for s in SFX:
        assert not np.isnan(O[s][:n]).any(); p = os.path.join(S8.CD, f"oof_ft_w6b2y{s}.npy"); np.save(p + ".tmp.npy", O[s]); os.replace(p + ".tmp.npy", p)
        old = np.load(os.path.join(S8.CD, f"oof_ft_w6b2{s}.npy"))[:n]
        print(f"  w6b2y{s or '_s0'} vs w6b2{s or '_s0'} (hang a): corr {np.corrcoef(O[s][:n], old)[0, 1]:.3f}, TB {O[s][:n].mean():.3f} vs {old.mean():.3f}")
    M3 = np.nanmean(np.stack([O[s] for s in SFX]), 0); p = os.path.join(S8.CD, "oof_ft_w6b2ym3.npy"); np.save(p + ".tmp.npy", M3); os.replace(p + ".tmp.npy", p)
    print(f"XONG {time.time() - t0:.0f}s")


def a1r(a):
    from experts.P4 import giai_ma_hoc as GH
    print("A1R ->", GH.hoc(BND.format(s=a.s), 0.005), flush=True)


def pb(a):
    from v6.boundary import fuse9 as F9, fusion as F
    os.makedirs(YCD, exist_ok=True)
    for s in S3:
        b = BND.format(s=s); ctx = F9.Ctx9(b, b, "h2", F.NAT_SETS, drop_real_src=("vss",))
        t = [ctx.th(f"b{c}", {i: ctx.mb[i][c] for i in ctx.real}, 0.005) for c in (0, 1)]
        out = {i: np.stack([ctx.PB[i][:, c] - ctx.t(t[c], i) for c in (0, 1)], 1).astype(np.float16) for i in ctx.ids if ctx.lang[i] == "vi"}
        pickle.dump(out, open(os.path.join(YCD, f"pb_{s}.pkl"), "wb")); print(s, len(out), flush=True)


def rec(a):
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1126", "kiem")); import on_dinh as OD
    os.makedirs(YCD, exist_ok=True)
    for s in S3:
        b = BND.format(s=s); assert os.path.exists(OD.za1(b)), OD.za1(b)
        o = OD.ghi_rec(b, OD.za1(b)); d = {lg: [o[0.005][i] for i in ids] for lg, ids in o["sets"].items()}
        p = os.path.join(YCD, f"rec_y_{s}.pkl"); pickle.dump(d, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p); print(s, {lg: len(v) for lg, v in d.items()}, flush=True)


def chac(a):
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1210", "chac")); import chac as CH
    kiem = os.environ.get("Y_KIEM") == "1"                                 # kiem tai lap: chay tren records / pb NEN -> phai trung chac.json nen
    CH.SRC = CH.SRC if kiem else os.path.join(YCD, "rec_y_{s}.pkl"); CH.FS = (5,); CH.RS = ("R1",); CH.CD = os.path.join(YCD, "chac_kiem" if kiem else "chac")
    if not kiem and os.environ.get("Y_LG") == "vi":                        # chi tien trinh vi: import len5 som lam hong len2 cua en (kiem 11/12: en 7b 0,593 vs 0,709)
        sys.path.insert(0, os.path.join(KHO, "experts/P4/n1209/len5")); import len5 as L5
        L5.PB = os.path.join(YCD, "pb_{s}.pkl"); L5._pb.clear()
    od = os.path.join(HERE, "out"); os.makedirs(od, exist_ok=True); md = os.path.join(od, "chac_kiem.md" if kiem else "chac_y.md")
    if os.environ.get("Y_LG"):                                            # vi / en phai chay o tien trinh rieng (len7 doi L.CD dung chung voi len2)
        CH.cham(argparse.Namespace(lg=os.environ["Y_LG"])); return
    CH.bang(argparse.Namespace(B=500, md=md))
    J = json.load(open(md.replace(".md", ".json"))); J0 = json.load(open(os.path.join(KHO, "experts/P4/n1210/chac/out/chac.json")))
    B0 = os.path.join(KHO, "experts/P4/cache/n1210_chac")
    def k4(cd, lg, R):                                                  # TB 3 nen so tep that bi bao (k4 tren tep that)
        ids = [r["id"] for r in pickle.load(open(CH.nen(5, S3[0]), "rb"))[lg]]; v = []
        for s in S3:
            rs = {r["id"]: r for r in pickle.load(open(os.path.join(cd, f"rec_{lg}_f5_{R}_{s}.pkl"), "rb"))}; X = CH.vec([rs[i] for i in ids])
            real = np.array([rs[i]["expected"] == "01" for i in ids]); v.append(float(X[real, 0].sum()))
        return float(np.mean(v)), v
    R = {"vi": "R1", "en": "R0"}; L = ["", "## Cổng chung G1–G4 (HUONG_NGOAI_1112 §2) — bound `gt_p4_w6b2m3mulcqg_y_<s>_ns005` + A1R + LEN, TB 3 nền", "",
                                      "| lg | chỉ số | nền MULCQG + LEN | _y | Δ |", "|---|---|---|---|---|"]
    g = lambda lg, k, JJ: JJ[f"{lg}|5|{R[lg]}|{k}"]["tb"]  # noqa: E731
    for lg in ("vi", "en"):
        for k in ("7a", "7b", "10P4", "11P4", "4"):
            L.append(f"| {lg} | {k} | {g(lg, k, J0):.4f} | {g(lg, k, J):.4f} | {g(lg, k, J) - g(lg, k, J0):+.4f} |")
    T = {lg: (k4(B0, lg, R[lg]), k4(CH.CD, lg, R[lg])) for lg in ("vi", "en")}
    for lg in ("vi", "en"):
        L.append(f"| {lg} | tệp thật bị báo (TB 3 nền; theo nền) | {T[lg][0][0]:.1f} {T[lg][0][1]} | {T[lg][1][0]:.1f} {T[lg][1][1]} | {T[lg][1][0] - T[lg][0][0]:+.1f} |")
    G1 = all(T[lg][1][0] <= T[lg][0][0] + 1 for lg in ("vi", "en"))
    G2 = g("vi", "7b", J) >= 0.5688 + 0.010
    G3 = all(g("vi", k, J) >= g("vi", k, J0) - 0.005 for k in ("7a", "10P4", "11P4"))
    G4 = g("en", "7b", J) >= 0.65 and g("en", "10P4", J) >= 0.78 and all(g("en", k, J) >= g("en", k, J0) - 0.005 for k in ("7b", "10P4"))
    L += ["", f"- G1 tệp thật ≤ nền + 1 (vi, en): **{'ĐẠT' if G1 else 'TRƯỢT'}**", f"- G2 7b vi ≥ 0,5788: {g('vi', '7b', J):.4f} **{'ĐẠT' if G2 else 'TRƯỢT'}**",
          f"- G3 7a / 10P4 / 11P4 vi ≥ nền − 0,005: **{'ĐẠT' if G3 else 'TRƯỢT'}**", f"- G4 en 7b ≥ 0,65, 10P4 ≥ 0,78, mỗi số ≥ nền − 0,005: **{'ĐẠT' if G4 else 'TRƯỢT'}**",
          "", f"⇒ **Cổng chung: {'QUA' if G1 and G2 and G3 and G4 else 'TRƯỢT'}**"]
    s = "\n".join(L); print(s); open(md, "a", encoding="utf-8").write(s + "\n")
    if G1 and G2 and G3 and G4 and not kiem:
        open(os.path.join(YCD, "cong_chung.qua"), "w").write(s)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["cham", "a1r", "pb", "rec", "chac"]); ap.add_argument("--s", default="vft4v")
    a = ap.parse_args(); {"cham": cham, "a1r": a1r, "pb": pb, "rec": rec, "chac": chac}[a.cmd](a)
