# -*- coding: utf-8 -*-
"""GEM_C PP5 (BAO_GEM_C.md): BAN SAO n1211/y/y_bound.py, tag = bien GTAG. Cham/a1r/pb/rec CHAY TRONG CAY VA_i8du; chac o KHO GOC.
  kiem_ck       (CPU) 3 checkpoint seed W6B2 moi fold: cung khoa, cung hinh
  cham          (GPU, cay) LoRA-SOUP W6B2 (m_w6b2{,_s1,_s2}_f*.pt): LoRA hang 48 = [A1;A2;A3], [B1,B2,B3]/3 (dung TB ΔW), 3 dau rieng
                -> oof_ft_w6b2<GTAG>.npy (than soup + TB logit 3 dau) + _h0 (dau seed 0) + _hm (dau tron trong so);
                FT8_DOAN = 6 -> them tung seed (kiem tai lap so voi oof_ft_w6b2{,_s1,_s2}.npy)
  a1r / pb / rec / chac : nhu y_bound, bound gt_p4_w6b2m3mulcqg_<GTAG>_<s>_ns005, cache/n1211_gem_c/<GTAG>"""
import argparse, json, os, pickle, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE)))))
sys.path.insert(0, KHO)
GOC = "/data/work/longvnm/local/VoiceAudit_longvnm"
S3 = ("vft4v", "vft4vs1", "vft4vs2"); SFX = ("", "_s1", "_s2"); TAG = os.environ.get("GTAG", "x"); BND = "gt_p4_w6b2m3mulcqg_" + TAG + "_{s}_ns005"
YCD = os.path.join(KHO, "experts", "P4", "cache", "n1211_gem_c", TAG)


def nap_ck(f):
    import torch
    return [torch.load(os.path.join(KHO, "experts", "P4", "cache", "n1118_vong", "ft8", f"m_w6b2{s}_f{f}.pt"), map_location="cpu") for s in SFX]


def kiem_ck(a):
    for f in range(5):
        M = nap_ck(f); k0 = set(M[0])
        assert all(set(m) == k0 for m in M), f
        assert all(m[k].shape == M[0][k].shape for m in M for k in k0), f
        nA = sum(k.endswith(".A") for k in k0); r = {M[0][k].shape[0] for k in k0 if k.endswith(".A")}
        dif = np.mean([float((M[1][k] - M[0][k]).norm() / M[0][k].norm()) for k in k0 if k.endswith(".B")])
        print(f"fold {f}: {len(k0)} khoa ({nA} LoRA, hang {r}, dau {sum(k.startswith('H.') for k in k0)}), cung khoa + hinh 3 seed; |B1-B0|/|B0| TB {dif:.2f}", flush=True)


def soup(layers, M):
    """LoRA hang 48: A = [A_1; A_2; A_3], B = [B_1, B_2, B_3] / 3 -> B A = TB_s B_s A_s (k = al / r giu nguyen)."""
    import torch
    for n, mod in layers.named_modules():
        if hasattr(mod, "A") and hasattr(mod, "B"):
            k = "L." + n
            mod.A = torch.nn.Parameter(torch.cat([m[k + ".A"] for m in M], 0).to(mod.A.device), requires_grad=False)
            mod.B = torch.nn.Parameter(torch.cat([m[k + ".B"] for m in M], 1).to(mod.B.device) / len(M), requires_grad=False)


def cham(a):
    import copy
    import torch
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1116", "vong_1118"))
    assert (os.environ.get("FT8_K"), os.environ.get("FT8_TAM"), os.environ.get("FT8_ONLINE")) == ("6", "0.75", "1")
    import ssl_ft8 as S8
    import ssl_lon as SL
    torch.set_num_threads(2); dev = "cuda"; sau = S8.DOAN == 6.0
    T = S8.nap_tam(); N = len(T["id"]); A = T["nhom"] == "a"; n = int(A.sum()); assert A[:n].all()
    n_, P, lay = S8.truc_tuyen(T, n, dev); fold = T["fold"][:n]
    layers, head = S8.mo_hinh(dev, torch.float16); W = S8.trainable(layers, head); layers.eval(); head.eval()
    ls = copy.deepcopy(layers)                                             # ban soup (LoRA hang 48)
    ten = ["", "_h0", "_hm"] + ([f"_seed{s or '_s0'}" for s in SFX] if sau else [])
    O = {t: np.full(N, np.nan, np.float32) for t in ten}; t0 = time.time()
    for f in range(5):
        M = [{k: v.to(dev) for k, v in m.items()} for m in nap_ck(f)]; soup(ls, M)
        H = []
        for m in M + [{k: sum(mm[k] for mm in M) / 3 for k in M[0] if k.startswith("H.")}]:
            h = SL.dau(len(S8.TAKE), 1024).to(dev).eval(); h.load_state_dict({k[2:]: v for k, v in m.items() if k.startswith("H.")}); H.append(h)
        te = np.where(fold == f)[0]
        with torch.no_grad(), torch.autocast(dev, torch.float16, cache_enabled=False):
            for i in range(0, len(te), 64):
                b = te[i:i + 64]; x = lay(b); c = S8.cua_so(S8.chay_tren(ls, x), P[b]).float()
                z = [h(c).float().cpu().numpy() for h in H]
                O[""][b] = np.mean(z[:3], 0); O["_h0"][b] = z[0]; O["_hm"][b] = z[3]
                if sau:
                    for s, m in zip(SFX, M):
                        for k, v in m.items():
                            W[k].data.copy_(v)
                        O[f"_seed{s or '_s0'}"][b] = head(S8.cua_so(S8.chay_tren(layers, x), P[b]).float()).float().cpu().numpy()
        print(f"fold {f}: {len(te)} hang, {time.time() - t0:.0f}s", flush=True)
    for t in ten:
        assert not np.isnan(O[t][:n]).any(); p = os.path.join(S8.CD, f"oof_ft_w6b2{TAG}{t}.npy"); np.save(p + ".tmp.npy", O[t]); os.replace(p + ".tmp.npy", p)
    m3 = np.load(os.path.join(S8.CD, "oof_ft_w6b2m3.npy"))[:n]; s0 = np.load(os.path.join(S8.CD, "oof_ft_w6b2.npy"))[:n]
    for t in ten:
        print(f"  {TAG}{t}: corr vs m3 {np.corrcoef(O[t][:n], m3)[0, 1]:.4f}, vs seed0 {np.corrcoef(O[t][:n], s0)[0, 1]:.4f}, TB {O[t][:n].mean():.3f} (m3 {m3.mean():.3f})", flush=True)
    if sau:
        for s in SFX:
            old = np.load(os.path.join(S8.CD, f"oof_ft_w6b2{s}.npy"))[:n]; v = O[f"_seed{s or '_s0'}"][:n]
            print(f"  kiem tai lap seed{s or '_s0'}: corr {np.corrcoef(v, old)[0, 1]:.4f}, max|d| {np.abs(v - old).max():.3f}", flush=True)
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
    od = os.path.join(HERE, "out"); os.makedirs(od, exist_ok=True); md = os.path.join(od, "chac_kiem.md" if kiem else f"chac_{TAG}.md")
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
    R = {"vi": "R1", "en": "R0"}; L = ["", f"## {TAG} — bound `{BND}` + A1R + LEN, TB 3 nền (so nền chac.json)", "",
                                      "| lg | chỉ số | nền MULCQG + LEN | _y | Δ |", "|---|---|---|---|---|"]
    g = lambda lg, k, JJ: JJ[f"{lg}|5|{R[lg]}|{k}"]["tb"]  # noqa: E731
    for lg in ("vi", "en"):
        for k in ("7a", "7b", "10P4", "11P4", "4"):
            L.append(f"| {lg} | {k} | {g(lg, k, J0):.4f} | {g(lg, k, J):.4f} | {g(lg, k, J) - g(lg, k, J0):+.4f} |")
    T = {lg: (k4(B0, lg, R[lg]), k4(CH.CD, lg, R[lg])) for lg in ("vi", "en")}
    for lg in ("vi", "en"):
        L.append(f"| {lg} | tệp thật bị báo (TB 3 nền; theo nền) | {T[lg][0][0]:.1f} {T[lg][0][1]} | {T[lg][1][0]:.1f} {T[lg][1][1]} | {T[lg][1][0] - T[lg][0][0]:+.1f} |")
    s = "\n".join(L); print(s); open(md, "a", encoding="utf-8").write(s + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["kiem_ck", "cham", "a1r", "pb", "rec", "chac"]); ap.add_argument("--s", default="vft4v")
    a = ap.parse_args(); {"kiem_ck": kiem_ck, "cham": cham, "a1r": a1r, "pb": pb, "rec": rec, "chac": chac}[a.cmd](a)
