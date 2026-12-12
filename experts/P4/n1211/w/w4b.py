# -*- coding: utf-8 -*-
"""Luong W 11/12 — ban dung W4 «G0» (lanes/P4/moi_0612/BAO_W.md): cot 0 vi natvi = kh.fbg voi cong gop muon g = 0 (thay 0,1) -> MEPD.
  dung --g G --ra R   (TRONG CAY VA_i8du) -> oof/<R>_<s>.pkl (vi natvi tu ban moi, con lai tu fbgme3_<s>); g 0,1 phai tai lap fbgme3
  rec  --b B          (TRONG CAY) records A2X + A1R f03 0,5 % cho bound B_<s> -> cache/n1211_w/rec_<B>_<s>.pkl
  cham --lg vi|en     (kho goc) them LEN nhu chac.py cham (vi R1 QTH 1,0, en R0 QTH 0,995) -> experts/P4/cache/n1211_w/rec_<lg>_w4_<R>_<s>.pkl
  bang                (kho goc) G1-G4 (G2 nhanh ghep) so nen n1210_chac -> n1211/w/out/w4b.md"""
import argparse, os, pickle, sys
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path[:0] = [KHO, os.path.join(KHO, "experts/P4/n1116/ket_hop")]
S3 = ("vft4v", "vft4vs1", "vft4vs2"); TAG = dict(zip(S3, ("bg", "bg_s1", "bg_s2")))
VA = "/data/work/longvnm/local/VA_i8du/experts/P4/cache/n1211_w"                  # records cay (khong bi sed: duong tuyet doi cua cay)
BOUND = "gt_p4_w6b2m3mulcqgw4_{s}_ns005"


def dung(a):
    import kh as K
    from experts.P4 import common as C
    os.environ["M01_CD"] = K.M01
    from experts.P4.n1111.q06_rtf import thanh_vien as TV
    assert TV.A1.CD == K.M01
    u = pickle.load(open(os.path.join(K.M01, "ung.pkl"), "rb")); nm0 = TV.nap_mem; it = C.items_nat()
    vi = lambda i: i in it and it[i]["meta"].get("lang") == "vi" and it[i]["set"] in C.NAT and it[i]["cfg"] == "goc"  # noqa: E731
    for s in S3:
        w = np.load(os.path.join(K.FBCD if TAG[s] == "bg" else K.CDK, f"oof_ft_{TAG[s]}.npy"))[: len(u["id"])]
        TV.nap_mem = lambda ten, w=w: w if ten == "w2b" else nm0(ten)
        al = os.path.join(C.OOF_DIR, f"{s}h_kh.pkl")
        if not os.path.lexists(al):
            os.symlink(f"{s}h.pkl", al)
        TV.gop(f"{s}h_kh", ["wh", "zf", "w2b"], a.g, f"{a.ra}0_{s}")
    K.mep(argparse.Namespace(s=list(S3), vao=f"{a.ra}0", ra=f"{a.ra}0m", kiem=False))
    for s in S3:
        v, ref = K.oof(f"{a.ra}0m_{s}"), K.oof(f"fbgme3_{s}")
        out = {i: (v[i] if vi(i) else ref[i]) for i in ref}
        d = [float(np.abs(np.asarray(v[i], np.float32)[:, 0] - np.asarray(ref[i], np.float32)[:, 0]).max()) for i in ref if vi(i)]
        print(f"{a.ra} {s} g {a.g}: {sum(x > 1e-3 for x in d)} / {len(d)} tep vi natvi doi cot 0 so fbgme3, max|Δ| {max(d):.3e} -> {C.save_oof(f'{a.ra}_{s}', out)}", flush=True)
        for t in (f"{a.ra}0_{s}", f"{a.ra}0m_{s}"):
            os.remove(os.path.join(C.OOF_DIR, f"{t}.pkl"))
        if a.g == 0.1:
            assert max(d) < 1e-3, "g 0,1 khong tai lap fbgme3"


def rec(a):
    sys.path.insert(0, os.path.join(KHO, "experts/P4/n1126/kiem")); import on_dinh as OD
    from experts.P4 import common as C
    cd = os.path.join(C.P4, "cache", "n1211_w"); os.makedirs(cd, exist_ok=True)
    for s in S3:
        b = BOUND.format(s=s); o = OD.ghi_rec(b, OD.za1(b), f03s=(0.005,))
        d = {lg: [o[0.005][i] for i in ids] for lg, ids in o["sets"].items()}; p = os.path.join(cd, f"rec_w4_{s}.pkl")
        pickle.dump(d, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p); print(s, {lg: len(v) for lg, v in d.items()}, flush=True)


def cham(a):
    sys.path.insert(0, os.path.join(KHO, "experts/P4/n1210/chac")); import chac as CH
    CH.CD = os.path.join(KHO, "experts/P4/cache/n1211_w")
    CH.variants = lambda lg: [("w4", 1.0 if lg == "vi" else 0.995, ("R1",) if lg == "vi" else ("R0",), lambda s: os.path.join(VA, f"rec_w4_{s}.pkl"))]
    CH.cham(a)


def bang(a):
    sys.path.insert(0, os.path.join(KHO, "experts/P4/n1211/w")); import w as Wm
    NEW = {}
    for lg, R in (("vi", "R1"), ("en", "R0")):
        b = [Wm.rec(lg, s) for s in S3]; ids = [r["id"] for r in b[0]]
        n = [{r["id"]: r for r in pickle.load(open(os.path.join(KHO, f"experts/P4/cache/n1211_w/rec_{lg}_w4_{R}_{s}.pkl"), "rb"))} for s in S3]
        NEW[lg + "0"] = np.stack([Wm.CH.vec(x) for x in b]); NEW[lg] = np.stack([Wm.CH.vec([d[i] for i in ids]) for d in n])
        NEW[lg + "_real"] = np.array([r["expected"] == "01" for r in b[0]])
    L = ["## W4 bản G0 (cổng gộp muộn cột ghép vi g = 0) — thước cuối A2X + A1R học lại + LEN, TB 3 nền", ""] + Wm.bang_g(NEW, g2="10P4")
    s = "\n".join(L); print(s); open(os.path.join(KHO, "experts/P4/n1211/w/out/w4b.md"), "w", encoding="utf-8").write(s + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["dung", "rec", "cham", "bang"]); ap.add_argument("--g", type=float, default=0.0)
    ap.add_argument("--ra", default="w4g0"); ap.add_argument("--lg", default="vi"); a = ap.parse_args()
    {"dung": dung, "rec": rec, "cham": cham, "bang": bang}[a.cmd](a)
