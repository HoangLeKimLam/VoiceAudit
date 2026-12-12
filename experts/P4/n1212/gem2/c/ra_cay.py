# -*- coding: utf-8 -*-
"""GEM2-C RA — phan CHAY TRONG CAY VA_i8du (sed KHO -> cay). Thanh vien w2b vi = oof_ft_ra* (cache/n1212_gem2_c/ra, chep vao cay bang bash).
  w4   : = w4b.dung --g 0 voi TAG {vft4v: ra, vft4vs1: ra_s1, vft4vs2: ra_s2} -> oof/w4ra_<s>.pkl (vi natvi moi, con lai fbgme3)
  nat  : = w4tt.nat g 0 voi w = oof_ft_ra -> oof/wgra0_vft4v.pkl (vi natvi moi, con lai fbg_vft4v); KHONG MEPD (nhu wgfbg0)
  tt --za1 Z --ten T --md M : = tt_wg.py --ung w45, chi thay: fbg_vft4v -> wgra0_vft4v; hang so + diem day bg -> ra (thu muc ra_tt)"""
import argparse, os, pickle, sys
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
RD = os.path.join(KHO, "experts/P4/cache/n1212_gem2_c/ra"); TTD = os.path.join(KHO, "experts/P4/cache/n1212_gem2_c/ra_tt")
sys.path[:0] = [KHO, os.path.join(KHO, "experts/P4/n1116/ket_hop")]
CMD = sys.argv[1]; del sys.argv[1]


def w4():
    sys.path.insert(0, os.path.join(KHO, "experts/P4/n1211/w"))
    import kh, w4b
    kh.CDK = RD; w4b.TAG = {"vft4v": "ra", "vft4vs1": "ra_s1", "vft4vs2": "ra_s2"}
    w4b.dung(argparse.Namespace(g=0.0, ra="w4ra"))


def nat():
    import kh as K
    from experts.P4 import common as C
    os.environ["M01_CD"] = K.M01
    from experts.P4.n1111.q06_rtf import thanh_vien as TV
    u = pickle.load(open(os.path.join(K.M01, "ung.pkl"), "rb")); w = np.load(os.path.join(RD, "oof_ft_ra.npy"))[: len(u["id"])]
    nm0 = TV.nap_mem; TV.nap_mem = lambda ten: w if ten == "w2b" else nm0(ten); it = C.items_nat()
    vi = lambda i: i in it and it[i]["meta"].get("lang") == "vi" and it[i]["set"] in C.NAT and it[i]["cfg"] == "goc"  # noqa: E731
    al = os.path.join(C.OOF_DIR, "vft4vh_kh.pkl")
    if not os.path.lexists(al):
        os.symlink("vft4vh.pkl", al)
    TV.gop("vft4vh_kh", ["wh", "zf", "w2b"], 0.0, "wgra0x_vft4v"); v, ref = K.oof("wgra0x_vft4v"), K.oof("wgfbg0_vft4v")
    d = [float(np.abs(np.asarray(v[i], np.float32)[:, 0] - np.asarray(ref[i], np.float32)[:, 0]).max()) for i in ref if vi(i)]
    print(f"wgra0: {sum(x > 1e-3 for x in d)} / {len(d)} tep vi natvi doi cot 0 so wgfbg0_vft4v (bg), max|Δ| {max(d):.3e}", flush=True)
    print("->", C.save_oof("wgra0_vft4v", {i: (v[i] if vi(i) else ref[i]) for i in ref}), flush=True)
    os.remove(os.path.join(C.OOF_DIR, "wgra0x_vft4v.pkl"))


def tt():
    sys.path.insert(0, os.path.join(KHO, "experts/P4/n1205/luoi_codec"))
    import tt_wg, bao_kv as B, kh
    kh.FBCD = kh.CDK = TTD                                                   # ra_tt/oof_ft_bg.npy = oof_ft_ra; day_ft_bg_<bo>.pkl = day_ft_ra_<bo>
    o = B.tt.oof; B.tt.oof = lambda n_, o=o: o("wgra0_vft4v" if n_ == "wgfbg0_vft4v" else n_)
    sys.argv[1:1] = ["--ung", "w45"]; tt_wg.main()


if __name__ == "__main__":
    {"w4": w4, "nat": nat, "tt": tt}[CMD]()
