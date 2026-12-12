# -*- coding: utf-8 -*-
"""WG ve (iii) W45: W4 (cong gop muon cot ghep vi g = 0) cho duong cham BO THUC TE (tt_cur). CHAY TRONG CAY (TT_CAY=$PWD).
  nat                          : natvi fbg (wh + zf + w2b=bg, KHONG MEPD, nhu oof fbg_vft4v ma harness doc) voi g = 0 -> oof/wgfbg0_vft4v
                                 (kiem: g = 0,1 tai lap fbg_vft4v tep vi natvi max|Δ| < 1e-3; tep khac lay nguyen fbg_vft4v)
  cot  --fold k --shard j --nshard m : tep vi cua bo thuc te (tr3_h): thanh vien wh + zf tai MOI dinh cua v = P[:, 2] (= score.cot_ghep vi),
                                 gop g 0,1 (kiem vs P[:, 0]) va g 0 -> cache/n1205_tt_du/w4tt/<bo>_f<k>_s<j>of<m>.pkl {id: cot 0 g=0 (f16)}"""
import argparse, os, pickle, sys, time
import numpy as np
GOC = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, os.path.join(GOC, "experts/P4/n1205/tt_du"))
import du  # noqa: E402  (them duong dan cay)
for k_, v_ in du.ENV.items():
    os.environ.setdefault(k_, v_)


def nat(a):
    sys.path.insert(0, os.path.join(du.CAY, "experts/P4/n1116/ket_hop")); import kh as K
    from experts.P4 import common as C
    os.environ["M01_CD"] = K.M01
    from experts.P4.n1111.q06_rtf import thanh_vien as TV
    u = pickle.load(open(os.path.join(K.M01, "ung.pkl"), "rb")); w = np.load(os.path.join(K.FBCD, "oof_ft_bg.npy"))[: len(u["id"])]
    nm0 = TV.nap_mem; TV.nap_mem = lambda ten: w if ten == "w2b" else nm0(ten); it = C.items_nat()
    vi = lambda i: i in it and it[i]["meta"].get("lang") == "vi" and it[i]["set"] in C.NAT and it[i]["cfg"] == "goc"  # noqa: E731
    al = os.path.join(C.OOF_DIR, "vft4vh_kh.pkl")
    if not os.path.lexists(al):
        os.symlink("vft4vh.pkl", al)
    ref = K.oof("fbg_vft4v")
    for g, ra in ((0.1, "wgk"), (0.0, "wgg0")):
        TV.gop("vft4vh_kh", ["wh", "zf", "w2b"], g, f"{ra}_vft4v"); v = K.oof(f"{ra}_vft4v")
        d = [float(np.abs(np.asarray(v[i], np.float32)[:, 0] - np.asarray(ref[i], np.float32)[:, 0]).max()) for i in ref if vi(i)]
        print(f"g {g}: {sum(x > 1e-3 for x in d)} / {len(d)} tep vi natvi doi cot 0 so fbg_vft4v, max|Δ| {max(d):.3e}", flush=True)
        if g == 0.1:
            assert max(d) < 1e-3, "g 0,1 khong tai lap fbg_vft4v"
        else:
            print("->", C.save_oof("wgfbg0_vft4v", {i: (v[i] if vi(i) else ref[i]) for i in ref}), flush=True)
        os.remove(os.path.join(C.OOF_DIR, f"{ra}_vft4v.pkl"))


def cot(a):
    import torch
    torch.set_num_threads(1)
    import tt
    S = tt.S; f = a.fold; (_, _), (Md, Mgd) = du.nap(f); L = []
    for b in du.bo_cua(f):
        R, tb = du.doc_P(b, "h"), tt.tep_bo(b)
        L += [(len(R[i]["P"]), b, i, R[i]["P"]) for i in R if i in tb and tb[i][2] == f and str(tb[i][1].get("lang", ""))[:2] == "vi"]
    sh, tai = [[] for _ in range(a.nshard)], np.zeros(a.nshard)
    for x in sorted(L, key=lambda x: (-x[0], x[1], x[2])):
        k = int(np.argmin(tai)); sh[k].append(x); tai[k] += x[0]
    sh = sh[a.shard][: a.n or None]; O = {}; dk, nk, t0 = 0.0, 0, time.time(); hs = Mgd["hs"]; c = hs["tv"][f]
    for n, (_, b, i, P) in enumerate(sh):
        x = S.doc_wav(tt.tep_bo(b)[i][0]); P = np.asarray(P, np.float32); c0 = P[:, 2].copy()
        D = S.P.dinh(c0); ts, ok = S.khop_bang(D, None)                    # = score.cot_ghep (vi), tach de gop hai cong tu cung thanh vien
        add = 0.5 * S.zs(S.tv_a1(Mgd, x, ts).mean(0), [c["sv"], *c["wh"]]) + 0.5 * S.zs(S.tv_zf(Mgd, x, ts).mean(0), [c["sv"], *c["zf"]])
        add = np.where(ok, add, np.nan)
        k1 = S.f16(S.gop(c0, D, add, 0.1)); d = float(np.abs(k1 - P[:, 0]).max()) if len(P) else 0.0; dk = max(dk, d); nk += d > 1e-3
        O.setdefault(b, {})[i] = S.gop(c0, D, add, 0.0).astype(np.float16)
        if n % 20 == 19:
            print(f"  {n + 1}/{len(sh)} tep, {time.time() - t0:.0f} s; kiem g 0,1 vs P[:,0]: max|Δ| {dk:.2e}, {nk} tep > 1e-3", flush=True)
    od = os.path.join(du.OUT, "w4tt"); os.makedirs(od, exist_ok=True)
    for b, v in O.items():
        du.luu(v, os.path.join(od, f"{b}_f{f}_s{a.shard}of{a.nshard}{'_thu' if a.n else ''}.pkl"))
    print(f"cot fold {f} shard {a.shard}/{a.nshard}: {len(sh)} tep vi, {time.time() - t0:.0f} s; kiem g 0,1 vs P[:,0] (tr3_h): max|Δ| {dk:.2e}, {nk} tep > 1e-3", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["nat", "cot"]); ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1); ap.add_argument("--n", type=int, default=0)
    a = ap.parse_args(); {"nat": nat, "cot": cot}[a.cmd](a)
