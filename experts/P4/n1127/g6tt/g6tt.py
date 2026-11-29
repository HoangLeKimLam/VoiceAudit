# -*- coding: utf-8 -*-
"""27/11 (lanes/P4/moi_1116/BAO_G6TT.md, CONTEXT #434): BO THUC TE cho cot ghep G6NT (G6N thay bg trong fbg / fbge), cot xoa ung vien W6B2M3.
Ban sao logic v18.tt_bang (FBGE_FTBE) — khong sua ma goc — chi doi thanh vien gop muon cot ghep tu LoRA bg sang LoRA G6N (_g6n, C1 22/11):
  vi: kh.cot0_moi(nen, TR3, diem day G6N tai dinh, kh.hang_so(OOF G6N));  en: S.gop(c0, dinh, LAM * zs(diem day G6N, GE.hs_en(OOF G6N)), 0,1).
  kiem          : dung lai cot 0 vi natvi bang cot0_moi + OOF G6N, so oof/fbg3_g6nt_vft4v (phai khop, nhu kh.kiem cho bg) -> dung neu lech
  chay --md M --bo ... : harness bao_kv, ban G6NT_FTBE (natvi = fbge3_g6nt_vft4v cot 0 + h6w6b2m3_vft4v cot 1) -> cache/n1118_vong/tt_rows_g6nt.json
  can: cache/n1116_thuc_te/ft/day_ft_g6n_<bo>.pkl (ft8_tt.py day, FT_TAG=_g6n)"""
from __future__ import annotations

import argparse, json, os, pickle, re, sys
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
for p in ("", "experts/P4/h6i8_v1", "experts/P4/n1116/ket_hop", "experts/P4/n1116/ghep_en", "experts/P4/n1116/thuc_te", "experts/P4/n1116/nen_cuc_bo",
          "experts/P4/n1116/vong_1118", "experts/P4/n1122/g6"):
    sys.path.insert(0, os.path.join(KHO, p))
import kh as K  # noqa: E402
os.environ["M01_CD"] = K.M01
import ge as GE  # noqa: E402
import score as S  # noqa: E402
from experts.P4 import common as C  # noqa: E402
TT = os.path.join(C.P4, "cache", "n1116_thuc_te", "ft"); VONG = os.path.join(C.P4, "cache", "n1118_vong"); BAN = "G6NT_FTBE"


def g6n_vec():
    import g6
    g6.BAN0 = "g6nt"; n = len(GE.tab()["id"]); g, _ = g6.g6_hang(n); return g


def kiem(a) -> None:
    w = g6n_vec(); u = pickle.load(open(os.path.join(K.M01, "ung.pkl"), "rb")); H = K.hang_so(w)
    key = {(i, int(t)): k for k, (i, t) in enumerate(zip(u["id"], u["t"]))}; items = C.items_nat()
    vh, tr, ref = K.oof("vft4vh"), K.oof("h32tr3_vft4v"), K.oof("fbg3_g6nt_vft4v"); d = []
    for i in ref:
        it = items.get(i)
        if not (it and it["meta"].get("lang") == "vi" and it["set"] in C.NAT and it["cfg"] == "goc"):
            continue
        def w_at(D, i=i):
            ks = [next((key[(i, int(t) + e)] for e in (0, 1, -1, 2, -2) if (i, int(t) + e) in key), None) for t in D]
            return np.array([w[k] if k is not None else np.nan for k in ks])
        c0, cu = np.asarray(vh[i], np.float32)[:, 0], np.asarray(tr[i], np.float32)[:, 0]; m = min(len(c0), len(cu))
        nw = K.cot0_moi(c0[:m], cu[:m], w_at, H[it["fold"]]).astype(np.float16).astype(np.float32)
        d.append(float(np.abs(nw - np.asarray(ref[i], np.float32)[:m, 0]).max()))
    d = np.array(d); print(f"kiem G6NT vi: {len(d)} tep, max|Δ| {d.max():.2e}, tep lech > 1e-3: {(d > 1e-3).sum()}", flush=True)
    assert (d > 1e-3).mean() < 0.01, "cot0_moi + OOF G6N KHONG tai lap fbg3_g6nt -> dung"


def chay(a) -> None:
    import bao_kv as B
    import ft8_tt
    import tt
    B.FT = ft8_tt
    goc_oof = B.tt.oof
    B.tt.oof = lambda n: goc_oof("h6w6b2m3_vft4v" if n == "h6ftbe_vft4v" else n)
    nat0, diem0 = B.nat, B.bo_diem
    w = g6n_vec(); Hvi = K.hang_so(w); Hen = GE.hs_en(w, "vft4vh")[0]

    def nat_(ban):
        if ban != BAN:
            return nat0(ban)
        g, x = K.oof("fbge3_g6nt_vft4v"), K.oof("h6w6b2m3_vft4v"); out = {}
        for i in g:
            p, q = np.asarray(g[i], np.float32)[:, 0], np.asarray(x[i], np.float32)[:, 1]; m = min(len(p), len(q)); out[i] = np.c_[p[:m], q[:m]]
        return out

    def bo_diem(ban, bo):
        if ban != BAN:
            return diem0(ban, bo)
        P, R, tb = diem0("FTBE", bo), tt.gop_bo(bo), tt.tep_bo(bo)
        pw = os.path.join(TT, f"day_ft_g6n_{bo}.pkl"); W = pickle.load(open(pw, "rb")) if os.path.exists(pw) else {}; thieu = 0
        for i in P:
            if i not in W:
                thieu += 1; continue
            r = np.asarray(R[i]["P"], np.float32); wd = np.asarray(W[i], np.float32); f = tb[i][2]; lg = str(tb[i][1].get("lang", ""))[:2]
            at = lambda D, wd=wd: np.array([wd[min(int(t), len(wd) - 1)] for t in D], np.float64)  # noqa: E731
            if lg == "vi":
                c = K.cot0_moi(r[:, 2], r[:, 0], at, Hvi[f])
            else:
                c0 = r[:, 0].copy(); D = S.P.dinh(c0); c = S.gop(c0, D, GE.LAM * S.zs(at(D), Hen[f]), 0.1)
            m = min(len(c), len(P[i])); P[i][:m, 0] = c[:m]
        if thieu:
            print(f"  CANH BAO {bo}: thieu diem day G6N {thieu} tep -> giu cot 0 TR3", flush=True)
        return P
    B.nat, B.bo_diem = nat_, bo_diem
    md = os.path.join(KHO, a.md); sys.argv = ["bao_kv.py", "--ban", BAN, "--md", md, "--bo", *a.bo]; B.main()
    rows = {}
    for ln in open(md, encoding="utf-8"):
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c) == 11 and c[1] == BAN:
            rows[(c[0], c[1])] = [tuple(map(int, m.groups())) if (m := re.match(r"(\d+)/(\d+)=", x)) else None for x in c[3:]]
    json.dump({f"{k[0]}|{k[1]}": v for k, v in rows.items()}, open(os.path.join(VONG, "tt_rows_g6nt.json"), "w")); print(len(rows), "dong ->", "tt_rows_g6nt.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["kiem", "chay"]); ap.add_argument("--md", default=""); ap.add_argument("--bo", nargs="+", default=[])
    a = ap.parse_args(); {"kiem": kiem, "chay": chay}[a.cmd](a)
