# -*- coding: utf-8 -*-
"""WG ve (iii): bo thuc te tt_cur.py (nen hien hanh: MULCQG + A2X + A1R + LEN) + ung vien. CHAY TRONG CAY, chep (KHONG sed) canh tt_cur
vao <cay>/experts/P4/n1205/luoi_codec (tt_cur.py phai nam cung thu muc, ten tt_cur_wg.py).
  --ung w3v : sau LEN, tep vi: bo dong ranh_gioi_xoa (doan) tam <= 0,5 s mep mot dong ranh_gioi_ghep (doan) neu sigmoid(LOAI tai tam) < theta(fold)
  --ung w45 : W4 = natvi oof fbg_vft4v -> wgfbg0_vft4v (g 0); tr3_h cot 0 tep vi -> w4tt (wh + zf, g 0); kh.cot0_moi (bg) voi G_CONG 0;
              --za1 = A1R hoc tren bound W4; sau LEN, tep vi: MK1 (doi toi da 1 mep dong ghep toi dinh G6, (W, m) theo fold)
  con lai chuyen nguyen cho tt_cur (--za1 --ten --md)."""
import collections, glob, os, pickle, sys
import numpy as np
from scipy.signal import find_peaks
GOC = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, os.path.join(GOC, "experts/P4/n1205/tt_du"))
import du  # noqa: E402
TH3 = {0: 0.2, 1: 0.1, 2: 0.2, 3: 0.2, 4: 0.2}                                    # n1211/w/out/w3_cham.md (vi)
MK = {0: (2.0, 4.0), 1: (3.0, 2.0), 2: (2.0, 2.0), 3: (2.0, 4.0), 4: (2.0, 4.0)}   # n1211/w/out/w5b.md
DT, TOL = 0.02, 0.5
FT8 = os.path.join(GOC, "experts/P4/cache/n1118_vong/ft8"); FTT = os.path.join(GOC, "experts/P4/cache/n1116_thuc_te/ft")


def nap_day(tag):
    d = dict(pickle.load(open(os.path.join(FT8, f"day_ft{tag}_tatca.pkl"), "rb")))
    for b in du.BO:
        p = os.path.join(FTT, f"day_ft{tag}_{b}.pkl")
        if os.path.exists(p):
            d.update(pickle.load(open(p, "rb")))
    return d


def seg(x, via):
    from v6.natural import req_check as RC
    return x.get("via") == via and RC.is_segment(x)


def w3v(rows, lo, th, n):
    g = [x for x in rows if seg(x, "ranh_gioi_ghep")]; out = []
    for x in rows:
        if g and seg(x, "ranh_gioi_xoa"):
            c = (float(x["start"]) + float(x["end"])) / 2
            if any(min(abs(c - float(y["start"])), abs(c - float(y["end"]))) <= TOL for y in g):
                n["C"] += 1
                if 1 / (1 + np.exp(-float(lo[min(int(round(c / DT)), len(lo) - 1)]))) < th:
                    n["bo"] += 1; continue
        out.append(x)
    return out


def mk1(rows, g, W, m, n):                                                 # = n1211/w/w.py mk1 tren danh sach dong
    pk, _ = find_peaks(np.r_[-np.inf, g, -np.inf], distance=15); pk = pk - 1; tp = (pk + 0.5) * DT; out = []
    for x in rows:
        if not seg(x, "ranh_gioi_ghep"):
            out.append(x); continue
        a0, a1 = float(x["start"]), float(x["end"]); best = None
        for E, ok in ((a0, tp < a1 - 0.2), (a1, tp > a0 + 0.2)):
            sE = float(g[max(0, int((E - 0.1) / DT)):int((E + 0.1) / DT) + 1].max(initial=-np.inf))
            c = ok & (np.abs(tp - E) > TOL) & (np.abs(tp - E) <= W)
            if c.any():
                k = int(np.argmax(np.where(c, g[pk], -np.inf))); gain = float(g[pk[k]]) - sE
                if gain >= m and (best is None or gain > best[0]):
                    best = (gain, E == a0, float(tp[k]))
        n["ghep"] += 1; n["doi"] += best is not None
        out.append(x if best is None else {**x, ("start" if best[1] else "end"): best[2]})
    return out


def main():
    ung = sys.argv[sys.argv.index("--ung") + 1]; k_ = sys.argv.index("--ung"); del sys.argv[k_:k_ + 2]
    for k, v in du.ENV.items():
        os.environ.setdefault(k, v)
    if ung == "w45":
        import bao_kv as B
        import kh
        o0 = B.tt.oof; B.tt.oof = lambda n_: o0("wgfbg0_vft4v" if n_ == "fbg_vft4v" else n_)
        c0m = kh.cot0_moi

        def cot0_moi(*a, **k):
            import score as S
            g = S.G_CONG; S.G_CONG = 0.0
            try:
                return c0m(*a, **k)
            finally:
                S.G_CONG = g
        kh.cot0_moi = cot0_moi
        W4 = {}; d0 = du.doc_P

        def doc_P(bo, ghep, goc=""):
            out = d0(bo, ghep, goc)
            if ghep != "h" or goc:
                return out
            if bo not in W4:
                W4[bo] = {}
                for p in sorted(glob.glob(os.path.join(du.OUT, "w4tt", f"{bo}_f[0-9]_s*of*.pkl"))):
                    if not p.endswith("_thu.pkl"):
                        W4[bo].update(pickle.load(open(p, "rb")))
                print(f"  w4tt {bo}: {len(W4[bo])} tep vi thay cot 0", flush=True)
            for i, w in W4[bo].items():
                if i in out:
                    P = np.array(out[i]["P"], copy=True); m = min(len(P), len(w)); P[:m, 0] = w[:m]; out[i] = {**out[i], "P": P}
            return out
        du.doc_P = doc_P
    DY = nap_day("_loai" if ung == "w3v" else "_g6"); t0 = du.tt_

    def tt_(ns):
        ar = du.a2x_rows                                                    # = LEN cua tt_cur

        def a2x_rows(ctx, za1, q=0.005):
            R, T = ar(ctx, za1, q); n = collections.Counter()
            for i in list(R):
                if ctx.lang.get(i) != "vi" or not R[i]:
                    continue
                if i not in DY:
                    n["thieu_day"] += 1; continue
                d = np.asarray(DY[i], np.float64); f = int(ctx.fold[i]); n["tep"] += 1
                R[i] = w3v(list(R[i]), d, TH3[f], n) if ung == "w3v" else mk1(list(R[i]), d, *MK[f], n)
            print(f"{ung}: {dict(n)}", flush=True)
            return R, T
        du.a2x_rows = a2x_rows
        return t0(ns)
    du.tt_ = tt_
    import tt_cur_wg as tt_cur
    tt_cur.main()


if __name__ == "__main__":
    main()
