# -*- coding: utf-8 -*-
"""DAY_TB bo thuc te (lanes/P4/moi_1116/BAO_DAY_TB.md muc 5-7): harness v18.tt_bang (bao_kv, tau vi bo VSS, nen vft4v, ban FBGE_FTBE)
voi COT XOA = cot day dm<k> (dm.ra_cot tren TB logit day_ft_<tag>_<bo>.pkl, Q75 (ngon ngu, fold nguoi) cua natvi tu oof/<ra>_q75.json).
  gop  --ra dm6 --bo B ...     : TB logit cac tag (doc tu <ra>_q75.json) -> cache/n1116_thuc_te/ft/day_ft_<ra>_<bo>.pkl
  chay --ra dm6 --md M --bo .. : bang + cache/n1118_vong/tt_rows_<ra>.json
  --chi_vi (DM3V): tep en giu cot ung vien (ft8_tt.ftbe tren day_ft_w6b2m3_<bo>); gop ghi logit ung vien cho tep en"""
import argparse, json, os, pickle, sys, types
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
for p in ("experts/P4/n1116/thuc_te", "experts/P4/n1116/nen_cuc_bo", "experts/P4/n1116/vong_1118", "experts/P4/n1116/ghep_en", "experts/P4/n1116/ket_hop", "experts/P4/h6i8_v1", "experts/P4/n1122/day_tb"):
    sys.path.insert(0, os.path.join(KHO, p))
sys.path.insert(0, KHO)
TT = os.path.join(KHO, "experts", "P4", "cache", "n1116_thuc_te", "ft"); OOF = os.path.join(KHO, "experts", "P4", "oof")


def gop(a) -> None:
    tags = json.load(open(os.path.join(OOF, f"{a.ra}_q75.json")))["tags"]
    for b in a.bo:
        D = [pickle.load(open(os.path.join(TT, f"day_ft{t}_{b}.pkl"), "rb")) for t in tags]; out = {}
        U = pickle.load(open(os.path.join(TT, f"day_ft_w6b2m3_{b}.pkl"), "rb")) if a.chi_vi else {}
        import tt; tb = tt.tep_bo(b)
        for i in set(D[0]).intersection(*D[1:]):
            if a.chi_vi and str(tb[i][1].get("lang", ""))[:2] == "en":
                if i in U:
                    out[i] = np.asarray(U[i], np.float32)
                continue
            v = [np.asarray(d[i], np.float32) for d in D]; m = min(len(x) for x in v); out[i] = np.mean([x[:m] for x in v], 0).astype(np.float32)
        p = os.path.join(TT, f"day_ft_{a.ra}_{b}.pkl"); pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
        print(f"gop {a.ra} {b}: {len(out)} tep (thieu {len(D[0]) - len(out)})", flush=True)


def chay(a) -> None:
    import dm
    import bao_kv as B
    Q = json.load(open(os.path.join(OOF, f"{a.ra}_q75.json")))
    qtb = {lg: float(np.mean([Q[f"{lg}|{f}"] for f in range(5)])) for lg in ("vi", "en")}

    def ftbe(r, lang, ftd, fold, H, M):
        P = np.asarray(r["P"], np.float32)
        if ftd is None or lang not in qtb:
            return P[:, 1]
        if a.chi_vi and lang == "en":
            import ft8_tt
            return ft8_tt.ftbe(r, lang, ftd, fold, H, M)
        return dm.ra_cot(np.asarray(ftd, np.float32), Q.get(f"{lang}|{fold}", qtb[lang]))
    B.FT = types.SimpleNamespace(FD=TT, TAG=f"_{a.ra}", HSF=os.path.join(KHO, "experts", "P4", "cache", "n1116_thuc_te", "hs_ft_w6b2m3.json"), ftbe=ftbe)
    goc = B.tt.oof
    ten = a.ra + "_vft4v" if os.path.exists(os.path.join(OOF, f"{a.ra}_vft4v.pkl")) else a.ra
    B.tt.oof = lambda n: goc(ten if n == "h6ftbe_vft4v" else n)
    import v18
    v18.tt_bang(argparse.Namespace(md=a.md, ban=["FBGE_FTBE"], bo=a.bo, tag="_" + a.ra, cong=[]))


def cong(a) -> None:
    """Muc 5-7 BAO_DAY_TB (+ tep dai vi cho DM3V): tt_rows_<ra> so tt_rows_w6b2m3 (ung vien), ban FBGE_FTBE, ngon ngu dat muc 1 = --lg."""
    from scipy.stats import binomtest
    VC = os.path.join(KHO, "experts", "P4", "cache", "n1118_vong")
    O_ = ["vi thay", "vi chen", "vi xoa", "vi vu oan", "en thay", "en chen", "en xoa", "en vu oan"]
    R0 = json.load(open(os.path.join(VC, f"tt_rows_{a.nen}.json"))); R1 = json.load(open(os.path.join(VC, f"tt_rows_{a.ra}.json")))  # --nen 05/12, mac dinh w6b2m3
    keys = [k for k in R0 if k.endswith("|FBGE_FTBE") and k in R1]
    cell = lambda k, j: ((R1[k][j], R0[k][j]) if (R0[k][j] and R1[k][j] and R0[k][j][1]) else None)  # noqa: E731
    gop = {}
    for j, nm in enumerate(O_):
        a0 = a1 = n = up = dn = 0
        for k in keys:
            c = cell(k, j)
            if c:
                (x1, _), (x0, nn) = c; a0 += x0; a1 += x1; n += nn; up += x1 > x0; dn += x1 < x0
        gop[nm] = (a0, a1, n, up, dn)
    lg = a.lg; a0, a1, n, up, dn = gop[f"{lg} xoa"]; p = binomtest(up, up + dn, 0.5, alternative="greater").pvalue if up + dn else 1.0
    vu = {l: gop[f"{l} vu oan"] for l in ("vi", "en")}
    vu_ok = all(v[1] / v[2] - v[0] / v[2] <= 0.01 and v[1] / v[2] <= 0.03 for v in vu.values())
    tut = [f"{k.split('|')[0]} {nm}: {cell(k, j)[1][0]}/{cell(k, j)[1][1]} → {cell(k, j)[0][0]}/{cell(k, j)[0][1]}" for k in keys for j, nm in enumerate(O_)
           if cell(k, j) and "vu oan" not in nm and cell(k, j)[0][0] / cell(k, j)[0][1] - cell(k, j)[1][0] / cell(k, j)[1][1] < -0.02 and cell(k, j)[0][0] - cell(k, j)[1][0] < -1]
    cl, ic = cell("p4_catlang_B|FBGE_FTBE", 7), cell("p4_that_ngoai_icsi|FBGE_FTBE", 7)
    td_v, td_x = cell("p4_tepdai_dev_vi|FBGE_FTBE", 3), cell("p4_tepdai_dev_vi|FBGE_FTBE", 2)
    ok = [("5. catlang_B en vu oan ≤ 3/23, ICSI en vu oan ≤ 5/100", bool(cl and ic and cl[0][0] <= 3 and ic[0][0] <= 5), f"catlang_B {cl[1][0]}/{cl[1][1]} → {cl[0][0]}/{cl[0][1]}; ICSI {ic[1][0]}/{ic[1][1]} → {ic[0][0]}/{ic[0][1]}" if cl and ic else "thiếu ô"),
          (f"6a. gộp: xoá {lg} tăng (kiểm dấu theo ô p ≤ 0,05)", p <= 0.05 and a1 > a0, f"{a0}/{n} → {a1}/{n}, ô tăng / giảm {up}/{dn}, p {p:.3f}"),
          ("6b. gộp: vu oan mỗi ngôn ngữ tăng ≤ 1 điểm % và ≤ 3 %", vu_ok, "; ".join(f"{l} {v[0]}/{v[2]} → {v[1]}/{v[2]}" for l, v in vu.items())),
          ("7. không ô bắt nào tụt > 2 điểm % và > 1 tệp", not tut, f"{len(tut)} ô" + "".join(f"\n  - {x}" for x in tut))]
    if a.ra == "dm3v":
        ok.append(("8. tệp dài vi: vu oan tăng ≤ 1 tệp, xoá không giảm", bool(td_v and td_x and td_v[0][0] - td_v[1][0] <= 1 and td_x[0][0] >= td_x[1][0]),
                   f"vu oan {td_v[1][0]}/{td_v[1][1]} → {td_v[0][0]}/{td_v[0][1]}; xoá {td_x[1][0]}/{td_x[1][1]} → {td_x[0][0]}/{td_x[0][1]}" if td_v and td_x else "thiếu ô"))
    qua = all(o for _, o, _ in ok)
    L = ["", f"**Cổng thực tế {a.ra.upper()} (đặt trước, BAO_DAY_TB.md) − ứng viên W6B2M3** (nền vft4v, bao_kv, τ vi bỏ VSS)", ""] + \
        [f"- {k}: {v} {'✅' if o else '❌'}" for k, o, v in ok] + ["", f"⇒ **{a.ra.upper()} thực tế: {'QUA' if qua else 'TRƯỢT'}**", ""]
    open(a.md, "a", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["gop", "chay", "cong"]); ap.add_argument("--lg", default="vi"); ap.add_argument("--ra", required=True); ap.add_argument("--md"); ap.add_argument("--bo", nargs="+", default=[]); ap.add_argument("--chi_vi", action="store_true"); ap.add_argument("--nen", default="w6b2m3")
    a = ap.parse_args(); {"gop": gop, "chay": chay, "cong": cong}[a.cmd](a)
