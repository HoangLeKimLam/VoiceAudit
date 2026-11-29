# -*- coding: utf-8 -*-
"""k02_vang cong fold 0 (sau khi hoc): so FT <tag> voi FT-4v CUNG fold 0, tang fuse1' (0,5 logit FT + 0,5 logit TCN-reg, nhu ft3_ghep; CHUA verify).
Nguong = phan vi 1 - Q max diem tep THAT kho natvi / naten fold 0 cung ngon ngu (ca hai arm deu OOF tren fold 0). Bat tep = do_dieu_kien.cham_tep.
Cot: goc / vang03 / vang06 / vang10 / chong (chong = vang06 + on 25 + opus, xem k03). Vu oan: tep that p4_dieukien moi dk + ICSI fold 0.
DAT khi ca ba:
  G1 vang03 + chong, ghep (thay + chen, gop vi + en): bat k02 >= 1,5 x ft4v VA >= +4 tep, HOAC trung vi fuse1' tai moc >= ft4v + 0,10
  G2 goc: ghep moi ngon ngu va xoa gop khong tut > 3 diem %
  G3 vu oan: ICSI fold 0 va tep that dk (moi dk) khong tang > 3 diem %
  .venv/bin/python experts/P4/n1011/k02_vang/gate_k02.py --tag k02vr [--ref ft4v]   -> experts/P4/cache/n1011_k02_vang/gate_<tag>.md + .ok / .bai"""
import argparse
import collections
import json
import os
import pickle
import sys

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
import numpy as np  # noqa: E402

from experts.P4 import common as C  # noqa: E402
from experts.P4 import do_dieu_kien as DK  # noqa: E402
from experts.P4 import ft3_ghep as G  # noqa: E402

OUTD = os.path.join(KHO, "experts", "P4", "cache", "n1011_k02_vang")
CONDS = ("goc", "vang03", "vang06", "vang10", "chong")


def fuse(f1: dict, ft2: dict, ft: dict) -> dict:
    return {i: G.ghep(f1[i], ft2[i], ft[i]).astype(np.float32) for i in ft if i in f1 and i in ft2}


def nap(tag: str, bo: str) -> dict:
    p = os.path.join(C.OOF_DIR, f"ft_{tag}_f0_{bo}.pkl")
    return pickle.load(open(p, "rb")) if os.path.exists(p) else {}


def do(tag: str) -> dict:
    nat = pickle.load(open(os.path.join(KHO, ".tmp_v6", "cache", f"boundary_oof_{tag}_f0.pkl"), "rb"))
    f1n, f2n = C.fuse1(), pickle.load(open(os.path.join(KHO, ".tmp_v6", "cache", "boundary_oof_ft2_f0.pkl"), "rb"))
    S = fuse(f1n, f2n, nat)
    S.update(fuse(pickle.load(open(os.path.join(C.OOF_DIR, "fuse1_p4_dieukien.pkl"), "rb")), nap("ft2", "p4_dieukien"), nap(tag, "p4_dieukien")))
    bo = "p4_that_ngoai_icsi"                                          # ICSI khong co tep fold 0 -> cham_ngoai.py cham MOI tep bang model fold 0
    pi = os.path.join(OUTD, f"ft_{tag}_f0_{bo}_all.pkl")
    if os.path.exists(pi):
        S.update(fuse(pickle.load(open(os.path.join(C.OOF_DIR, f"fuse1_{bo}.pkl"), "rb")), G.nap_fold("ft2", bo), pickle.load(open(pi, "rb"))))
    items = C.items_nat()
    real = {i: it["meta"]["lang"] for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and it["real"] and it["fold"] == 0 and i in S}
    th = {lg: tuple(float(np.quantile([S[i][:, c].max() for i, l in real.items() if l == lg], 1 - DK.Q)) for c in (0, 1)) for lg in ("vi", "en")}
    dk = json.load(open(os.path.join(C.BASE, "data_labels", "v6", "p4_dieukien", "manifest.json"), encoding="utf-8"))
    agg, lev, seen = collections.defaultdict(lambda: [0, 0]), collections.defaultdict(list), set()
    for r in dk:
        cond = r["id"][:-len(r["src"]) - 1].split("_", 1)[1]
        if cond not in CONDS or C.D.person_fold(r["meta"]) != 0:
            continue
        lg, op = r["meta"]["lang"], DK.op_of(r["kind"])
        o = "ghep" if op in ("thay", "chen") else op
        for cc, i in (("goc", r["src"]), (cond, r["id"])):
            if i not in S or i in seen:                                # tep goc lap lai moi dk -> dem mot lan
                continue
            seen.add(i)
            bat, bao = DK.cham_tep(S[i], th[lg], r["meta"])
            a = agg[(cc, lg, o)]; a[1] += 1; a[0] += bool(bao if o == "that" else bat)
            if o == "ghep":
                for j in C.joints2(r["meta"])[0]:
                    j = int(round(j / C.D.DT)); lev[cc].append(float(S[i][max(0, j - 3):j + 4, 0].max()))
    icsi = json.load(open(os.path.join(C.BASE, "data_labels", "v6", "p4_that_ngoai_icsi", "manifest.json"), encoding="utf-8"))
    ic = [r for r in icsi if r["id"] in S]
    agg[("icsi", "en", "that")] = [sum(bool(DK.cham_tep(S[r["id"]], th["en"], r["meta"])[1]) for r in ic), len(ic)]
    return {"agg": dict(agg), "lev": {k: float(np.median(v)) for k, v in lev.items()}, "th": th}


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--ref", default="ft4v"); a = ap.parse_args()
    R = {t: do(t) for t in (a.ref, a.tag)}
    r = lambda t, k: (lambda v: v[0] / v[1] if v[1] else float("nan"))(R[t]["agg"].get(k, [0, 0]))
    L = [f"# k02 cong fold 0 — {a.tag} vs {a.ref} (fuse1', chua verify; nguong tep that kho fold 0, Q {DK.Q})", "",
         f"nguong (ghep, xoa): {a.ref} {R[a.ref]['th']} · {a.tag} {R[a.tag]['th']}", "",
         "| dk | " + " | ".join(f"{lg} {o}" for lg in ("vi", "en") for o in ("ghep", "xoa", "that")) + " | trung vi fuse1' tai moc ghep |", "|---" * 8 + "|"]
    for c in CONDS:
        cells = []
        for lg in ("vi", "en"):
            for o in ("ghep", "xoa", "that"):
                v = [R[t]["agg"].get((c, lg, o), [0, 0]) for t in (a.ref, a.tag)]
                cells.append(" → ".join(f"{k}/{n}" for k, n in v))
        L.append(f"| {c} | " + " | ".join(cells) + f" | {R[a.ref]['lev'].get(c, float('nan')):.3f} → {R[a.tag]['lev'].get(c, float('nan')):.3f} |")
    L.append(f"| ICSI f0 (vu oan) | {R[a.ref]['agg'][('icsi', 'en', 'that')]} → {R[a.tag]['agg'][('icsi', 'en', 'that')]} |")
    # cong
    k = lambda t: sum(R[t]["agg"].get((c, lg, "ghep"), [0, 0])[0] for c in ("vang03", "chong") for lg in ("vi", "en"))
    k0, k1 = k(a.ref), k(a.tag)
    lv = [R[t]["lev"].get("vang03", 0) for t in (a.ref, a.tag)]
    g1 = (k1 >= 1.5 * k0 and k1 >= k0 + 4) or lv[1] >= lv[0] + 0.10
    xo = lambda t: (lambda v: v[0] / max(v[1], 1))([sum(R[t]["agg"].get(("goc", lg, "xoa"), [0, 0])[q] for lg in ("vi", "en")) for q in (0, 1)])
    g2 = all(r(a.tag, ("goc", lg, "ghep")) >= r(a.ref, ("goc", lg, "ghep")) - 0.03 for lg in ("vi", "en")) and xo(a.tag) >= xo(a.ref) - 0.03
    khong_tang = lambda q: not (r(a.tag, q) > r(a.ref, q) + 0.03)                # nan (khong co tep) -> khong chan
    g3 = khong_tang(("icsi", "en", "that")) and all(khong_tang((c, lg, "that")) for c in CONDS[1:] for lg in ("vi", "en"))   # goc 'that' = chinh tap dat nguong -> bo
    ok = g1 and g2 and g3
    L += ["", f"G1 vang03 + chong ghep: {k0} → {k1} tep, trung vi tai moc vang03 {lv[0]:.3f} → {lv[1]:.3f}: {'dat' if g1 else 'BAI'}",
          f"G2 goc khong tut > 3 diem: {'dat' if g2 else 'BAI'} · G3 vu oan khong tang > 3 diem: {'dat' if g3 else 'BAI'}",
          f"**Cong fold 0: {'DAT' if ok else 'BAI'}**"]
    md = "\n".join(L) + "\n"
    os.makedirs(OUTD, exist_ok=True)
    open(os.path.join(OUTD, f"gate_{a.tag}.md"), "w", encoding="utf-8").write(md)
    open(os.path.join(OUTD, f"gate_{a.tag}.{'ok' if ok else 'bai'}"), "w").write(md)
    print(md)


if __name__ == "__main__":
    main()
