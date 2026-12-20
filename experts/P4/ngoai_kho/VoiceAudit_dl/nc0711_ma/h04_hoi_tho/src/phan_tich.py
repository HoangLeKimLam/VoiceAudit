"""Phan tich probe_n600.pkl: AUC muc khoang ngung, bat o nguong vu oan tep (max qua khoang ngung tep that), bo sung voi verify_v1."""
import collections, json, os, pickle, sys
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

BASE = "/data/work/longvnm/local/VoiceAudit_longvnm"
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out")
r = pickle.load(open(os.path.join(OUT, "probe_n600.pkl"), "rb"))
F = ["ldur", "pct", "zl", "exc", "frac", "stepE", "stepH"]
neg = r["neg"]
pos = collections.defaultdict(list)
for p in r["pos"]:
    pos[(p["kind"], p["lang"])].append(p)


def negs(lang, novss):
    return [n for n in neg if n["lang"] == lang and (not novss or n["src"] != "vss")]


def filemax(rows, f, sgn):
    d = collections.defaultdict(lambda: -np.inf)
    for n in rows:
        d[n["id"]] = max(d[n["id"]], sgn * n[f])
    return np.array(list(d.values()))


# huong cua moi dac trung (dau AUC tren xoa_nguoi_cung)
print("== so khoang ngung that:", {l: (len(negs(l, 0)), len({n['id'] for n in negs(l, 0)})) for l in ("vi", "en")})
lines = []
for (k, lang), P in sorted(pos.items()):
    N = negs(lang, novss=True)
    inp = [p for p in P if p.get("inpause", True) and "dur" in p]
    row = [k, lang, len(P), f"{len(inp) / len(P):.2f}"]
    for f in F:
        y = np.r_[np.ones(len(inp)), np.zeros(len(N))]
        s = np.r_[[p[f] for p in inp], [n[f] for n in N]]
        a = roc_auc_score(y, s) if len(inp) > 5 else np.nan
        sgn = 1 if a >= 0.5 else -1
        fm = filemax(N, f, sgn)
        th = {q: np.quantile(fm, q) for q in (0.995, 0.95)}
        cat = {q: np.mean([sgn * p[f] > th[q] if (p.get("inpause", True) and "dur" in p) else False for p in P]) for q in th}
        row.append(f"{a:.2f}|{100 * cat[0.995]:.0f}|{100 * cat[0.95]:.0f}")
    lines.append(row)
print("kind lang n inpause | per feature: AUC | %bat@vu_oan_tep0.5% | %bat@5%   (neg = khoang ngung tep that cung ngon ngu, khong VSS)")
print("cols:", F)
for l in lines:
    print(" ".join(map(str, l)))

# ket hop: hoi quy logistic theo fold tep (nhom = id tep goc), tren xoa_nguoi_* + chen_nguoi vs tep that
print("\n== ket hop logistic (7 dac trung), CV 5 nhom theo id tep goc")
for lang in ("vi", "en"):
    N = negs(lang, True)
    for grp in (("xoa_nguoi_cung", "xoa_nguoi_fade10", "xoa_nguoi_khop"), ("chen_nguoi",), ("khop_xoa_loi",), ("khop_ghep_thay", "khop_ghep_chen"), ("nhom_xoa_loi", "nhom_xoa_loi_ky")):
        P = [p for g in grp for p in pos.get((g, lang), []) if p.get("inpause", True) and "dur" in p]
        allP = sum(len(pos.get((g, lang), [])) for g in grp)
        if len(P) < 10:
            continue
        X = np.array([[d[f] for f in F] for d in P + N]); y = np.r_[np.ones(len(P)), np.zeros(len(N))]
        ids = [d["id"] for d in P + N]
        u = sorted(set(ids)); fo = {i: hash(i) % 5 for i in u}
        g = np.array([fo[i] for i in ids]); s = np.zeros(len(y))
        for k in range(5):
            tr, te = g != k, g == k
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            m = LogisticRegression(C=1.0, max_iter=500, class_weight="balanced").fit((X[tr] - mu) / sd, y[tr])
            s[te] = m.decision_function((X[te] - mu) / sd)
        sN = s[len(P):]; fm = collections.defaultdict(lambda: -np.inf)
        for d, v in zip(N, sN):
            fm[d["id"]] = max(fm[d["id"]], v)
        fm = np.array(list(fm.values()))
        sp = s[:len(P)]
        print(lang, "+".join(grp), f"n_pause={len(P)}/{allP}", f"AUC={roc_auc_score(y, s):.3f}",
              *(f"bat@{q}={np.sum(sp > np.quantile(fm, q)) / allP:.3f}" for q in (0.995, 0.99, 0.95)))

# bo sung voi verify_v1 tren noi khop (fcombo OOF) va xoa nhom (oof_verify_v1)
print("\n== bo sung voi verify_v1 (diem max +-0,5 s quanh moc)")
vo = pickle.load(open(os.path.join(BASE, "experts/P4/verify_v1/oof_verify_v1.pkl"), "rb"))
xk = pickle.load(open(os.path.join(BASE, "experts/P4/oof/fcombo_p4_xoakhop_mophong.pkl"), "rb"))
man = {e["id"]: e for s in ("natvi", "naten") for e in json.load(open(os.path.join(BASE, "data_labels/v6", s, "manifest.json"))) if e["cfg"] == "goc"}
th = {}
for lang in ("vi", "en"):
    ids = [i for i, e in man.items() if e["kind"] == "nguyen_ban" and e["meta"]["lang"] == lang and i in vo]
    for c in (0, 1):
        th[(lang, c)] = np.quantile([float(np.max(vo[i][:, c])) for i in ids], 0.995)
print("nguong verify_v1 (gop fold, xap xi ns3):", {k: round(float(v), 4) for k, v in th.items()})
for lang in ("vi", "en"):
    N = negs(lang, True)
    for grp, src, c in ((("khop_xoa_loi",), xk, 1), (("khop_ghep_thay", "khop_ghep_chen"), xk, 0), (("nhom_xoa_loi", "nhom_xoa_loi_ky"), vo, 1)):
        P = [p for g in grp for p in pos.get((g, lang), [])]
        vs, pf = [], []
        for p in P:
            a = src.get(p["id"])
            if a is None:
                continue
            t = int(p["joint"] / 0.02)
            vs.append(float(np.max(a[max(0, t - 25):t + 26, c]))); pf.append(p)
        vs = np.array(vs); hit_v = vs > th[(lang, c)]
        for f, sgn in (("ldur", 1), ("pct", 1), ("exc", -1)):
            fm = filemax(N, f, sgn); t995 = np.quantile(fm, 0.995); t95 = np.quantile(fm, 0.95)
            hp = np.array([("dur" in p) and sgn * p[f] > t995 for p in pf]); hp5 = np.array([("dur" in p) and sgn * p[f] > t95 for p in pf])
            print(lang, "+".join(grp), f, f"n={len(pf)} verify={hit_v.mean():.3f} pause@0.5%={hp.mean():.3f} OR={np.mean(hit_v | hp):.3f}",
                  f"| pause@5%={hp5.mean():.3f} trong so verify bo sot={hp5[~hit_v].mean() if (~hit_v).any() else np.nan:.3f}")
