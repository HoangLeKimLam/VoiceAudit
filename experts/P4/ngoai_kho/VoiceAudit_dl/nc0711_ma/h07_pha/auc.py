# bang AUC tu rows.json: duong = moc that, am = cho ngung tu nhien tren tep that cung ngon ngu (cung dieu kien)
import json, os, collections
import numpy as np
from sklearn.metrics import roc_auc_score

R = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rows.json")))
K = ["tpe_all", "tpe_low", "tpe_high", "mgd", "pa", "hf"]


def auc(pos, neg, k):
    if len(pos) < 5 or len(neg) < 5:
        return float("nan")
    y = [1] * len(pos) + [0] * len(neg)
    return roc_auc_score(y, [r[k] for r in pos] + [r[k] for r in neg])


def line(name, pos, neg):
    has = np.mean([r["n_all"] > 0 for r in pos]) if pos else float("nan")
    hasn = np.mean([r["n_all"] > 0 for r in neg]) if neg else float("nan")
    tpe_t = [r for r in pos if r["n_all"] > 0]; tpe_n = [r for r in neg if r["n_all"] > 0]
    s = f"| {name} | {len(pos)} / {len(neg)} | " + " | ".join(f"{auc(pos, neg, k):.2f}" for k in K)
    s += f" | {has:.0%} / {hasn:.0%} | {auc(tpe_t, tpe_n, 'tpe_all'):.2f} (n {len(tpe_t)}/{len(tpe_n)}) | {np.median([r['edb'] for r in pos]) if pos else float('nan'):.0f} / {np.median([r['edb'] for r in neg]) if neg else float('nan'):.0f} |"
    print(s)


print("| tap duong | n duong / am | TPE | TPE<150Hz | TPE>150Hz | MGD | PA | HF>3,4k | co tone (duong/am) | TPE chi khi co tone | dB so p90 (duong/am) |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for lang in ("vi", "en"):
    b = "natvi" if lang == "vi" else "naten"
    neg = [r for r in R if r["bo"] == b and r["grp"] == "nguyen_ban" and r["y"] == 0]
    for grp in ("xoa_loi", "xoa_loi_ky", "xoa_loi_vung", "ghep_thay", "ghep_thay_ky"):
        pos = [r for r in R if r["bo"] == b and r["grp"] == grp and r["y"] == 1]
        line(f"{lang} {grp}", pos, neg)
        if grp == "xoa_loi":
            for f in (0, 5, 20):
                line(f"{lang} {grp} fade {f}", [r for r in pos if round(r["fade"] or 0) == f], neg)
    pos_in = [r for r in R if r["bo"] == b and r["grp"] == "xoa_loi" and r["y"] == 0]
    line(f"{lang} (am = ngung trong chinh tep sua, xoa_loi)", [r for r in R if r["bo"] == b and r["grp"] == "xoa_loi" and r["y"] == 1], pos_in)
    xk = [r for r in R if r["bo"] == "xoakhop" and r["lang"] == lang and r["y"] == 1]
    line(f"{lang} xoakhop xoa", [r for r in xk if r["typ"] == "xoa"], neg)
    line(f"{lang} xoakhop ghep", [r for r in xk if r["typ"] == "ghep"], neg)
    cv = [r for r in R if r["bo"] == "xoakhop" and r["lang"] == lang and r["typ"] == "cungvitri"]
    line(f"{lang} xoakhop xoa vs CUNG VI TRI tep goc", [r for r in xk if r["typ"] == "xoa"], [r for r in cv if r["grp"].endswith("xoa_loi")])
conds = sorted({r["grp"].split(":")[0] for r in R if r["bo"].startswith("p4_dieukien")})
for c in conds:
    pos = [r for r in R if r["bo"].startswith("p4_dieukien") and r["grp"] == c + ":xoa_loi" and r["y"] == 1]
    neg = [r for r in R if r["bo"].startswith("p4_dieukien") and r["grp"] == c + ":nguyen_ban" and r["y"] == 0]
    line(f"{c} xoa_loi (vi+en)", pos, neg)
