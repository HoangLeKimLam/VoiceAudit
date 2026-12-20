# vong 2: doi chung KHOP NANG LUONG (luoi 100 ms tren tep that) + gia tri THEM cua pha tren nen bien do (logistic, CV theo tep)
import json, os, random, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe import B, load, feats_file, at, joints
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

OUT = os.path.dirname(os.path.abspath(__file__))


def run():
    random.seed(11)
    man = {b: json.load(open(f"{B}/data_labels/v6/{b}/manifest.json")) for b in ("natvi", "naten", "p4_xoakhop_mophong")}
    rows = []
    for b in ("natvi", "naten"):
        m = [r for r in man[b] if r["cfg"] == "goc" and not r["meta"].get("lockbox")]
        for kind, n in (("nguyen_ban", 100), ("xoa_loi", 100), ("xoa_loi_ky", 60)):
            for r in random.sample([r for r in m if r["kind"] == kind], n):
                F = feats_file(load(r)); dur = F["n"] / 16000
                pts = [(j[0], 1, j[1], j[2]) for j in joints(r["meta"])] if kind != "nguyen_ban" else \
                      [(t, 0, "luoi", None) for t in np.arange(0.5, dur - 0.5, 0.1)]
                for t, y, typ, fd in pts:
                    q = at(F, t)
                    if q: rows.append(dict(q, id=r["id"], bo=b, grp=kind, lang=r["meta"]["lang"], y=y, typ=typ, fade=fd))
    idx = {r["id"]: r for b in ("natvi", "naten") for r in man[b]}
    for r in man["p4_xoakhop_mophong"]:
        if r["kind"] != "xoa_loi":
            continue
        F = feats_file(load(r)); h = idx.get(r["meta"]["host_file"]); Fh = feats_file(load(h)) if h else None
        for j in joints(r["meta"]):
            q = at(F, j[0])
            if q: rows.append(dict(q, id=r["id"], bo="xoakhop", grp="xoa_loi", lang=r["meta"]["lang"], y=1, typ="xoa", fade=j[2]))
            if Fh is not None:
                q = at(Fh, j[0])
                if q: rows.append(dict(q, id=r["id"], bo="xoakhop", grp="cungvitri", lang=r["meta"]["lang"], y=0, typ="cungvitri", fade=None))
    json.dump(rows, open(f"{OUT}/rows2.json", "w"))
    return rows


FE = ["tpe_all", "mgd", "pa", "hf"]


def matched(pos, pool, k=5, rng=np.random.default_rng(0)):
    e = np.array([r["edb"] for r in pool]); out = []
    for p in pos:
        d = np.abs(e - p["edb"]); c = np.where(d <= 1.5)[0]
        if len(c) == 0: c = np.argsort(d)[:k]
        out += [pool[i] for i in rng.choice(c, k, replace=len(c) < k)]
    return out


def cv_auc(rows, cols):
    X = np.array([[r[c] for c in cols] for r in rows]); y = np.array([r["y"] for r in rows]); g = [r["id"] for r in rows]
    p = cross_val_predict(LogisticRegression(max_iter=2000, C=1.0), (X - X.mean(0)) / (X.std(0) + 1e-9), y, cv=GroupKFold(5), groups=g, method="predict_proba")[:, 1]
    return roc_auc_score(y, p)


def report(rows):
    print("| tap duong (am = tep that KHOP nang luong) | n | " + " | ".join(FE) + " | CV: edb+hf | CV: edb+hf+pha (tpe,n_tone,mgd,pa) |")
    print("|---|---|" + "---|" * (len(FE) + 2))
    for lang, b in (("vi", "natvi"), ("en", "naten")):
        pool = [r for r in rows if r["bo"] == b and r["grp"] == "nguyen_ban"]
        for grp, sel in (("xoa_loi", lambda r: True), ("xoa_loi fade 0", lambda r: round(r["fade"] or 0) == 0),
                         ("xoa_loi fade 20", lambda r: round(r["fade"] or 0) == 20), ("xoa_loi_ky", lambda r: True)):
            g0 = grp.split()[0]
            pos = [r for r in rows if r["bo"] == b and r["grp"] == g0 and r["y"] == 1 and sel(r)]
            line(f"{lang} {grp}", pos, matched(pos, pool))
        pos = [r for r in rows if r["bo"] == "xoakhop" and r["lang"] == lang and r["y"] == 1]
        line(f"{lang} xoakhop xoa", pos, matched(pos, pool))
        line(f"{lang} xoakhop xoa vs CUNG VI TRI goc", pos, [r for r in rows if r["bo"] == "xoakhop" and r["lang"] == lang and r["y"] == 0])


def line(name, pos, neg):
    rs = pos + [dict(r, id=r["id"] + "#n") for r in neg]
    y = [r["y"] for r in rs]
    a = [roc_auc_score(y, [r[k] for r in rs]) for k in FE]
    b0 = cv_auc(rs, ["edb", "hf"]); b1 = cv_auc(rs, ["edb", "hf", "tpe_all", "n_all", "mgd", "pa"])
    print(f"| {name} | {len(pos)} / {len(neg)} | " + " | ".join(f"{v:.2f}" for v in a) + f" | {b0:.3f} | {b1:.3f} |")


if __name__ == "__main__":
    p = f"{OUT}/rows2.json"
    report(json.load(open(p)) if os.path.exists(p) else run())
