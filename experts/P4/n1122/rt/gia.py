# -*- coding: utf-8 -*-
"""RT (doi loai dong) — DINH GIA truoc khi dung (22/11): dong ghep (via ranh_gioi_ghep) cua ung vien W6B2M3 tren natvi:
dac trung = do dai dong, LOAI r (sigmoid logit day, max +-7 khung) o hai mep; lop = trung thao tac ghep that / tai moi xoa / tep that / khac.
Mo phong: doi via -> ranh_gioi_xoa theo luat, tinh lai chi so (KCD._chi), TB 3 nen. CHI DE DINH GIA (trong mau)."""
import os, pickle, sys, copy
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, KHO)
from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
from v6.natural import req_check as RC
P4 = os.path.join(KHO, "experts", "P4"); SEEDS = ("vft4v", "vft4vs1", "vft4vs2")
L = pickle.load(open(os.path.join(P4, "cache", "n1118_vong", "ft8", "day_ft_loai_tatca.pkl"), "rb"))
D = {s: pickle.load(open(os.path.join(P4, "cache", "n1122_bs", f"rec_{s}.pkl"), "rb")) for s in SEEDS}


def r_at(i, t, w=7):
    l = L.get(i)
    if l is None:
        return np.nan
    l = np.asarray(l, np.float32).ravel(); k = int(round(t / 0.02)); a = l[max(0, k - w):k + w + 1]
    return float(1 / (1 + np.exp(-a.max()))) if len(a) else np.nan


def feats(s, lg):
    out = []
    for i in D[s]["sets"][lg]:
        r = D[s][0.005][i]
        if r["final"] == "04":
            continue
        ed = [(e, RC.edit_type(e)) for e in (r.get("_m", {}).get("edits") or [])] if False else None
        for n, x in enumerate(r["rows"]):
            if RC.row_type(x) != "ghep" or not RC.is_segment(x):
                continue
            out.append(dict(id=i, n=n, dur=float(x["end"]) - float(x["start"]), rs=r_at(i, float(x["start"])), re=r_at(i, float(x["end"])), exp=r["expected"], kind=r["kind"]))
    return out


def chi(s, lg, rule):
    rs = []
    for i in D[s]["sets"][lg]:
        r = D[s][0.005][i]
        if rule is not None and r["final"] != "04":
            rows = []
            for x in r["rows"]:
                if RC.row_type(x) == "ghep" and RC.is_segment(x) and rule(float(x["end"]) - float(x["start"]), r_at(i, float(x["start"])), r_at(i, float(x["end"]))):
                    x = dict(x, via="ranh_gioi_xoa")
                rows.append(x)
            r = dict(r, rows=rows)
        rs.append(r)
    return {k: v for k, v in KCD._chi(rs).items() if k != "per"}


if __name__ == "__main__":
    for lg in ("vi", "en"):
        F = feats("vft4v", lg); kd = lambda f: "that" if f["exp"] == "01" else ("xoa" if f["kind"].startswith("xoa") else ("ghep" if f["kind"].startswith("ghep") else "khac"))  # noqa: E731
        for c in ("that", "xoa", "ghep", "khac"):
            f = [x for x in F if kd(x) == c]
            if not f:
                continue
            du = np.array([x["dur"] for x in f]); rm = np.nanmax(np.array([[x["rs"], x["re"]] for x in f]), 1)
            print(lg, c, len(f), "dur q10/25/50/75", np.round(np.quantile(du, [.1, .25, .5, .75]), 2), "| dur<=1.0:", (du <= 1.0).mean().round(2),
                  "| max r q25/50/75", np.round(np.nanquantile(rm, [.25, .5, .75]), 2), "| r>=.5:", (rm >= .5).mean().round(2), "r>=.8:", (rm >= .8).mean().round(2),
                  "| dur<=1 & r>=.5:", ((du <= 1.0) & (rm >= .5)).mean().round(3), flush=True)
    RULES = {"goc": None, "r>=.5": lambda d, a, b: np.nanmax([a, b]) >= .5, "r>=.8": lambda d, a, b: np.nanmax([a, b]) >= .8,
             "dur<=1": lambda d, a, b: d <= 1.0, "dur<=1&r>=.5": lambda d, a, b: d <= 1.0 and np.nanmax([a, b]) >= .5, "dur<=1&r>=.8": lambda d, a, b: d <= 1.0 and np.nanmax([a, b]) >= .8,
             "dur<=.6&r>=.5": lambda d, a, b: d <= .6 and np.nanmax([a, b]) >= .5, "dur<=1.5&r>=.5": lambda d, a, b: d <= 1.5 and np.nanmax([a, b]) >= .5,
             "min r>=.5": lambda d, a, b: np.nanmin([a, b]) >= .5, "dur<=1&min r>=.5": lambda d, a, b: d <= 1.0 and np.nanmin([a, b]) >= .5}
    import warnings; warnings.filterwarnings("ignore")
    for lg in ("vi", "en"):
        print(f"\n{lg}: luat | 7a | 7b | 10g | 10x | 11g | vg | v03 | req4")
        for nm, ru in RULES.items():
            m = [chi(s, lg, ru) for s in SEEDS]
            print(f"  {nm:16s} | " + " | ".join(f"{np.mean([x[k] for x in m]):.4f}" for k in ("7a", "7b", "10g", "10x", "11g")) + f" | {sum(x['vg'] for x in m)} | {sum(x['v03'] for x in m)} | {np.mean([x['4'] for x in m]):.4f}", flush=True)
