# -*- coding: utf-8 -*-
"""h18 C: tep dai dev vi / en (30-120 s). Diem fuse1 / verify_v1 (fcombo) tai khoang lang: tho / z LOO / top1-top2; dac trung vat ly z.
AUC tep (that vs sua), bat o nguong = max tep that (vu oan 0 / n that), dinh vi top-1."""
import os, pickle, sys
import numpy as np
from sklearn.metrics import roc_auc_score
BASE = "/data/work/longvnm/local/VoiceAudit_longvnm"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
d = pickle.load(open(os.path.join(HERE, "long.pkl"), "rb")); meta, res = d["meta"], {r["id"]: r for r in d["res"]}
DT = 0.02
FN = ["dur", "dur_rel", "dip", "fdiff", "fdiff_hi", "fsign", "disc", "flux", "level"]
SGN = {"dur": 1, "dip": -1, "fdiff": 1, "flux": 1}


def lg(u):
    u = np.clip(u, 1e-5, 1 - 1e-5); return np.log(u / (1 - u))


def loo_z(f, floor):
    z = np.full(len(f), np.nan)
    for i in range(len(f)):
        o = np.delete(f, i); o = o[~np.isnan(o)]
        if np.isnan(f[i]) or len(o) < 4:
            continue
        md = np.median(o); s = 1.4826 * np.median(np.abs(o - md)); z[i] = (f[i] - md) / max(s, floor)
    return z


print("so khoang lang / tep dai:", {l: int(np.median([len(res[i]["P"]) for i in meta if meta[i]["lang"] == l])) for l in ("vi", "en")},
      "; do phan giai conformal 1/(n+1) trung vi:", {l: round(1 / (1 + np.median([len(res[i]["P"]) for i in meta if meta[i]["lang"] == l])), 4) for l in ("vi", "en")})
for arm in ("fuse1", "fcombo"):
    for l in ("vi", "en"):
        sc = pickle.load(open(os.path.join(BASE, "experts", "P4", "oof", f"{arm}_p4_tepdai_dev_{l}.pkl"), "rb"))
        ids = [i for i in meta if meta[i]["lang"] == l and i in sc and len(res[i]["P"]) >= 6]
        # do rong z: floor = 0,25 * do lech manh cua logit tai khoang lang tep that
        allU = {}
        for i in ids:
            p = sc[i].astype(np.float32); U = []
            for s, e, _ in res[i]["P"]:
                a, b = max(0, int((s - 0.04) / DT)), min(len(p), int(np.ceil((e + 0.04) / DT))); U.append(p[a:b, :2].max(0))
            allU[i] = lg(np.array(U))
        R0 = np.concatenate([allU[i] for i in ids if meta[i]["real"]])
        fl = np.maximum(0.25 * 1.4826 * np.median(np.abs(R0 - np.median(R0, 0)), 0), 0.1)
        RF = np.concatenate([res[i]["F"] for i in ids if meta[i]["real"]])
        FL = {k: 0.25 * 1.4826 * np.nanmedian(np.abs(RF[:, FN.index(k)] - np.nanmedian(RF[:, FN.index(k)]))) for k in SGN}
        print(f"\n## {arm} {l}: {sum(meta[i]['real'] for i in ids)} tep that / {len(ids)}")
        print("| cot | thong ke | AUC tep (that vs sua) | bat o nguong max-tep-that | moc la khoang lang top-1 (trong so moc nam trong lang) |")
        for c, cn, kinds in ((0, "ghep", ("ghep_thay", "ghep_chen")), (1, "xoa", ("xoa_loi",))):
            cc = 1 if c == 0 else 2
            st = {}
            for i in ids:
                p = sc[i][:, c].astype(np.float32); u = allU[i][:, c]
                z = loo_z(u, fl[c]); srt = np.sort(u)
                gap = u - np.where(u == srt[-1], srt[-2], srt[-1])
                Fz = {k: loo_z(SGN[k] * res[i]["F"][:, FN.index(k)], FL[k]) for k in ("dip", "fdiff", "flux")}
                P = res[i]["P"]; js = [t for t, cj in meta[i]["js"] if cj == cc]
                inp = [n for n, (s, e, _) in enumerate(P) if any(s - 0.1 <= t <= e + 0.1 for t in js)]
                st[i] = {"frame max": (lg(p.max()), None), "tho (lang)": (u.max(), int(np.argmax(u))), "z LOO": (np.nanmax(z), int(np.nanargmax(z))),
                         "top1-top2": (gap.max(), int(np.argmax(gap))), **{f"{k} z": (np.nanmax(v), int(np.nanargmax(v))) for k, v in Fz.items()}, "_inp": inp,
                         "_jt": js, "_p": p}
            real = [i for i in ids if meta[i]["real"]]; ed = [i for i in ids if meta[i]["kind"] in kinds]
            for nm in ("frame max", "tho (lang)", "z LOO", "top1-top2", "dip z", "fdiff z", "flux z"):
                a = np.array([st[i][nm][0] for i in real]); b = np.array([st[i][nm][0] for i in ed])
                auc = roc_auc_score(np.r_[np.zeros(len(a)), np.ones(len(b))], np.r_[a, b]); th = a.max()
                if nm == "frame max":      # bat = khung trong +-0,5 s quanh moc vuot nguong
                    hit = [any(st[i]["_p"][max(0, int((t - .5) / DT)):int((t + .5) / DT) + 1].max() >= 1 / (1 + np.exp(-th)) for t in st[i]["_jt"]) for i in ed]
                    loc = "—"
                else:
                    hit = [st[i][nm][0] >= th and st[i][nm][1] in st[i]["_inp"] for i in ed]
                    w = [i for i in ed if st[i]["_inp"]]
                    loc = f"{np.mean([st[i][nm][1] in st[i]['_inp'] for i in w]):.0%} (n {len(w)}; ngau nhien {np.mean([len(st[i]['_inp']) / len(res[i]['P']) for i in w]):.0%})"
                print(f"| {cn} | {nm} | {auc:.2f} | {np.mean(hit):.0%} (n {len(ed)}) | {loc} |")
