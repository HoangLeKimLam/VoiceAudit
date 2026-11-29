# -*- coding: utf-8 -*-
"""nghe_may: cham do tin cay tung cau hoi tren bo hieu chinh (S, D, M, K, T) — CPU.
  .venv/bin/python -X utf8 -B experts/P4/thay_nguoi/nghe_may/cham.py
-> experts/P4/cache/thay_nguoi_nghe_may/cham.json + cham.md
Moi cau: AUC (KTC 95 % bootstrap theo cum nguoi noi, 2000 lan); do chinh xac can bang khi lay nguong o nua A (theo bam person)
roi do o nua B va nguoc lai (khong chon nguong tren chinh du lieu do); do chinh xac voi nguong 0 cua mo hinh (s > 0, khong chinh);
nguong gan co = nguong co dac hieu >= 95 % tren toan bo hieu chinh, kem do nhay / dac hieu (Wilson).
Luat dung (dinh truoc khi xem so): «dung de gan co» khi can duoi KTC AUC >= 0,80 o CA vi va en (neu co) VA dac hieu giu-ngoai >= 0,90;
0,65-0,80 «chi bao»; con lai «khong dung»."""
import json
import math
import os
import zlib
from collections import defaultdict

import numpy as np

OUT = "/data/work/longvnm/local/VoiceAudit_longvnm/experts/P4/cache/thay_nguoi_nghe_may"
NHAN = {"music_ast": "nhac", "tts_spoof": "may", "spk_wavlm": "so_nguoi", "splice_loc": "sua", "splice": "sua", "sense": "sua", "music": "nhac", "tts": "may", "spk": "so_nguoi"}


def auc(y, s):
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    p, n = s[y == 1], s[y == 0]
    if not len(p) or not len(n):
        return float("nan")
    order = np.argsort(np.concatenate([p, n]), kind="mergesort")
    r = np.empty(len(order))
    allv = np.concatenate([p, n])[order]
    # hang trung binh cho gia tri bang nhau
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n)))


def boot_auc(y, s, g, B=2000, seed=0):
    y, s, g = np.asarray(y), np.asarray(s, float), np.asarray(g)
    cl = {}
    for i, x in enumerate(g):
        cl.setdefault(x, []).append(i)
    keys = list(cl)
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(B):
        idx = np.concatenate([cl[keys[k]] for k in rng.integers(0, len(keys), len(keys))])
        a = auc(y[idx], s[idx])
        if not math.isnan(a):
            v.append(a)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def youden(y, s):
    best, thr = -1, 0.0
    for t in np.unique(s):
        se, sp = (s[y == 1] >= t).mean(), (s[y == 0] < t).mean()
        if se + sp > best:
            best, thr = se + sp, t
    return thr


def giu_ngoai(y, s, g):
    """nguong chon o nua kia (theo bam person) -> do o nua nay; tra (tp, fn, tn, fp)."""
    h = np.array([zlib.crc32(str(x).encode()) % 2 for x in g])
    tp = fn = tn = fp = 0
    for k in (0, 1):
        A, Bm = h != k, h == k
        if len(set(y[A])) < 2:
            continue
        t = youden(y[A], s[A])
        yb, pb = y[Bm], s[Bm] >= t
        tp += int((pb & (yb == 1)).sum()); fn += int((~pb & (yb == 1)).sum())
        tn += int((~pb & (yb == 0)).sum()); fp += int((pb & (yb == 0)).sum())
    return tp, fn, tn, fp


def do(rows, q):
    y = np.array([r["y"] for r in rows]); s = np.array([r["s"] for r in rows], float); g = [r["g"] for r in rows]
    a = auc(y, s)
    lo, hi = boot_auc(y, s, g) if len(set(y)) == 2 else (float("nan"),) * 2
    tp, fn, tn, fp = giu_ngoai(y, s, np.array(g))
    t0 = 0.5 if q in ("spk", "spk_wavlm", "music_ast", "tts_spoof") else 0.0   # nguong «mac dinh» cua bo do (khong chinh)
    z_tp, z_tn = int(((s > t0) & (y == 1)).sum()), int(((s <= t0) & (y == 0)).sum())
    neg = np.sort(s[y == 0])
    t95 = float(neg[int(math.ceil(0.95 * len(neg))) - 1]) if len(neg) else float("nan")
    se95 = wilson(int((s[y == 1] > t95).sum()), int((y == 1).sum()))
    return {"n1": int((y == 1).sum()), "n0": int((y == 0).sum()), "nguoi": len(set(g)), "auc": a, "auc_lo": lo, "auc_hi": hi,
            "ngoai_nhay": wilson(tp, tp + fn), "ngoai_dac": wilson(tn, tn + fp),
            "ngoai_cb": ((tp / max(1, tp + fn)) + (tn / max(1, tn + fp))) / 2,
            "nguong0_nhay": wilson(z_tp, int((y == 1).sum())), "nguong0_dac": wilson(z_tn, int((y == 0).sum())),
            "nguong_co": t95, "nhay_o_dac95": se95}


def main():
    muc = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(OUT, "muc.jsonl"), encoding="utf-8")}
    tl = defaultdict(dict)
    for l in open(os.path.join(OUT, "tra_loi.jsonl"), encoding="utf-8"):
        d = json.loads(l)
        tl[d["id"]][d["q"]] = d
    for f in ("chuyen_gia.jsonl", "loc_cat.jsonl"):   # bo do chuyen dung (AST / chong gia mao / WavLM-SV / bo loc vet cat)
        if os.path.exists(os.path.join(OUT, f)):
            for l in open(os.path.join(OUT, f), encoding="utf-8"):
                d = json.loads(l)
                tl[d["id"]][d["q"]] = {"s": d["s"], "p2": d["s"], "p_yn": 1.0}
    res, md = {}, ["# nghe_may — hiệu chỉnh (số thật, tự sinh bởi cham.py)\n"]
    nhom_ph = {"S": ["lang", "muc", "kind"], "D": ["lang", "kind"], "M": ["lang", "dk"], "T": ["lang", "kieu"], "K": ["lang"]}
    for bo, qs in (("S", ["splice", "sense"]), ("D", ["splice", "splice_loc", "sense"]), ("M", ["music", "music_ast"]),
                   ("K", ["spk", "spk_wavlm"]), ("T", ["tts", "tts_spoof"])):
        for q in qs:
            rows = []
            for i, it in muc.items():
                if it["bo"] != bo or q not in tl.get(i, {}):
                    continue
                d = tl[i][q]
                y = int(it["nhan"][NHAN[q]] >= 2) if q.startswith("spk") else int(it["nhan"][NHAN[q]])
                g = it.get("person")
                if g == "tts":   # TTS chung: cum = giong (Kokoro 8 giong, i % 8); MMS mot giong / ngon ngu -> cum theo tep (KTC lac quan hon)
                    _, may, so = it["id"].split("_")
                    g = f"tts:kokoro:{int(so) % 8}" if may == "kokoro" else f"tts:{may}:{so}"
                rows.append({"y": y, "s": d["p2"] if q == "spk" else d["s"], "g": g, "it": it, "d": d})
            if not rows:
                continue
            key = f"{bo}:{q}"
            res[key] = {"tat_ca": do(rows, q)}
            for lang in ("vi", "en"):
                rl = [r for r in rows if r["it"].get("lang") == lang]
                if len({r["y"] for r in rl}) == 2:
                    res[key][lang] = do(rl, q)
            # phan nhom: duong tinh cua nhom so voi MOI am tinh cung ngon ngu
            for f in nhom_ph[bo][1:]:
                for v in sorted({r["it"].get(f) for r in rows if r["y"] == 1}):
                    for lang in ("vi", "en"):
                        rl = [r for r in rows if r["it"].get("lang") == lang and (r["y"] == 0 or r["it"].get(f) == v)]
                        if len({r["y"] for r in rl}) == 2 and sum(r["y"] for r in rl) >= 5:
                            res[key][f"{lang}|{f}={v}"] = do(rl, q)
            if q == "spk":   # chi audio-LLM moi tra so nguoi
                ok = sum(r["d"]["so"] == r["it"]["nhan"]["so_nguoi"] for r in rows)
                res[key]["dung_so_chinh_xac"] = wilson(ok, len(rows))
            res[key]["p_yn_tb"] = float(np.mean([r["d"]["p_yn"] for r in rows]))
            # phan loai do tin cay — theo TUNG ngon ngu (co chi ap cho ban ghi cung ngon ngu); «xep» chung = ca hai deu dat
            for lg in ("vi", "en"):
                if lg in res[key]:
                    x = res[key][lg]
                    res[key]["xep_" + lg] = ("dung_de_gan_co" if x["auc_lo"] >= 0.80 and x["ngoai_dac"][0] >= 0.90
                                             else ("chi_bao" if x["auc_lo"] >= 0.65 else "khong_dung"))
            xs = [res[key].get("xep_" + lg) for lg in ("vi", "en") if "xep_" + lg in res[key]]
            res[key]["xep"] = "dung_de_gan_co" if xs and all(x == "dung_de_gan_co" for x in xs) else (
                "mot_ngon_ngu" if "dung_de_gan_co" in xs else ("chi_bao" if "chi_bao" in xs else "khong_dung"))
    json.dump(res, open(os.path.join(OUT, "cham.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    f = lambda t: f"{t[0]:.2f} [{t[1]:.2f}–{t[2]:.2f}]"
    md.append("| bộ:câu | phần | n dương / âm (người) | AUC [KTC 95 %] | giữ-ngoài nhạy | giữ-ngoài đặc | ngưỡng 0: nhạy / đặc | nhạy ở đặc 95 % |")
    md.append("|---|---|---|---|---|---|---|---|")
    for key, v in res.items():
        for part, x in v.items():
            if not isinstance(x, dict):
                continue
            md.append(f"| {key} | {part} | {x['n1']} / {x['n0']} ({x['nguoi']}) | {x['auc']:.3f} [{x['auc_lo']:.3f}–{x['auc_hi']:.3f}] | "
                      f"{f(x['ngoai_nhay'])} | {f(x['ngoai_dac'])} | {x['nguong0_nhay'][0]:.2f} / {x['nguong0_dac'][0]:.2f} | {f(x['nhay_o_dac95'])} |")
        md.append(f"| {key} | **xếp: {v['xep']}** (vi: {v.get('xep_vi', '-')}, en: {v.get('xep_en', '-')}) | p(yes/no) TB {v['p_yn_tb']:.2f} |" +
                  (f" đếm đúng số người {f(v['dung_so_chinh_xac'])} |" if "dung_so_chinh_xac" in v else " |") + " | | | | |")
    open(os.path.join(OUT, "cham.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))


def _tu_kiem():
    assert abs(auc([1, 1, 0, 0], [0.9, 0.8, 0.1, 0.2]) - 1) < 1e-9 and abs(auc([1, 0], [0.5, 0.5]) - 0.5) < 1e-9
    assert abs(auc([1, 1, 0, 0], [0.1, 0.9, 0.5, 0.2]) - 0.5) < 1e-9
    p, lo, hi = wilson(0, 34)
    assert p == 0 and lo == 0 and 0.09 < hi < 0.11


if __name__ == "__main__":
    _tu_kiem()
    main()
