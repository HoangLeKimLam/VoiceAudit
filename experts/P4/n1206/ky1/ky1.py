# -*- coding: utf-8 -*-
"""06/12 luong KY1 (lanes/P4/moi_0612/BAO_KY1.md): dinh cao nhat cua cot xoa trong tep co trung moi xoa that khong. CPU, CHAY TRONG CAY VA_i8du (job chep
file nay vao cay, cd qua mt.sh). Chi doc OOF / bound / A1R co san, khong dung mo hinh, khong ghi OOF.
  python ky1.py > bang.md     (stdout = markdown; ghi them cache/n1206_ky1/rows.pkl)"""
from __future__ import annotations

import collections
import json
import os
import pickle
import sys

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, KHO)
from experts.P4 import common as C  # noqa: E402

S3 = ("vft4v", "vft4vs1", "vft4vs2"); DT = C.DT; W = 0.5; Q = 0.005
BOUND = {"DU": "gt_p4_w6b2m3_{s}_ns005", "MULCQG_DU": "gt_p4_w6b2m3mulcqg_{s}_ns005"}
OOF = {"DU": "h6w6b2m3_{s}", "MULCQG_DU": "h6w6b2m3mulcqg_{s}"}
CD = os.path.join(C.P4, "cache", "n1206_ky1")
lg = lambda p: float(np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))))  # noqa: E731


def ctx_recs(bound: str):
    """(ctx, {id: record}) thuoc cuoi A2X + A1R (nhu a4t.recs), vi natvi goc khong VSS."""
    from v6.boundary import fuse9 as F9, fusion as F
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
    from experts.P4.n1111.q02_req10_en import wx
    F9.PHAN_VI, F.TACH_XOA = "higher", True; wx.BAND = (); goc = KCD.ZA1_PKL
    KCD.ZA1_PKL = os.path.join(C.P4, "cache", f"giai_ma_hoc_{bound.replace('gt_p4_', '')}.pkl"); assert os.path.exists(KCD.ZA1_PKL), KCD.ZA1_PKL
    ctx = F9.Ctx9(bound, bound, "h2", F.NAT_SETS, drop_real_src=("vss",)); u = wx.giai_ma("A2X")
    try:
        R = {r["id"]: r for r in ctx.records(0.005, 0.005, 0.0025, 0.0)}
    finally:
        u(); KCD.ZA1_PKL = goc
    return ctx, R


def dinh(c: np.ndarray, k: int = 3) -> list:
    """k dinh cao nhat, cach nhau >= W (xoa +-W quanh dinh da lay). [(t giay, diem)]."""
    c = c.astype(np.float64).copy(); w = int(round(W / DT)); out = []
    for _ in range(k):
        d = int(np.argmax(c))
        if c[d] == -np.inf:
            break
        out.append(((d + 0.5) * DT, float(c[d]))); c[max(d - w, 0):d + w + 1] = -np.inf
    return out


def muc(kind: str) -> str:
    return "ky" if kind.endswith("_ky") else "vung" if kind.endswith("_vung") else "da_thao_tac" if kind.startswith("da_") else "thuong"


def nang(wav: str | None, t: float) -> float:
    """dB tai t (+-30 ms) so p90 khung 25 ms / 10 ms cua tep (nhu giai_phau_sot)."""
    if not wav:
        return np.nan
    x, sr = sf.read(wav, dtype="float32")
    x = x.mean(1) if x.ndim > 1 else x; n, h = int(0.025 * sr), int(0.01 * sr)
    fr = np.array([10 * np.log10(np.mean(x[i:i + n] ** 2) + 1e-10) for i in range(0, max(len(x) - n, 1), h)])
    f = int(t / 0.01); return float(fr[max(0, f - 3):f + 4].mean() - np.quantile(fr, 0.9))


def do() -> dict:
    from v6.natural import req_check as RC
    it = C.items_nat(); tt = {e["id"]: e["meta"].get("thu_thuat") or [] for e in json.load(open(os.path.join(C.BASE, "data_labels", "v6", "natvi", "manifest.json"), encoding="utf-8"))}
    rows, real, kiem = [], [], {}
    for nm, b in BOUND.items():
        for s in S3:
            ctx, R = ctx_recs(b.format(s=s)); th = ctx.th("b1", {i: ctx.mb[i][1] for i in ctx.real}, Q)
            o = pickle.load(open(os.path.join(C.OOF_DIR, OOF[nm].format(s=s) + ".pkl"), "rb")); dmax = 0.0
            for i in ctx.ids:
                m = ctx.items[i]
                if m["set"] != "v6natvi" or i in ctx.drop or str(m["meta"].get("source")) == "vss":
                    continue
                c = ctx.PB[i][:, 1]; dmax = max(dmax, float(np.abs(c - np.asarray(o[i], np.float32)[:, 1]).max())) if i in o else dmax
                thr = ctx.t(th, i); P = dinh(c)
                if m["real"]:
                    if i in ctx.real:
                        real.append(dict(nen=nm, s=s, id=i, gap=lg(P[0][1]) - lg(thr)))
                    continue
                r = R.get(i)
                if r is None or RC.constraint_reasons(r) is not None:
                    continue
                ed = [e for e in m["meta"].get("edits") or [] if RC.is_segment(e) and RC.edit_type(e) == "xoa"]
                if not ed:
                    continue
                xs = [x for x in RC.live_rows(r) if RC.row_type(x) == "xoa" and RC.is_segment(x)]
                J = [RC.joint_of(e) for e in ed]; bat = [any(RC.seg_match(e, x, "xoa") for x in xs) for e in ed]
                trung = [any(abs(t - j) <= W for j in J) for t, _ in P]
                ge = [x for e in m["meta"].get("edits") or [] if RC.is_segment(e) and RC.edit_type(e) == "ghep" for x in (e["start"], e["end"])]
                t1, dur = P[0][0], len(c) * DT; dj = min(abs(t1 - j) for j in J)
                vt = ("trung_moi" if trung[0] else "dau_cuoi_tep" if t1 <= W or t1 >= dur - W else "mep_ghep" if any(abs(t1 - x) <= W for x in ge)
                      else "gan_moi_0.5-2s" if dj <= 2.0 else "khac")
                tay = [x for x in tt.get(i, []) if x.startswith("tay_")]
                rows.append(dict(nen=nm, s=s, id=i, kind=m["kind"], muc=muc(m["kind"]), src=str(m["meta"].get("source")), tay=tay[0] if tay else "-",
                                 fold=m["fold"], n_moi=len(ed), n_bat=sum(bat), tt="bat_het" if all(bat) else "sot" if not any(bat) else "bat_mot_phan",
                                 h1=trung[0], h2=any(trung[:2]), h3=any(trung[:3]), vt=vt, t1=t1, dur=dur, gap=lg(P[0][1]) - lg(thr),
                                 gap_moi=max(lg(float(c[max(int((j - W) / DT), 0):int((j + W) / DT) + 1].max())) for j in J) - lg(thr),
                                 bat_h1=[b_ for b_, j in zip(bat, J) if abs(t1 - j) <= W], wav=it.get(i, {}).get("wav")))
            kiem[(nm, s)] = dmax
            print(f"{nm} {s}: xong, |PB cot 1 - OOF cot 1| max {dmax:.2e}", file=sys.stderr, flush=True)
    for r in rows:
        if r["muc"] == "ky" and r["nen"] == "DU" and r["tt"] == "sot" and not r["h1"]:
            r["db1"] = nang(r["wav"], r["t1"])
    os.makedirs(CD, exist_ok=True); D = dict(rows=rows, real=real, kiem=kiem); pickle.dump(D, open(os.path.join(CD, "rows.pkl"), "wb"))
    return D


def bang(rows: list, khoa, nen: str = "DU") -> list:
    """| nhom | tep (TB nen) | hang 1 | top-2 | top-3 | (theo nen hang 1) |"""
    g = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        if r["nen"] == nen:
            g[khoa(r)][r["s"]].append(r)
    L = ["| nhóm | tệp (TB nền) | đỉnh 1 trúng mối | trong top-2 | trong top-3 | đỉnh 1 trúng, theo nền |", "|---|---|---|---|---|---|"]
    for k in sorted(g, key=str):
        v = g[k]; f = lambda key: np.mean([np.mean([r[key] for r in v[s]]) for s in v])  # noqa: E731
        L.append(f"| {k} | {np.mean([len(v[s]) for s in v]):.1f} | {f('h1'):.1%} | {f('h2'):.1%} | {f('h3'):.1%} | "
                 + " / ".join(f"{np.mean([r['h1'] for r in v[s]]):.1%}" for s in S3 if s in v) + " |")
    return L + [""]


def main() -> None:
    D = do(); rows, real = D["rows"], D["real"]
    ky = lambda nen: [r for r in rows if r["nen"] == nen and r["muc"] == "ky"]  # noqa: E731
    k1 = np.mean([np.mean([r["h1"] for r in ky("DU") if r["s"] == s]) for s in S3])
    L = ["# KY1 — bảng tự sinh (`ky1.py`, cây VA_i8du)", "", f"Kiểm cột: max |PB cột 1 − OOF cột 1| = { {f'{a}/{b}': f'{v:.1e}' for (a, b), v in D['kiem'].items()} }", "",
         f"**Cổng K1 (đặt trước): tệp `xoa_loi_ky` vi, nền DU, TB 3 nền, đỉnh 1 trong ±0,5 s quanh mối thật = {k1:.1%} (n TB {np.mean([sum(r['s'] == s for r in ky('DU')) for s in S3]):.1f}) "
         f"⇒ {'QUA' if k1 >= 0.5 else 'TRƯỢT'}**", ""]
    L += ["## Theo mức (DU)", ""] + bang(rows, lambda r: r["muc"])
    L += ["## Theo mức (MULCQG_DU)", ""] + bang(rows, lambda r: r["muc"], "MULCQG_DU")
    L += ["## Kỹ: theo kiểu tẩy (DU)", ""] + bang([r for r in rows if r["muc"] == "ky"], lambda r: r["tay"])
    L += ["## Kỹ: theo nguồn (DU)", ""] + bang([r for r in rows if r["muc"] == "ky"], lambda r: r["src"])
    L += ["## Theo mức × trạng thái thước cuối A2X + A1R (DU)", ""] + bang(rows, lambda r: f"{r['muc']} / {r['tt']}")
    L += ["## Kỹ × nguồn × trạng thái (DU)", ""] + bang([r for r in rows if r["muc"] == "ky"], lambda r: f"{r['src']} / {r['tt']}")
    # vi tri dinh 1 khi khong trung, tep ky dang sot
    for nen in BOUND:
        v = [r for r in ky(nen) if r["tt"] == "sot"]
        c = collections.Counter(r["vt"] for r in v); n = len(v)
        L += [f"## Tệp kỹ đang sót ({nen}, cộng 3 nền, n = {n}): đỉnh 1 nằm ở đâu", "", "| vị trí đỉnh 1 | tệp | % |", "|---|---|---|"]
        L += [f"| {k} | {x} | {x / n:.1%} |" for k, x in c.most_common()] + [""]
        g = np.array([r["gap"] for r in v]); gm = np.array([r["gap_moi"] for r in v])
        L.append(f"logit(đỉnh 1) − logit(ngưỡng b1 0,5 % của fold): trung vị {np.median(g):+.2f}, p10 {np.quantile(g, .1):+.2f}, p90 {np.quantile(g, .9):+.2f}; "
                 f"vượt ngưỡng {np.mean(g > 0):.1%}. Tại mối (max ±0,5 s): trung vị {np.median(gm):+.2f}, p90 {np.quantile(gm, .9):+.2f}.")
        gh = [r["gap"] for r in v if r["h1"]]; gk = [r["gap"] for r in v if not r["h1"]]
        L.append(f"Tách: đỉnh 1 trúng mối n {len(gh)} trung vị {np.median(gh) if gh else np.nan:+.2f}; không trúng n {len(gk)} trung vị {np.median(gk) if gk else np.nan:+.2f}.")
        if nen == "DU":
            db = np.array([r["db1"] for r in v if "db1" in r and not np.isnan(r["db1"])])
            if len(db):
                L.append(f"Năng lượng tại đỉnh 1 không trúng (dB so p90 khung tệp, n {len(db)}): lặng < −25 {np.mean(db < -25):.1%} · vừa {np.mean((db >= -25) & (db < -10)):.1%} · "
                         f"giữa lời ≥ −10 {np.mean(db >= -10):.1%}; trung vị {np.median(db):+.1f} dB.")
        L.append("")
    # tran: moi ky dang sot ma dinh 1 cua tep trung moi do
    L += ["## Trần (mô tả, không phải cổng)", "", "| nền | seed | mối kỹ | mối kỹ bắt | mối kỹ sót mà đỉnh 1 tệp trúng mối đó | tệp thật vi đặt ngưỡng | tệp thật đỉnh 1 vượt ngưỡng |", "|---|---|---|---|---|---|---|"]
    for nen in BOUND:
        for s in S3:
            v = [r for r in ky(nen) if r["s"] == s]; rr = [x for x in real if x["nen"] == nen and x["s"] == s]
            L.append(f"| {nen} | {s} | {sum(r['n_moi'] for r in v)} | {sum(r['n_bat'] for r in v)} | {sum(sum(not b for b in r['bat_h1']) for r in v)} | {len(rr)} | {sum(x['gap'] > 0 for x in rr)} |")
    g = np.array([r["gap"] for r in ky("DU") if r["tt"] == "sot" and r["h1"]])
    if len(g):
        L += ["", "Tệp thật vi (DU, cộng 3 nền) sẽ vượt ngưỡng nếu đỉnh 1 được cộng đúng mức cần cho tệp kỹ sót có đỉnh 1 trúng mối (mức cần = −gap):", "",
              "| mức cộng (logit) | tệp kỹ sót trúng-hạng-1 qua ngưỡng | tệp thật vi đỉnh 1 qua ngưỡng nếu bị cộng |", "|---|---|---|"]
        rg = np.array([x["gap"] for x in real if x["nen"] == "DU"])
        for q in (0.25, 0.5, 0.75, 1.0):
            a = float(np.quantile(-g, q)); L.append(f"| p{int(q * 100)} = {a:.2f} | {np.mean(g + a >= 0):.0%} | {np.mean(rg + a >= 0):.1%} của {len(rg)} |")
    print("\n".join(L))


if __name__ == "__main__":
    main()
