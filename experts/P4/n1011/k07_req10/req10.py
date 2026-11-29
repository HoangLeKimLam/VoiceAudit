# -*- coding: utf-8 -*-
"""k07_req10 (10/11) - Req 10 «moc <= 500 ms» cua P4: PHAN RA ton that + GIAI MA HOC CHO REQ 10.
Dinh nghia (VoiceAudit_6Muc.html muc 3, v6/natural/req_check.contrib): Req 10 = (# doan sua that co MOT dong CUNG LOAI, hai mep lech <= 0,5 s;
xoa loi: moi noi cach vung khoanh <= 0,5 s) / (# doan sua that), CHI tren tep KHONG bi Constraint chuyen 04 (k1 04 / tu_choi).
do_dinh_vi.contrib1011 (so cua BRIEF / A1) tinh tep Constraint la TRUOT -> bao ca hai mau so.
Giai ma k07: nhu A1 (giai_ma_hoc, khong_ft) nhung chon de cu theo  P(hai mep <= 0,5 s) [HGB phan loai, OOF person_fold] + IoU du doan (mo hinh A1).
KHONG them / bo dong (rang buoc 'khac' cua A1) -> tep bi bao / vu oan khong doi. Chi CPU.
  python -m experts.P4.n1011.k07_req10.req10 selftest
  python -m experts.P4.n1011.k07_req10.req10 hoc --bound gt_p4_vft4v_ns004 [--limit N]
  python -m experts.P4.n1011.k07_req10.req10 bao --bound gt_p4_vft4v_ns004 [--limit N] --out <md> [--dat <tep>]
  bash .tmp_v6/wf/run_serial.sh .venv/bin/python -m experts.P4.n1011.k07_req10.req10 bao3 --bound ... --out <md>   (3 dong, noi vao md)"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from collections import Counter, defaultdict

import numpy as np

from experts.P4 import common as C
from experts.P4 import giai_ma_hoc as GH

DT, TOL = C.DT, 0.5
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(C.P4, "cache", "n1011_k07_req10")
CAT = ("ok", "lech_hep", "lech_rong", "lech_hai_cho", "lech_xoa", "nham_loai", "mat_dong", "z05_1", "z025_05", "z0_025")
TEN = {"ok": "đạt (Req 10)", "lech_hep": "bắt, lệch mép > 0,5 s — dòng hẹp hơn đoạn", "lech_rong": "bắt, lệch mép — dòng rộng hơn đoạn",
       "lech_hai_cho": "bắt, lệch — dòng giao cả đoạn sửa khác (cặp nhầm)", "lech_xoa": "xoá: có dòng xoá cách mối 0,5–1,5 s",
       "nham_loai": "không bắt — dòng loại kia nằm trên chỗ sửa (nhầm loại)", "mat_dong": "không bắt — đỉnh ≥ ngưỡng nhưng không có dòng giao",
       "z05_1": "dưới ngưỡng: max gần mép 0,5–1 × ngưỡng", "z025_05": "dưới ngưỡng: 0,25–0,5 ×", "z0_025": "dưới ngưỡng: < 0,25 ×"}


def _win(a: np.ndarray, t: float, w: float) -> float:
    return float(a[max(0, int((t - w) / DT)):int((t + w) / DT) + 1].max(initial=0.0))


def _zbin(z: float) -> str:
    return "mat_dong" if z >= 1 else "z05_1" if z >= .5 else "z025_05" if z >= .25 else "z0_025"


def loai(r: dict, P: np.ndarray, tg: float, tx: float) -> list:
    """[(loai thao tac, nhom ton that)] cho moi thao tac 03 dang doan cua record r (tep Constraint 04 -> 'c04')."""
    from v6.natural import req_check as RC
    from experts.P4.do_dinh_vi import _edits03, _same
    rows = RC.live_rows(r)
    G, X = _same(rows, "ghep"), _same(rows, "xoa")
    ed = _edits03(r)
    out = []
    for e, ty in ed:
        if RC.constraint_reasons(r) is not None:
            out.append((ty, "c04"))
            continue
        if ty == "ghep":
            s, t = float(e["start"]), float(e["end"])
            hit = [x for x in G if RC.seg_match(e, x, ty)]
            if any(RC.edge_ok(e, x, ty) for x in G):
                c = "ok"
            elif hit:
                x = max(hit, key=lambda x: RC.iou((x["start"], x["end"]), (s, t)))
                other = [o for o, to in ed if to == "ghep" and o is not e and RC.iou((x["start"], x["end"]), (o["start"], o["end"])) > 0]
                c = "lech_hai_cho" if other else "lech_hep" if x["end"] - x["start"] < t - s else "lech_rong"
            elif any(RC.iou((x["start"], x["end"]), (s, t)) > 0 or min(RC.joint_dist(s, x), RC.joint_dist(t, x)) <= TOL for x in X):
                c = "nham_loai"
            else:
                c = _zbin(max(_win(P[:, 0], s, TOL), _win(P[:, 0], t, TOL)) / tg)
        else:
            j = RC.joint_of(e)
            if any(RC.joint_dist(j, x) <= TOL for x in X):
                c = "ok"
            elif any(RC.joint_dist(j, x) <= TOL for x in G):
                c = "nham_loai"
            elif any(RC.joint_dist(j, x) <= 1.5 for x in X):
                c = "lech_xoa"
            else:
                c = _zbin(_win(P[:, 1], j, 0.75) / tx)
        out.append((ty, c))
    return out


# ---------------------------------------------------------------- hoc
def hoc(bound: str, f03: float, limit: int = 0) -> str:
    from sklearn.ensemble import HistGradientBoostingClassifier as HGBC
    from v6.boundary import detect as D
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as Fu
    from experts.P4.do_dinh_vi import _edits03
    ctx = F9.Ctx9(bound, bound, "h2", Fu.NAT_SETS)
    t = GH._thr(ctx, f03)
    ids = [i for i in ctx.ids if any(ty == "ghep" for _, ty in _edits03({"_m": ctx.items[i]["meta"]}))]
    if limit:
        ids = ids[::max(1, len(ids) // limit)][:limit]
    M, tran = [], defaultdict(lambda: [0, 0, 0])              # tran[(lang, nhanh)] = [dong, de cu 0 (v3) dat, CO de cu dat]
    for i in ids:
        P = ctx.PB[i]
        dur, tg = len(P) * D.DT, ctx.t(t[0], i)
        E = [(e["start"], e["end"]) for e, ty in _edits03({"_m": ctx.items[i]["meta"]}) if ty == "ghep"]
        for r in D.decode_file(P, (tg, ctx.t(t[1], i)), dur):
            if r.get("via") != "ranh_gioi_ghep":
                continue
            x, br, tt = GH.nhanh(r, P, dur, tg, GH.BASE_V3)
            if max(GH._iou((x["start"], x["end"]), e) for e in E) <= 0:
                continue
            cs = GH.de_cu(P, None, x, r, br, tt, tg)
            ys = [any(max(abs(a - s), abs(b - e)) <= TOL for s, e in E) for (a, b), _ in cs]
            c = tran[(ctx.lang[i], br)]
            c[0] += 1; c[1] += ys[0]; c[2] += any(ys)
            M += [(f, y, ctx.fold[i], br) for (_, f), y in zip(cs, ys)]
    X = np.nan_to_num(np.array([m[0] for m in M], np.float32), nan=-1)
    y, fo, br = np.array([m[1] for m in M]), np.array([m[2] for m in M]), np.array([m[3] for m in M])
    rng = np.random.default_rng(7)
    out = {"bound": bound, "f03": f03, "n_de_cu": len(y), "tran": dict(tran), "models": {}}
    for v, gate in (("g", GH.GATE), ("gc", GH.GATE + ("capP0",))):
        m0 = np.isin(br, gate)
        fit = lambda m, yy=y: HGBC(**GH.HGB_KW).fit(X[m], yy[m])                       # noqa: E731
        ys = y.copy()
        ys[m0] = rng.permutation(y[m0])
        out["models"][v] = {"gate": gate, "oof": {k: fit(m0 & (fo != k)) for k in range(5)},
                            "xao": {k: fit(m0 & (fo != k), ys) for k in range(5)}, "full": fit(m0)}
        print(f"{v}: {m0.sum()} de cu, ti le duong {y[m0].mean():.3f}", flush=True)
    os.makedirs(CACHE, exist_ok=True)
    p = os.path.join(CACHE, f"req10_{bound.replace('gt_p4_', '')}{'_lim' if limit else ''}.pkl")
    pickle.dump(out, open(p + ".tmp", "wb"))
    os.replace(p + ".tmp", p)
    for k, c in sorted(out["tran"].items()):
        print(f"tran {k}: {c[0]} dong · de cu v3 dat {c[1] / c[0]:.3f} · CO de cu dat {c[2] / c[0]:.3f}")
    print("->", p)
    return p


# ---------------------------------------------------------------- patch (ban chep giai_ma_hoc.patch, doi ham diem)
def patch(Z10: dict | None, ZA1: dict, v: str = "g", che_do: str = "oof", diem: str = "pi"):
    """Z10 None = A1 nguyen ban (khong_ft, oof). diem: pi = P(Req 10) + IoU du doan · p = chi P(Req 10). che_do: oof | xao | full."""
    from v6.boundary import detect as D
    from v6.boundary import fuse9 as F9
    a1 = ZA1["models"]["khong_ft"]
    md = Z10["models"][v] if Z10 else None
    gate = md["gate"] if md else ZA1["gate"]
    orig = F9.Ctx9.rows03

    def chon(cands, k, khac):
        v3 = cands[0][0]
        ok = [c for c in cands if all(D._ov(c[0], o) <= 0.3 or D._ov(v3, o) > 0.3 for o in khac)]
        X = np.nan_to_num(np.array([f for _, f in ok], np.float32), nan=-1)
        if md is None:
            s = (a1["full"] if che_do == "full" else a1["oof"][k]).predict(X)
        else:
            m = md["full"] if che_do == "full" else md[che_do][k]
            s = m.predict_proba(X)[:, 1]
            if diem == "pi":
                s = s + (a1["full"] if che_do == "full" else a1["oof"][k]).predict(X)
        return ok[int(np.argmax(s))][0]

    def rows03(self, q: float) -> dict:
        if q not in self._r3:
            t = GH._thr(self, q)
            out = {}
            for i in self.ids:
                P = self.PB[i]
                dur, tg = len(P) * D.DT, self.t(t[0], i)
                r0s = D.decode_file(P, (tg, self.t(t[1], i)), dur)
                info = [GH.nhanh(r, P, dur, tg, ZA1["base"]) if r.get("via") == "ranh_gioi_ghep" else (r, None, None) for r in r0s]
                rows = [x for x, _, _ in info]
                for n, (r, (x, br, tt)) in enumerate(zip(r0s, info)):
                    if br in gate:
                        khac = [(o["start"], o["end"]) for m, o in enumerate(rows) if m != n]
                        a, b = chon(GH.de_cu(P, None, x, r, br, tt, tg), self.fold[i], khac)
                        rows[n] = {**x, "start": a, "end": b}
                for r in rows:
                    c = 0 if r["via"] == "ranh_gioi_ghep" else 1
                    r.update(kind="segment", nm=r["margin"] + self.t(t[c], i))
                out[i] = rows
            self._r3[q] = out
        return self._r3[q]
    F9.Ctx9.rows03 = rows03
    return lambda: setattr(F9.Ctx9, "rows03", orig)


# ---------------------------------------------------------------- do
def do_ctx(ctx, lg: str, f03: float, ids: list) -> dict:
    """Mot luot cham voi rows03 HIEN HANH: chi so + nhom ton that tung thao tac + dong gop Req 10 theo tep."""
    from v6.natural import req_check as RC
    from experts.P4.do_dinh_vi import contrib1011
    ctx._r3.clear()
    t = GH._thr(ctx, f03)
    rs = [r for r in ctx.records(f03, 0.005, 0.0025, 0.0, ids=ids)]
    m = RC.metrics(rs)
    S = sum(contrib1011(r) for r in rs)
    that = [r for r in rs if r["expected"] == "01" and r["final"] != "04"]
    fa = sum(bool({RC.row_type(x) for x in r["rows"]} & {"ghep", "xoa"}) for r in that)
    cat, per = Counter(), {}
    for r in rs:
        i = r["id"]
        L = loai(r, ctx.PB[i], ctx.t(t[0], i), ctx.t(t[1], i))
        cat.update(L)
        per[i] = (ctx.fold[i], sum(c == "ok" for ty, c in L if ty == "ghep"), sum(c != "c04" for ty, c in L if ty == "ghep"),
                  sum(c == "ok" for ty, c in L if ty == "xoa"), sum(c != "c04" for ty, c in L if ty == "xoa"))
    A = np.array(list(per.values()), float).reshape(-1, 5)
    return dict(lg=lg, r10g_1011=S[0] / S[1], r10x_1011=S[2] / S[3], r11=S[4] / max(S[5], 1), n11=int(S[5]),
                r10g=A[:, 1].sum() / A[:, 2].sum(), r10x=A[:, 3].sum() / A[:, 4].sum(), r10=float(m.get("10")),
                a7=float(m.get("7a")), b7=float(m.get("7b")), r4=float(m.get("4")), fa=(fa, len(that)), cat=cat, per=per,
                sig=tuple(sorted((r["id"], tuple(sorted(RC.row_type(x) for x in RC.live_rows(r)))) for r in rs)))


def dsel(new: dict, ref: dict, col: int = 1, B: int = 2000) -> tuple:
    """Delta Req 10 (mau so chinh thuc, cung mau so hai ben), SE bootstrap theo TEP, so fold duong."""
    ids = sorted(ref)
    a = np.array([new[i][col] - ref[i][col] for i in ids], float)
    n = np.array([ref[i][col + 1] for i in ids], float)
    W = np.random.default_rng(0).multinomial(len(ids), np.ones(len(ids)) / len(ids), size=B).astype(np.float32)
    d = (W @ a) / np.maximum(W @ n, 1)
    fo = np.array([ref[i][0] for i in ids])
    pos = sum(a[fo == k].sum() > 0 for k in range(5))
    return a.sum() / n.sum(), float(d.std()), pos


def chay(bound: str, f03: float, limit: int, modes: list) -> dict:
    """{ten giai ma: {lg: do_ctx(...)}} cho vi (b) va en (a)/(b1)."""
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as Fu
    R = defaultdict(dict)
    for lg, st, drop in (("vi", "v6natvi", ("vss",)), ("en", "v6naten", ())):
        ctx = F9.Ctx9(bound, bound, "h2", Fu.NAT_SETS, drop_real_src=drop)
        ids = [i for i in ctx.ids if ctx.items[i]["set"] == st and (lg == "en" or str(ctx.items[i]["meta"].get("source")) != "vss")]
        if limit:
            ids = ids[::max(1, len(ids) // limit)][:limit]
        ctx.ids = ids                                            # rows03 chi giai ma tep duoc cham (nguong van tu ctx.real)
        for name, mk in modes:
            undo = mk()
            try:
                R[name][lg] = do_ctx(ctx, lg, f03, ids)
            finally:
                undo()
            x = R[name][lg]
            print(f"{lg} {name}: R10 ghep {x['r10g']:.4f} (1011 {x['r10g_1011']:.4f}) xoa {x['r10x']:.4f} R11 {x['r11']:.4f} 7a {x['a7']:.3f}", flush=True)
        del ctx
    return R


def bang(bound: str, f03: float, R: dict, modes: list, g: str, x: str, limit: int, tran: dict) -> tuple:
    """(dong md, cong DAT?) — cong khoa truoc cho giai ma g so A1, doi chung xao nhan x."""
    ref = R["A1 (khong_ft)"]
    L = [f"# N1011 K07 — Req 10 mốc ≤ 500 ms ({time.strftime('%d/%m %H:%M')}; `{bound}`, kênh 03 {f03:.2%}; vi = (b) không VSS, en = (a)/(b1)"
         + (f"; SMOKE limit {limit}" if limit else "") + ")", "",
         "Hai mẫu số (Long chưa chốt): **[req_check]** = `v6/natural/req_check` theo HTML §3, bỏ tệp bị Constraint chuyển 04; **[1011]** = `do_dinh_vi.contrib1011` (số BRIEF / A1), tệp Constraint tính là trượt. Phân rã: % mẫu số [req_check]; dòng c04 = % mẫu số [1011].",
         "Δ / SE / fold+ so với A1, bootstrap 2 000 lần theo tệp, ghép cặp.", "",
         "| giải mã | vi R10 ghép [req_check] | vi R10 ghép [1011] | en R10 ghép [req_check] | en R10 ghép [1011] | vi R10 xoá [req_check] | vi R10 xoá [1011] | en R10 xoá [req_check] | en R10 xoá [1011] | Δ vi ghép [req_check] (SE) fold+ | Δ en ghép [req_check] (SE) fold+ | vi R11 | en R11 | vi 7a | en 7a | vi 7b | en 7b | vu oan vi / en | dòng y nguyên |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    D_ = {}
    for name in modes:
        r = R[name]
        dv, de = dsel(r["vi"]["per"], ref["vi"]["per"]), dsel(r["en"]["per"], ref["en"]["per"])
        D_[name] = (dv, de)
        yn = all(r[lg]["sig"] == R["v3"][lg]["sig"] for lg in ("vi", "en"))
        L.append(f"| {name} | {r['vi']['r10g']:.3f} | {r['vi']['r10g_1011']:.3f} | {r['en']['r10g']:.3f} | {r['en']['r10g_1011']:.3f} | {r['vi']['r10x']:.3f} | {r['vi']['r10x_1011']:.3f} | {r['en']['r10x']:.3f} | {r['en']['r10x_1011']:.3f} | "
                 f"{dv[0]:+.4f} ({dv[1]:.4f}) {dv[2]}/5 | {de[0]:+.4f} ({de[1]:.4f}) {de[2]}/5 | {r['vi']['r11']:.3f} | {r['en']['r11']:.3f} | "
                 f"{r['vi']['a7']:.3f} | {r['en']['a7']:.3f} | {r['vi']['b7']:.3f} | {r['en']['b7']:.3f} | "
                 f"{r['vi']['fa'][0]}/{r['vi']['fa'][1]} · {r['en']['fa'][0]}/{r['en']['fa'][1]} | {'có' if yn else 'KHÔNG'} |")
    (dv, de), (xv, xe) = D_[g], D_[x]
    r = R[g]
    c1 = dv[0] - 2 * dv[1] > 0 and de[0] - 2 * de[1] > 0
    c2 = xv[0] < dv[0] / 2 and xe[0] < de[0] / 2
    c3 = all(abs(r[lg]["a7"] - ref[lg]["a7"]) <= .005 and r[lg]["sig"] == R["v3"][lg]["sig"] and r[lg]["fa"] == ref[lg]["fa"] for lg in ("vi", "en"))
    c4 = r["vi"]["r11"] >= .816 and r["en"]["r11"] >= .817
    dat = c1 and c2 and c3 and c4
    f = lambda b: "✅" if b else "❌"  # noqa: E731
    L += ["", f"### Cổng khoá trước ({g} so A1)", "",
          f"- Δ − 2SE > 0 cả vi / en: {f(c1)} · xáo nhãn sập (Δxáo < Δ/2): {f(c2)} · 7a |Δ| ≤ 0,005, dòng + vu oan y nguyên: {f(c3)} · Req 11 ≥ 0,816 / 0,817: {f(c4)}"
          f" → **{'ĐẠT' if dat else 'KHÔNG ĐẠT'}**", ""]
    for name in ("A1 (khong_ft)", g):
        r = R[name]
        L += [f"### Phân rã tổn thất — {name} (% mẫu số [req_check]; dòng c04 = % mẫu số [1011])", "",
              "| nhóm | ghép vi | ghép en | xoá vi | xoá en |", "|---|---|---|---|---|"]
        for c in CAT + ("c04",):
            cells = []
            for ty in ("ghep", "xoa"):
                for lg in ("vi", "en"):
                    cc = r[lg]["cat"]
                    n_all = sum(v for (t_, _), v in cc.items() if t_ == ty)
                    n_off = n_all - cc[(ty, "c04")]
                    k = cc[(ty, c)]
                    cells.append(f"{100 * k / max(n_all if c == 'c04' else n_off, 1):.1f} % ({k})")
            L.append(f"| {TEN.get(c, 'tệp Constraint 04 (chỉ trong 1011)')} | " + " | ".join([cells[0], cells[1], cells[2], cells[3]]) + " |")
        L.append("")
    L += ["### Trần trong tập đề cử A1 (dòng ghép có giao, trước chọn)", "", "| ngôn ngữ · nhánh | dòng | đề cử v3 đạt Req 10 | CÓ đề cử đạt |", "|---|---|---|---|"]
    L += [f"| {k[0]} · {k[1]} | {c[0]} | {c[1] / c[0]:.3f} | {c[2] / c[0]:.3f} |" for k, c in sorted(tran.items())]
    return L, dat


def bao(bound: str, f03: float, out_md: str, limit: int = 0) -> bool:
    tag = bound.replace("gt_p4_", "")
    ZA1 = pickle.load(open(os.path.join(C.P4, "cache", f"giai_ma_hoc_{tag}.pkl"), "rb"))
    p10 = os.path.join(CACHE, f"req10_{tag}{'_lim' if limit else ''}.pkl")
    if not os.path.exists(p10):
        hoc(bound, f03, limit)
    Z10 = pickle.load(open(p10, "rb"))
    modes = [("v3", lambda: GH.patch_v3()), ("A1 (khong_ft)", lambda: patch(None, ZA1)),
             ("k07 g (P10+IoU)", lambda: patch(Z10, ZA1, "g")), ("k07 g (P10)", lambda: patch(Z10, ZA1, "g", diem="p")),
             ("k07 gc (P10+IoU, +capP0)", lambda: patch(Z10, ZA1, "gc")), ("k07 g xao", lambda: patch(Z10, ZA1, "g", "xao"))]
    R = chay(bound, f03, limit, modes)
    L, dat = bang(bound, f03, R, [m for m, _ in modes], "k07 g (P10+IoU)", "k07 g xao", limit, Z10["tran"])
    open(out_md, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("\n".join(L))
    print("->", out_md)
    return dat


def bao3(bound: str, f03: float, out_md: str) -> None:
    """3 dong vi (bao_3_dong) + en (bao_3_dong_en) duoi giai ma k07 g (P10+IoU, oof) - noi vao cuoi out_md (chay qua run_serial.sh)."""
    from experts.P4 import bao_3_dong as B3
    from experts.P4 import bao_3_dong_en as B3e
    tag = bound.replace("gt_p4_", "")
    ZA1 = pickle.load(open(os.path.join(C.P4, "cache", f"giai_ma_hoc_{tag}.pkl"), "rb"))
    Z10 = pickle.load(open(os.path.join(CACHE, f"req10_{tag}.pkl"), "rb"))
    tmp = os.path.join(CACHE, ".bao3_tmp.md")
    L = ["", f"### 3 dòng — {bound} · k07 g (P10+IoU, oof) @ {f03:.2%}", ""]
    for mod in (B3, B3e):
        undo = patch(Z10, ZA1, "g")
        try:
            sys.argv = [mod.__name__, "--bound", bound, "--f03", str(f03), "--out", tmp]
            mod.main()
        finally:
            undo()
        L += [ln for ln in open(tmp, encoding="utf-8").read().splitlines() if ln.startswith("|")] + [""]
    os.remove(tmp)
    open(out_md, "a", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("\n".join(L))


def selftest() -> None:
    P = np.zeros((500, 6), np.float32)
    P[100, 0] = 0.9; P[150, 1] = 0.6
    ed = [{"level2": "03_ghep_giong_that", "sub": "thay_that", "kind": "segment", "start": 2.0, "end": 3.0},
          {"level2": "03_ghep_giong_that", "sub": "cat_bo", "kind": "segment", "start": 3.0, "end": 3.0, "joint": 3.0},
          {"level2": "03_ghep_giong_that", "sub": "thay_that", "kind": "segment", "start": 6.0, "end": 7.0}]
    row = lambda a, b, via: {"level2": "03_ghep_giong_that", "kind": "segment", "start": a, "end": b, "via": via}  # noqa: E731
    r = {"final": "03", "rows": [row(1.9, 2.4, "ranh_gioi_ghep")], "_m": {"edits": ed}}
    assert loai(r, P, 1.0, 1.0) == [("ghep", "lech_hep"), ("xoa", "z05_1"), ("ghep", "z0_025")], loai(r, P, 1.0, 1.0)
    r["rows"] = [row(1.8, 3.2, "ranh_gioi_ghep"), row(6.6, 7.1, "ranh_gioi_xoa")]
    assert loai(r, P, 1.0, 0.2) == [("ghep", "ok"), ("xoa", "nham_loai"), ("ghep", "nham_loai")], loai(r, P, 1.0, 0.2)
    r["rows"] = [row(1.8, 7.2, "ranh_gioi_ghep")]
    assert loai(r, P, 1.0, 1.0) == [("ghep", "lech_hai_cho"), ("xoa", "nham_loai"), ("ghep", "lech_hai_cho")], loai(r, P, 1.0, 1.0)
    r["rows"] = [row(4.0, 4.4, "ranh_gioi_xoa")]
    assert loai(r, P, 1.0, 1.0) == [("ghep", "z05_1"), ("xoa", "lech_xoa"), ("ghep", "z0_025")], loai(r, P, 1.0, 1.0)
    r["final"], r["k1"] = "04", {"decision": "04", "reasons": ["on"]}
    assert {c for _, c in loai(r, P, 1.0, 1.0)} == {"c04"}
    print("req10 selftest dat")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("buoc", choices=["hoc", "bao", "bao3", "selftest"])
    ap.add_argument("--bound", default="gt_p4_vft4v_ns004")
    ap.add_argument("--f03", type=float, default=0.004)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(C.DEM, "N1011_K07_REQ10.md"))
    ap.add_argument("--dat", default="", help="tep danh dau ghi khi cong DAT")
    a = ap.parse_args()
    if a.buoc == "selftest":
        selftest()
    elif a.buoc == "hoc":
        hoc(a.bound, a.f03, a.limit)
    elif a.buoc == "bao3":
        bao3(a.bound, a.f03, a.out)
    else:
        ok = bao(a.bound, a.f03, a.out, a.limit)
        if a.dat:
            open(a.dat, "w").write("DAT\n" if ok else "KHONG\n")
