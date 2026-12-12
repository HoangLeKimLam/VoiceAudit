# -*- coding: utf-8 -*-
"""06/12 BAC2 (lanes/P4/moi_0612/BAO_BAC2.md): 7b GIA DINH V0-V4 — dong xoa SAI co tam <= 0,5 s tu mep thao tac ghep THAT
(V1 ghep_thay, V2 thay + chen) bo khoi phep dem (khong tp, khong fp); V3 / V4 = V1 / V2 tren tap bo tep *_ky (cach ii BAC1).
Doc records thuoc cuoi cua BAC1 (khong tao lai), goi ham P0 (req_check) + bac1 (boot, X_of, bac) + s5b.chi. Khong doi nguong / bound.
  bac2.py [--cd <records BAC1>] [--md experts/P4/n1206/bac2/out/bac2.md] [--B 500]   (kho goc, CPU vai phut)"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bac1"))
import bac1 as B1  # noqa: E402
from bac1 import CAY, RC, S3  # noqa: E402

TOL = 0.5
TEN = ("nen", "mulcqg")
BT = {"nen": "DU", "mulcqg": "MULCQG_DU"}
VAR = {"V0": (None, False), "V1": (("ghep_thay",), False), "V2": (("ghep_thay", "ghep_chen"), False),
       "V0k": (None, True), "V3": (("ghep_thay",), True), "V4": (("ghep_thay", "ghep_chen"), True)}
BACS = ("vung", "tb", "ky", "da", "khac", "that")


def tam(x: dict) -> float:
    return (float(x["start"]) + float(x["end"])) / 2


def mep(t: float, e: dict) -> float:
    return min(abs(t - float(e["start"])), abs(t - float(e["end"])))


def eds(r: dict) -> list:
    return [e for e in (r.get("_m") or {}).get("edits") or [] if RC.is_segment(e)]


def sai_xoa(r: dict) -> list:
    """dong xoa dang doan khong seg_match moi xoa that nao (= fp_xoa cua RC.contrib)."""
    xe = [e for e in eds(r) if RC.edit_type(e) == "xoa"]
    return [x for x in RC.live_rows(r) if RC.row_type(x) == "xoa" and RC.is_segment(x) and not any(RC.seg_match(e, x, "xoa") for e in xe)]


def bien(r: dict, ops) -> dict:
    """V1 / V2: bo dong xoa SAI sat mep (<= 0,5 s) mot thao tac ghep that co op trong ops; dong trung moi xoa that giu nguyen."""
    ge = [e for e in eds(r) if RC.edit_type(e) == "ghep" and e.get("op") in (ops or ())]
    bo = {id(x) for x in sai_xoa(r) if any(mep(tam(x), e) <= TOL for e in ge)} if ge else set()
    return {**r, "rows": [x for x in r.get("rows") or [] if id(x) not in bo]} if bo else r


def bat(e: dict, rows: list) -> bool:
    typ = RC.edit_type(e)
    return any(RC.row_type(y) == typ and RC.is_segment(y) and RC.seg_match(e, y, typ) for y in rows)


def giai_phau(rs: list) -> Counter:
    """(a) dong xoa sai theo edit (khong phai xoa) co mep gan tam nhat x trang thai x bac; (b) chieu nguoc; kiem cheo kieu D1S."""
    c = Counter()
    for r in rs:
        if RC.constraint_reasons(r) is not None:
            continue
        b, rows, E = B1.bac(r), RC.live_rows(r), eds(r)
        ne = [e for e in E if RC.edit_type(e) != "xoa"]
        ge = [e for e in E if RC.edit_type(e) == "ghep"]
        gr = [y for y in rows if RC.row_type(y) == "ghep" and RC.is_segment(y)]
        xe = [e for e in E if RC.edit_type(e) == "xoa"]
        for x in sai_xoa(r):
            t = tam(x); c["sai"] += 1
            e = min(ne, key=lambda q: mep(t, q), default=None)
            if e is not None and mep(t, e) <= TOL:
                nh = {"ghep_thay": "thay", "ghep_chen": "chen"}.get(e.get("op"), RC.edit_type(e)); tt = "bat" if bat(e, rows) else "sot"
            else:
                nh, tt = ("that" if r["expected"] == "01" else "khong_gan"), "-"
                if nh == "khong_gan":                                          # cach moi xoa that gan nhat (> 0,5 s theo dinh nghia)
                    d = min((RC.joint_dist(RC.joint_of(q), x) for q in xe), default=None)
                    c["kg|" + ("khong_co_moi_xoa" if d is None else "<=1s" if d <= 1 else "<=2s" if d <= 2 else ">2s")] += 1
            c[f"a|{nh}|{tt}|{b}"] += 1
            eg = [q for q in ge if mep(t, q) <= TOL]                          # = d1s.giai_phau
            c["d1s_" + ("khac" if not eg else "bat" if any(RC.seg_match(q, y, "ghep") for q in eg for y in gr) else "sot")] += 1
            c["d1s_that"] += r["expected"] == "01"
            c["v1_bo"] += any(q.get("op") == "ghep_thay" and mep(t, q) <= TOL for q in ge); c["v2_bo"] += bool(eg)
        for y in gr:                                                           # (b) dong ghep sai phu moi xoa that
            if any(RC.seg_match(e, y, "ghep") for e in ge):
                continue
            c[f"b|ghep_sai|{b}"] += 1
            d = [RC.joint_dist(RC.joint_of(e), y) for e in xe]
            c[f"b|ghep_sai_phu05|{b}"] += any(v <= TOL + 1e-9 for v in d); c[f"b|ghep_sai_chua|{b}"] += any(v == 0 for v in d)
        for e in xe:
            cov = any(RC.joint_dist(RC.joint_of(e), y) <= TOL + 1e-9 for y in gr)
            c[f"b|moi_{'bat' if bat(e, rows) else 'sot'}_{'phu' if cov else 'khong'}|{b}"] += 1
    return c


def chay(a) -> dict:
    import s5b
    D = {t: {s: pickle.load(open(os.path.join(a.cd, f"rec_{t}_{s}.pkl"), "rb")) for s in S3} for t in TEN}
    J = {"diem": {}, "boot": {}, "gp": {}, "v0": {}}
    for lg in ("vi", "en"):
        ids = [r["id"] for r in D[TEN[0]][S3[0]][lg]]
        assert all([r["id"] for r in D[t][s][lg]] == ids for t in TEN for s in S3), lg
        X = {}
        for t in TEN:
            for s in S3:
                rs = D[t][s][lg]
                for V, (ops, noky) in VAR.items():
                    rv = [bien(r, ops) for r in rs if not (noky and r["kind"].endswith("_ky"))]
                    X[t, V, s] = B1.X_of(rv)
                    if V == "V0":
                        m = RC.metrics(rv); J["v0"][f"{t}|{lg}|{s}"] = s5b.chi(rv) | {"7b_P": float(m["7b_P"]), "7b_R": float(m["7b_R"])}
                        J["gp"][f"{t}|{lg}|{s}"] = dict(giai_phau(rv))
                d0 = RC.finish(dict(zip(RC.FEATS, X[t, "V0", s].sum(0))))[0]
                assert abs(d0["7b"] - J["v0"][f"{t}|{lg}|{s}"]["7b"]) < 1e-12
                for V in VAR:
                    S = dict(zip(RC.FEATS, X[t, V, s].sum(0))); d = RC.finish(S)[0]
                    J["diem"][f"{t}|{lg}|{V}|{s}"] = {"7b": float(d["7b"]), "P": float(d["7b_P"]), "R": float(d["7b_R"]), "tp": S["tp_xoa"], "fp": S["fp_xoa"],
                                                    "hr": S["hr_xoa"], "nr": S["nr_xoa"], "7a": float(d["7a"]), "10": float(d["10"]), "11": float(d["11"])}
                for V, W in (("V1", "V0"), ("V2", "V0"), ("V3", "V0k"), ("V4", "V0k")):   # chi fp_xoa doi
                    p, q = J["diem"][f"{t}|{lg}|{V}|{s}"], J["diem"][f"{t}|{lg}|{W}|{s}"]
                    assert all(p[k] == q[k] for k in ("tp", "hr", "nr", "7a", "10", "11")), (t, lg, V, s)
                g = J["gp"][f"{t}|{lg}|{s}"]; dd = J["diem"]
                assert g["sai"] == dd[f"{t}|{lg}|V0|{s}"]["fp"]
                assert dd[f"{t}|{lg}|V0|{s}"]["fp"] - dd[f"{t}|{lg}|V1|{s}"]["fp"] == g.get("v1_bo", 0)
                assert dd[f"{t}|{lg}|V0|{s}"]["fp"] - dd[f"{t}|{lg}|V2|{s}"]["fp"] == g.get("v2_bo", 0)
        for Vs, noky in ((("V0", "V1", "V2"), False), (("V0k", "V3", "V4"), True)):
            real = np.array([r["expected"] == "01" for r in D[TEN[0]][S3[0]][lg] if not (noky and r["kind"].endswith("_ky"))])
            bs = B1.boot({f"{t}|{V}": [X[t, V, s] for s in S3] for t in TEN for V in Vs}, real, a.B, keys=("7b",))
            for k, x in bs.items():
                x = x["7b"]; J["boot"][f"{k}|{lg}"] = {"q05": float(np.quantile(x, .05)), "q95": float(np.quantile(x, .95)), "p065": float(np.mean(x >= 0.65)), "tb": float(x.mean())}
            for t in TEN:
                for V in Vs[1:]:
                    dx = bs[f"{t}|{V}"]["7b"] - bs[f"{t}|{Vs[0]}"]["7b"]; J["boot"][f"{t}|{V}-{Vs[0]}|{lg}"] = {"q05": float(np.quantile(dx, .05)), "q95": float(np.quantile(dx, .95))}
        print(lg, "xong", flush=True)
    for t, sub in (("nen", ""), ("mulcqg", "mulcqg/")):                       # kiem cheo cuoi_A1R json
        for s in S3:
            p = os.path.join(CAY, "experts", "P4", "cache", "n1126_gmh", sub, f"cuoi_A1R_{s}.json")
            g = json.load(open(p)) if os.path.exists(p) else None
            J["v0"][f"{t}|gmh|{s}"] = None if g is None else max(abs(g[lg][k] - J["v0"][f"{t}|{lg}|{s}"][k]) for lg in ("vi", "en") for k in ("7a", "7b"))
    return J


def viet(J: dict, md: str) -> None:
    v = lambda x, d=4: "–" if x is None or x != x else f"{x:.{d}f}".replace(".", ",")  # noqa: E731
    tb = lambda f: float(np.mean([f(s) for s in S3]))  # noqa: E731
    L = ["# BAC2 — bảng tự sinh (`experts/P4/n1206/bac2/bac2.py`)", ""]
    for lg in ("vi", "en"):
        L += [f"## 7b {lg} theo biến thể — TB 3 nền; KTC 90 % / P(≥ 0,65) từ bootstrap tệp {len(S3)} nền × 500", "",
              "| biến thể | " + " | ".join(f"{BT[t]} 7b | KTC 90 % | P(≥ 0,65) | P (prec) | R | dòng xoá sai / nền | theo nền" for t in TEN) + " |", "|---|" + "---|" * 7 * len(TEN)]
        for V in VAR:
            cel = []
            for t in TEN:
                d = lambda k: tb(lambda s: J["diem"][f"{t}|{lg}|{V}|{s}"][k])  # noqa: E731
                b = J["boot"][f"{t}|{V}|{lg}"]
                cel.append(f"{v(d('7b'))} | [{v(b['q05'], 3)}; {v(b['q95'], 3)}] | {v(b['p065'], 2)} | {v(d('P'), 3)} | {v(d('R'), 3)} | {v(d('fp'), 1)} | "
                           + " / ".join(v(J["diem"][f"{t}|{lg}|{V}|{s}"]["7b"], 3) for s in S3))
            L.append(f"| {V} | " + " | ".join(cel) + " |")
        L += ["", "Δ cặp (bootstrap) " + "; ".join(f"{BT[t]} {k.split('|')[1]} [{v(J['boot'][k]['q05'], 3)}; {v(J['boot'][k]['q95'], 3)}]"
                                                  for t in TEN for k in J["boot"] if k.startswith(t + "|") and "-" in k and k.endswith("|" + lg)), ""]
    TN = {"thay": "mép ghép thay", "chen": "mép ghép chèn", "02_nen_cuc_bo": "mép nen_cuc_bo", "02_giong_cuc_bo": "mép giong_cuc_bo", "may": "mép giọng máy",
          "khong_gan": "không gần gì", "that": "tệp thật"}
    for lg in ("vi", "en"):
        for t in TEN:
            gp = lambda k: tb(lambda s: J["gp"][f"{t}|{lg}|{s}"].get(k, 0))  # noqa: E731
            keys = sorted({"|".join(k.split("|")[1:3]) for s in S3 for k in J["gp"][f"{t}|{lg}|{s}"] if k.startswith("a|")}, key=lambda z: (list(TN).index(z.split("|")[0]), z))
            L += [f"## (a) Dòng xoá sai {lg}, {BT[t]} — edit gần nhất (mép ≤ 0,5 s) × trạng thái × bậc, TB / nền (tổng {v(gp('sai'), 1)})", "",
                  "| nhóm | thao tác đó | " + " | ".join({**B1.TENV, "khac": "khác (toàn cục / máy)", "that": "tệp thật"}[b] for b in BACS) + " | tổng |", "|---|---|" + "---|" * (len(BACS) + 1)]
            for k in keys:
                nh, tt = k.split("|")
                L.append(f"| {TN.get(nh, nh)} | {'đã bắt' if tt == 'bat' else 'sót' if tt == 'sot' else '–'} | "
                         + " | ".join(v(gp(f"a|{k}|{b}"), 1) for b in BACS) + f" | {v(sum(gp(f'a|{k}|{b}') for b in BACS), 1)} |")
            L += ["", f"Kiểm chéo kiểu D1S: mép ghép sót {v(gp('d1s_sot'), 1)}, đã bắt {v(gp('d1s_bat'), 1)}, chỗ khác {v(gp('d1s_khac'), 1)} (tệp thật {v(gp('d1s_that'), 1)}); "
                      f"dòng bỏ ở V1 {v(gp('v1_bo'), 1)}, ở V2 {v(gp('v2_bo'), 1)}. «Không gần gì» theo khoảng cách tới mối xoá thật gần nhất: "
                      + ", ".join(f"{q} {v(gp('kg|' + q), 1)}" for q in ("<=1s", "<=2s", ">2s", "khong_co_moi_xoa")) + ".", ""]
    L += ["## (b) Chiều ngược — TB / nền", "", "| lg | bound | dòng ghép sai | … phủ mối xoá thật ≤ 0,5 s | … chứa hẳn mối | mối xoá ĐÃ BẮT có dòng ghép phủ | mối xoá ĐÃ BẮT không | mối xoá SÓT có dòng ghép phủ | mối xoá SÓT không |",
          "|---|---|---|---|---|---|---|---|---|"]
    for lg in ("vi", "en"):
        for t in TEN:
            gb = lambda k: tb(lambda s: sum(x for q, x in J["gp"][f"{t}|{lg}|{s}"].items() if q.startswith(f"b|{k}|")))  # noqa: E731
            L.append(f"| {lg} | {BT[t]} | " + " | ".join(v(gb(k), 1) for k in ("ghep_sai", "ghep_sai_phu05", "ghep_sai_chua", "moi_bat_phu", "moi_bat_khong", "moi_sot_phu", "moi_sot_khong")) + " |")
    L += ["", "## (c) V0 đối chiếu (`s5b.chi`), TB 3 nền", "", "| lg | bound | 7a | 7b | 10P4 | 11P4 | Req 4 | 10 hệ thống | 11 hệ thống | max \\|Δ\\| 7a/7b vs cuoi_A1R json |", "|---|---|---|---|---|---|---|---|---|---|"]
    for lg in ("vi", "en"):
        for t in TEN:
            c = lambda k: tb(lambda s: J["v0"][f"{t}|{lg}|{s}"][k])  # noqa: E731
            dg = [J["v0"][f"{t}|gmh|{s}"] for s in S3]
            L.append(f"| {lg} | {BT[t]} | " + " | ".join(v(c(k)) for k in ("7a", "7b", "10P4", "11P4")) + f" | {v(100 * c('4'), 2)} % | {v(c('10'))} | {v(c('11'))} | "
                     + ("–" if None in dg else f"{max(dg):.1e}") + " |")
    s = "\n".join(L) + "\n"; open(md, "w", encoding="utf-8").write(s); print(s)


def roi_giai_ma(a) -> None:
    """(d) mo ta, them 23:32: moi xoa that SOT o V0 ma cot 1 (xoa) cua OOF bound co dinh >= nguong b1 (= Ctx9.th q 0,005, tinh lai) trong +-0,5 s.
    Ly do theo thu tu: iii final != 03; i dong ghep joint_dist <= 0,5; ii dong xoa cach 0,5-2 s; iv khong ro. Can tren: moi moi them 1 dong xoa dung."""
    q, J, L = 0.005, {}, []
    lang = lambda r: str(r["_m"].get("lang") or ("en" if r["set"] == "v6naten" else "vi"))[:2]  # noqa: E731  (= Ctx9.lang)
    for t in TEN:
        for s in S3:
            R = pickle.load(open(os.path.join(a.cd, f"rec_{t}_{s}.pkl"), "rb")); rs = R["vi"] + R["en"]
            PB = pickle.load(open(os.path.join(CAY, ".tmp_v6", "cache", f"boundary_oof_{B1.PAT[t].format(s=s)}.pkl"), "rb"))
            real = [r for r in rs if r["expected"] == "01"]; mb = {r["id"]: float(np.asarray(PB[r["id"]], np.float32)[:, 1].max()) for r in real}
            th = {(lg, f): float(np.quantile([mb[r["id"]] for r in real if r["_m"]["fold"] != f and lang(r) == lg], 1 - q, method="higher"))
                  for lg in {lang(r) for r in real} for f in range(5)}
            c = Counter()
            for lg in ("vi", "en"):   # en: mot phan dong xoa khong do cot 1 @ q 0,005 sinh (A2X / A1R), chua soi
                dv = [abs(x["nm"] - x["margin"] - th[lang(r), r["_m"]["fold"]]) for r in R[lg] for x in r.get("rows") or [] if x.get("via") == "ranh_gioi_xoa" and "nm" in x]
                c[f"kiem_n|{lg}"], c[f"kiem_khop|{lg}"] = len(dv), sum(d <= 1e-5 for d in dv)
            for lg in ("vi", "en"):
                for r in R[lg]:
                    if RC.constraint_reasons(r) is not None:
                        continue
                    cc = RC.contrib(r)
                    for k in ("tp_xoa", "fp_xoa", "hr_xoa", "nr_xoa"):
                        c[f"{lg}|{k}"] += cc[k]
                    rows, b = RC.live_rows(r), B1.bac(r)
                    xr = [x for x in rows if RC.row_type(x) == "xoa" and RC.is_segment(x)]
                    gr = [x for x in rows if RC.row_type(x) == "ghep" and RC.is_segment(x)]
                    P = np.asarray(PB[r["id"]], np.float32)[:, 1]; tk = (np.arange(len(P)) + 0.5) * 0.02
                    for e in eds(r):
                        if RC.edit_type(e) != "xoa" or any(RC.seg_match(e, x, "xoa") for x in xr):
                            continue
                        j = RC.joint_of(e); w = np.abs(tk - j) <= TOL; c[f"{lg}|sot|{b}"] += 1
                        if not w.any() or P[w].max() < th[lang(r), r["_m"]["fold"]]:
                            continue
                        ly = ("iii" if r["final"] != "03" else "i" if any(RC.joint_dist(j, x) <= TOL + 1e-9 for x in gr)
                              else "ii" if any(RC.joint_dist(j, x) <= 2 for x in xr) else "iv")
                        c[f"{lg}|vuot|{b}"] += 1; c[f"{lg}|{ly}|{b}"] += 1
            J[f"{t}|{s}"] = dict(c); print(t, s, "kiem nguong", {k: v for k, v in c.items() if k.startswith("kiem")}, flush=True)
    v = lambda x, d=1: f"{x:.{d}f}".replace(".", ",")  # noqa: E731
    BB = ("vung", "tb", "ky", "da", "khac")
    L += ["## (d) Mối xoá SÓT có đỉnh cột xoá ≥ ngưỡng b1 trong ±0,5 s («rơi ở bước giải mã»), TB / nền — mô tả, GIẢ ĐỊNH ở cột cuối", "",
          "Kiểm ngưỡng — số dòng xoá có nm − margin = ngưỡng b1 tính lại (|Δ| ≤ 1e-5) / số dòng xoá: " + "; ".join(f"{BT[t]} {s} vi {J[f'{t}|{s}']['kiem_khop|vi']}/{J[f'{t}|{s}']['kiem_n|vi']}, en {J[f'{t}|{s}']['kiem_khop|en']}/{J[f'{t}|{s}']['kiem_n|en']}" for t in TEN for s in S3)
          + ". vi khớp trọn. en: phần còn lại do đường sinh dòng khác của A2X / A1R (ở vft4v: 79 dòng khớp ngưỡng b1 tại q 0,004, 172 không khớp ngưỡng nào; chưa soi) ⇒ cột en của (d) chỉ là xấp xỉ.", "",
          "| lg | bound | bậc | mối sót | đỉnh ≥ ngưỡng | (i) dòng ghép phủ | (ii) dòng xoá lệch 0,5–2 s | (iii) final ≠ 03 | (iv) không rõ |", "|---|---|---|---|---|---|---|---|---|"]
    for lg in ("vi", "en"):
        for t in TEN:
            g = lambda k, bs=BB: float(np.mean([sum(J[f"{t}|{s}"].get(f"{lg}|{k}|{b}", 0) for b in bs) for s in S3]))  # noqa: E731
            for b in BB + ("*",):
                bs = BB if b == "*" else (b,)
                if g("sot", bs) or b == "*":
                    L.append(f"| {lg} | {BT[t]} | {'gộp' if b == '*' else {**B1.TENV, 'khac': 'khác'}[b]} | " + " | ".join(v(g(k, bs)) for k in ("sot", "vuot", "i", "ii", "iii", "iv")) + " |")
    L += ["", "| lg | bound | 7b V0 | 7b nếu mọi mối «đỉnh ≥ ngưỡng» được bắt (tp + n, hr + n, fp giữ) | theo nền |", "|---|---|---|---|---|"]
    for lg in ("vi", "en"):
        for t in TEN:
            f0, f1_ = [], []
            for s in S3:
                c = J[f"{t}|{s}"]; n = sum(c.get(f"{lg}|vuot|{b}", 0) for b in BB); tp, fp, hr, nr = (c[f"{lg}|{k}"] for k in ("tp_xoa", "fp_xoa", "hr_xoa", "nr_xoa"))
                f0.append(B1.f1(tp, fp, hr, nr)[0]); f1_.append(B1.f1(tp + n, fp, hr + n, nr)[0])
            L.append(f"| {lg} | {BT[t]} | {v(np.mean(f0), 4)} | {v(np.mean(f1_), 4)} | " + " / ".join(v(x, 3) for x in f1_) + " |")
    md = a.md.replace(".md", "_d.md"); json.dump(J, open(md.replace(".md", ".json"), "w"), indent=1)
    open(md, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


def luoi_e(a) -> None:
    """(e) mo ta, MULCQG_DU vi (BAO_BAC2 bao kem e): dong xoa sai do luoi sinh (DU khong co dong xoa tam <= 0,25 s), khoang cach toi mep ghep /
    moi xoa / dinh z >= Z0, «trung» (cung dinh sinh, dong khac gan dinh hon), nhom khong-gan, can uoc «moi dinh z mot dong» o V0 / V1 / V3."""
    from scipy.signal import find_peaks
    Z0 = {0: 4.25, 1: 4.25, 2: 4.2890625, 3: 4.25, 4: 3.939453125}          # cache/n1205_i8du/luoi_du_dung.log (dung MULCQG_DU)
    ZL = pickle.load(open(os.path.join(CAY, "experts", "P4", "cache", "n1205_luoimu", "all.pkl"), "rb")); DT = 0.02
    BD = ((0.1, "0–0,1"), (0.25, "0,1–0,25"), (0.5, "0,25–0,5"), (1.0, "0,5–1"), (float("inf"), "> 1"))
    dai = lambda d: "không có" if d is None else next(n for x, n in BD if d <= x)  # noqa: E731
    gan = lambda t, xs: min((abs(t - u) for u in xs), default=None)  # noqa: E731
    J = {}
    for s in S3:
        R = {t: {r["id"]: r for r in pickle.load(open(os.path.join(a.cd, f"rec_{t}_{s}.pkl"), "rb"))["vi"]} for t in TEN}
        PB = {t: pickle.load(open(os.path.join(CAY, ".tmp_v6", "cache", f"boundary_oof_{B1.PAT[t].format(s=s)}.pkl"), "rb")) for t in TEN}
        c, RD = Counter(), []
        for i, r in R["mulcqg"].items():
            hs = ZL.get(i) or []; p1 = np.asarray(PB["mulcqg"][i], np.float32)[:, 1]; p0 = np.asarray(PB["nen"][i], np.float32)[:, 1]
            ks = np.flatnonzero(p1 > p0); D = [int(g[np.argmax((p1 - p0)[g])]) for g in np.split(ks, np.flatnonzero(np.diff(ks) > 1) + 1) if len(g)]
            c["cum"] += len(D)

            def dinh(d):                                                       # = cuc_bo.zloc tren cua so +-0,5 s quanh khung d, tra vi tri
                best = None
                for h, (_, _, hop, z) in enumerate(hs):
                    a_, b_ = max(int((d * DT - 0.5) / hop), 0), int((d * DT + 0.5) / hop) + 1; w = np.asarray(z, np.float32)[a_:b_]
                    if len(w) and (best is None or w.max() > best[3]):
                        best = (h, a_ + int(np.argmax(w)), (a_ + int(np.argmax(w))) * hop, float(w.max()))
                return best
            gen = {d: dinh(d) for d in D}
            pkt = [k * hop for _, _, hop, z in hs for k in find_peaks(np.asarray(z, float), height=Z0[r["_m"]["fold"]])[0]]
            xr = [x for x in RC.live_rows(r) if RC.row_type(x) == "xoa" and RC.is_segment(x)]
            src = {}
            for x in xr:
                ds = [d for d in D if float(x["start"]) <= (d + 0.5) * DT <= float(x["end"])]
                g = gen.get(min(ds, key=lambda d: abs((d + 0.5) * DT - tam(x)), default=None))
                src[id(x)] = g[:3] if g else None
            du = [tam(y) for y in RC.live_rows(R["nen"][i]) if RC.row_type(y) == "xoa" and RC.is_segment(y)]
            moi = {id(x) for x in xr if gan(tam(x), du) is None or gan(tam(x), du) > 0.25}
            E = eds(r); mg = [float(e[k]) for e in E if RC.edit_type(e) == "ghep" for k in ("start", "end")]
            xj = [RC.joint_of(e) for e in E if RC.edit_type(e) == "xoa"]; ne = [e for e in E if RC.edit_type(e) != "xoa"]
            sai = {id(x) for x in sai_xoa(r)} if RC.constraint_reasons(r) is None else set()
            for x in xr:
                if id(x) not in sai:
                    continue
                t, g = tam(x), src[id(x)]
                kg = r["expected"] != "01" and not xj and not any(mep(t, e) <= TOL for e in ne)        # nhom 19,7 (bang 3)
                if kg:
                    c["e3|n"] += 1; c["e3|moi"] += id(x) in moi
                    c["e3|" + (dai(gan(g[2], mg)) if g else "không được lưới đẩy")] += 1
                if id(x) not in moi:
                    continue
                c["n"] += 1; c["day" if g else "khong_day"] += 1
                for k, d in (("a", gan(t, mg)), ("b", gan(t, xj)), ("c", gan(t, pkt))):
                    c[f"e1{k}|{dai(d)}"] += 1
                c["trung"] += bool(g) and any(y is not x and src[id(y)] and src[id(y)][:2] == g[:2] and abs(tam(y) - g[2]) < abs(t - g[2]) for y in xr)
            bo = set()                                                         # (e4) moi dinh mot dong
            for key in {v[:2] for v in src.values() if v}:
                grp = sorted((x for x in xr if src[id(x)] and src[id(x)][:2] == key), key=lambda x: abs(tam(x) - src[id(x)][2]))
                bo |= {id(x) for x in grp[1:] if id(x) in moi}
            c["e4|bo"] += len(bo); c["e4|bo_sai"] += len(bo & sai)
            RD.append({**r, "rows": [x for x in r.get("rows") or [] if id(x) not in bo]} if bo else r)
        for nm, rs in (("goc", list(R["mulcqg"].values())), ("1dinh", RD)):
            for V in ("V0", "V1", "V3"):
                ops, noky = VAR[V]; Sx = dict(zip(RC.FEATS, B1.X_of([bien(r, ops) for r in rs if not (noky and r["kind"].endswith("_ky"))]).sum(0)))
                d = RC.finish(Sx)[0]; c[f"e4|{nm}|{V}|7b"], c[f"e4|{nm}|{V}|tp"], c[f"e4|{nm}|{V}|fp"], c[f"e4|{nm}|{V}|hr"] = float(d["7b"]), Sx["tp_xoa"], Sx["fp_xoa"], Sx["hr_xoa"]
        J[s] = dict(c); print(s, {k: v for k, v in c.items() if not k.startswith("e1")}, flush=True)
    v = lambda x, d=1: f"{x:.{d}f}".replace(".", ",")  # noqa: E731
    m = lambda k: float(np.mean([J[s].get(k, 0) for s in S3]))  # noqa: E731
    BN = [n for _, n in BD] + ["không có"]
    L = ["## (e) Dòng xoá sai «do lưới sinh» của MULCQG_DU (vi), TB / nền — mô tả", "",
         f"Cụm khung được lưới cộng (bound MULCQG − DU, cột xoá): {v(m('cum'))} / nền (log dựng: cộng 460 / 497 / 494). "
         f"Dòng xoá sai do lưới sinh (DU không có dòng xoá tâm ≤ 0,25 s): {v(m('n'))}, trong đó được lưới đẩy {v(m('day'))}, không {v(m('khong_day'))}.", "",
         "| khoảng cách từ tâm dòng | " + " | ".join(BN) + " |", "|---|" + "---|" * len(BN)]
    for k, nm in (("a", "(a) mép ghép thật gần nhất"), ("b", "(b) mối xoá thật gần nhất"), ("c", "(c) đỉnh z ≥ Z0 gần nhất")):
        L.append(f"| {nm} | " + " | ".join(v(m(f"e1{k}|{b}")) for b in BN) + " |")
    L += ["", f"(e2) «trùng» (đỉnh sinh đã sinh một dòng xoá khác gần đỉnh hơn): {v(m('trung'))} / {v(m('n'))} dòng.", "",
          f"(e3) nhóm «không gần gì, tệp không có mối xoá»: {v(m('e3|n'))} dòng / nền (do lưới sinh {v(m('e3|moi'))}); khoảng cách từ ĐỈNH SINH tới mép ghép thật gần nhất: "
          + ", ".join(f"{b} {v(m('e3|' + b))}" for b in BN + ["không được lưới đẩy"]) + ".", "",
          f"(e4) GIẢ ĐỊNH «mỗi đỉnh z một dòng» (không dựng lại, ngưỡng giữ nguyên ⇒ cận ước lượng): bỏ {v(m('e4|bo'))} dòng / nền, trong đó {v(m('e4|bo_sai'))} dòng sai.", "",
          "| biến thể | 7b vi gốc | 7b vi «một đỉnh một dòng» | tp gốc → mới | fp gốc → mới | mối bắt gốc → mới | 7b mới theo nền |", "|---|---|---|---|---|---|---|"]
    for V in ("V0", "V1", "V3"):
        L.append(f"| {V} | {v(m(f'e4|goc|{V}|7b'), 4)} | {v(m(f'e4|1dinh|{V}|7b'), 4)} | {v(m(f'e4|goc|{V}|tp'))} → {v(m(f'e4|1dinh|{V}|tp'))} | "
                 f"{v(m(f'e4|goc|{V}|fp'))} → {v(m(f'e4|1dinh|{V}|fp'))} | {v(m(f'e4|goc|{V}|hr'))} → {v(m(f'e4|1dinh|{V}|hr'))} | "
                 + " / ".join(v(J[s][f"e4|1dinh|{V}|7b"], 3) for s in S3) + " |")
    md = a.md.replace(".md", "_e.md"); json.dump(J, open(md.replace(".md", ".json"), "w"), indent=1)
    open(md, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cd", default=os.path.join(CAY, "experts", "P4", "cache", "n1206_bac1"))
    ap.add_argument("--md", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "bac2.md")); ap.add_argument("--B", type=int, default=500)
    ap.add_argument("--d", action="store_true", help="chi bang (d)"); ap.add_argument("--e", action="store_true", help="chi bang (e)")
    a = ap.parse_args(); os.makedirs(os.path.dirname(a.md), exist_ok=True)
    if a.d or a.e:
        (roi_giai_ma if a.d else luoi_e)(a); sys.exit()
    J = chay(a); json.dump(J, open(a.md.replace(".md", ".json"), "w"), indent=1, ensure_ascii=False, default=float); viet(J, a.md)
