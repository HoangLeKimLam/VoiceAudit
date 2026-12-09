# -*- coding: utf-8 -*-
"""Bo danh gia & ghep nhanh P3 v4 — do MOT nhanh hoac TO HOP nhieu nhanh tren:
  1) OOF he thong natvi / naten (`evalp3.P3Eval`, dung nguong & ngan sach ghep_thu: f03=0.005, freg=0.005, fh=0.0025):
     Req 1-5, F1 rieng 02_nen_toan_cuc, Req 10/11 rieng doan 02, TPR dung loai 4 thao tac, FA tung kenh, AUC dau.
  2) Bo ngoai & cong cu giu kin (`p3nen`, `p3ai_nen`, `p3giong`, `p3vc`, `p3dai` nhieu nguoi):
     dung CHINH nguong he thong (phan vi 1-q tep THAT natvi/naten o fold khac, cung ngon ngu) ->
     khong bao gio ro ri nguong sang bo ngoai!

CLI: python experts/P3/p3_v4/src/eval_meta_v4.py --report <ten> [...]"""
from __future__ import annotations

import json
import os
import pickle
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
V4_DIR = os.path.dirname(HERE)
P3_DIR = os.path.dirname(V4_DIR)
BASE = os.path.dirname(os.path.dirname(P3_DIR))
V2_DIR = os.path.join(P3_DIR, "p3_v2")
for p in (BASE, V2_DIR, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

CACHE = os.path.join(BASE, ".tmp_v6", "cache")
EXT_SETS = ("p3nen", "p3ai_nen", "p3giong", "p3vc", "p3dai")


def lg(p):
    p = np.clip(np.asarray(p, np.float32), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def sg(x, temp: float = 1.0):
    return (1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, np.float64) / temp, -30.0, 30.0)))).astype(np.float32)


def align_and_combine_2ch(dsp_l: dict, vc_l: dict, E, q: float = 0.0025, delta_vc: float = 0.5, is_frame: bool = False) -> dict:
    """Chuan hoa nguong duoi tep THAT OOF (khong ro ri fold!) cho (dsp, vc) roi gop max(dsp_norm, vc_norm - delta_vc).
    Tra ve xac suat sigmoid(logit_norm / 2.5) khong bao gio bao hoa float16!"""
    # Collect per-file real scores on E.ctx.real
    real_ids = [i for i in E.ctx.real if i in dsp_l and i in vc_l]
    sc_d = {i: float(np.max(dsp_l[i])) if is_frame else float(dsp_l[i]) for i in real_ids}
    sc_v = {i: float(np.max(vc_l[i])) if is_frame else float(vc_l[i]) for i in real_ids}
    # Compute fold-safe (lang, fold) shift + scale (IQR or std on real)
    sh = {}
    for lg_ in ("vi", "en"):
        for f in range(5):
            r = [i for i in real_ids if E.ctx.lang[i] == lg_ and E.ctx.fold[i] != f]
            vd = np.array([sc_d[i] for i in r], np.float64)
            vv = np.array([sc_v[i] for i in r], np.float64)
            td = float(np.quantile(vd, 1.0 - q)) if len(vd) else 0.0
            tv = float(np.quantile(vv, 1.0 - q)) if len(vv) else 0.0
            sd = float(max(np.std(vd), 0.5)) if len(vd) else 1.0
            sv = float(max(np.std(vv), 0.5)) if len(vv) else 1.0
            sh[(lg_, f)] = (td, sd, tv, sv)
    # Map every id to its (lang, fold)
    from v6.boundary import detect as D
    import data_index as DI
    recs = DI.load_all_records(include_app=True)
    out = {}
    for i in set(dsp_l) | set(vc_l):
        if i in E.ctx.lang:
            lg_, f = E.ctx.lang[i], int(E.ctx.fold[i])
        elif i in recs:
            lg_, f = recs[i]["lang"], int(recs[i]["fold"])
        else:
            lg_, f = "vi", 0
        td, sd, tv, sv = sh.get((lg_, f), (0.0, 1.0, 0.0, 1.0))
        a = (np.asarray(dsp_l[i], np.float32) - td) / sd if i in dsp_l else None
        b = (np.asarray(vc_l[i], np.float32) - tv) / sv - delta_vc if i in vc_l else None
        if a is None:
            z = b
        elif b is None:
            z = a
        else:
            if is_frame:
                n = min(len(a), len(b))
                z = np.maximum(a[:n], b[:n])
            else:
                z = max(float(a), float(b))
        out[i] = sg(z, temp=2.0)
    return out


def blend_dict(parts: list[tuple[dict, float]], col: int | None = None) -> dict:
    """Trung binh logit co trong so giua cac dict {id: arr}. Neu id chi co o mot so dict -> chuan hoa theo trong so co mat."""
    ids = set()
    for d, w in parts:
        if w > 0:
            ids |= set(d.keys())
    out = {}
    for i in ids:
        num = None
        wsum = 0.0
        for d, w in parts:
            if w <= 0 or i not in d:
                continue
            v = np.asarray(d[i], np.float32)
            if col is not None and v.ndim >= 2:
                v = v[:, col]
            elif col is not None and v.ndim == 1 and v.size <= 4:
                v = float(v[col])
            lv = lg(v) * w
            if num is None:
                num = lv
            else:
                if np.ndim(num) == 1:
                    n = min(len(num), len(lv))
                    num = num[:n] + lv[:n]
                else:
                    num = num + lv
            wsum += w
        if num is not None and wsum > 0:
            out[i] = sg(num / wsum)
    return out


def combine_voi_dsp_vc(dsp_d: dict, vc_d: dict, alpha_vc: float = 0.85, mode: str = "max") -> dict:
    """Gop kenh voi_dsp va voi_vc -> 1 kenh voi duy nhat (hop dong H3).
    mode='max': lay max(p_dsp, sg(lg(p_vc) + shift)) hoac max(p_dsp, alpha_vc * p_vc);
    mode='noisy_or': 1 - (1 - p_dsp)*(1 - alpha_vc * p_vc)."""
    out = {}
    for i in set(dsp_d) | set(vc_d):
        a = np.asarray(dsp_d[i], np.float32) if i in dsp_d else None
        b = np.asarray(vc_d[i], np.float32) if i in vc_d else None
        if a is None:
            out[i] = b
        elif b is None:
            out[i] = a
        else:
            if a.ndim == 1:
                n = min(len(a), len(b))
                a, b = a[:n], b[:n]
            if mode == "max":
                out[i] = np.maximum(a, alpha_vc * b)
            elif mode == "logit_lse":
                # Smooth max in logit space with shift on vc
                la, lb = lg(a), lg(b) + alpha_vc  # here alpha_vc is logit offset (e.g. -1.0..0.0)
                m = np.maximum(la, lb)
                out[i] = sg(m + np.log(np.exp(la - m) + np.exp(lb - m)))
            else:
                out[i] = 1.0 - (1.0 - a) * (1.0 - alpha_vc * b)
    return out


def apply_post_dict(raw_d: dict, lang_map: dict, ch: str) -> dict:
    """Ap hau xu ly post2 / post_raw_mx (nhu p3_v3) tren dict {id: (T,)}."""
    from post import post2, post_raw_mx
    out = {}
    for i, s in raw_d.items():
        s = np.asarray(s, np.float32)
        if ch == "voi" and lang_map.get(i, "vi") == "vi":
            out[i] = post_raw_mx(s, 9, 9)
        else:
            out[i] = post2(s, 9, 9, 21, 0.5, 3)
    return out


def p3_metrics_full(E, den_p: dict, voi_p: dict, nen_p: dict, gio_p: dict) -> dict:
    """Cham tron ven tren evalp3 + F1 02_nen_toan_cuc + Req 10/11 rieng 02."""
    from v6.natural import req_check as RC
    res = E.run(den=den_p, voi=voi_p, nen=nen_p, giong=gio_p)
    extra = {}
    by = defaultdict(list)
    for r in res["recs"]:
        if r["final"] != "04":
            by[r["set"]].append(r)
    for s in ("v6naten", "v6natvi"):
        rs = by[s]
        tp = fp = fn = 0
        st = {t: {"n10": 0, "k10": 0, "s11": 0.0, "n11": 0} for t in ("02_nen_cuc_bo", "02_giong_cuc_bo", "ALL_02")}
        for r in rs:
            edits = list((r.get("_m") or {}).get("edits") or [])
            rows = RC.live_rows(r)
            ht = any(e.get("level2") == "02_nen_toan_cuc" and e.get("kind") == "global" for e in edits)
            hp = any(x.get("level2") == "02_nen_toan_cuc" and x.get("kind") == "global" for x in rows)
            tp += int(ht and hp)
            fp += int((not ht) and hp)
            fn += int(ht and (not hp))
            rtypes = [RC.row_type(x) for x in rows]
            for e in edits:
                typ = RC.edit_type(e)
                if typ not in ("02_nen_cuc_bo", "02_giong_cuc_bo") or not RC.is_segment(e):
                    continue
                same = [x for x, rt in zip(rows, rtypes) if rt == typ and RC.is_segment(x)]
                h10 = int(any(RC.edge_ok(e, x, typ) for x in same))
                ov = [v for v in (RC.iou((x["start"], x["end"]), (e["start"], e["end"])) for x in same) if v > 0]
                for key in (typ, "ALL_02"):
                    st[key]["n10"] += 1
                    st[key]["k10"] += h10
                    if ov:
                        st[key]["s11"] += max(ov)
                        st[key]["n11"] += 1
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        extra[s] = {
            "f1_nen": f1, "p_nen": prec, "r_nen": rec,
            "r10_02": st["ALL_02"]["k10"] / max(st["ALL_02"]["n10"], 1),
            "r11_02": st["ALL_02"]["s11"] / max(st["ALL_02"]["n11"], 1) if st["ALL_02"]["n11"] else 0.0,
            "r10_den": st["02_nen_cuc_bo"]["k10"] / max(st["02_nen_cuc_bo"]["n10"], 1),
            "r10_voi": st["02_giong_cuc_bo"]["k10"] / max(st["02_giong_cuc_bo"]["n10"], 1),
            "r11_den": st["02_nen_cuc_bo"]["s11"] / max(st["02_nen_cuc_bo"]["n11"], 1) if st["02_nen_cuc_bo"]["n11"] else 0.0,
            "r11_voi": st["02_giong_cuc_bo"]["s11"] / max(st["02_giong_cuc_bo"]["n11"], 1) if st["02_giong_cuc_bo"]["n11"] else 0.0,
        }
    res["extra"] = extra
    return res


def eval_external(E, den_p: dict, voi_p: dict, nen_p: dict, gio_p: dict, sets: tuple = EXT_SETS) -> list[str]:
    """Cham bo ngoai (p3nen, p3ai_nen, p3giong, p3vc, p3dai) bang NGUONG HE THONG tu tep THAT natvi/naten (fold khac)."""
    from v6.boundary import detect as D
    from v6.data.kiem_bo import dung_de_hoc
    # Tinh nguong theo (ngon ngu, fold, kenh 0..3)
    real_ids = [i for i in E.ctx.real if i in den_p and i in voi_p and i in nen_p and i in gio_p]
    sc_r = {i: [float(np.max(den_p[i])), float(np.max(voi_p[i])), float(nen_p[i]), float(gio_p[i])] for i in real_ids}
    th = {}
    for lg in ("vi", "en"):
        for f in range(5):
            r = [i for i in real_ids if E.ctx.lang[i] == lg and E.ctx.fold[i] != f]
            for k, q in enumerate((0.005, 0.005, 0.0025, 0.0025)):
                th[(lg, f, k)] = float(np.quantile([sc_r[i][k] for i in r], 1.0 - q)) if r else 1.0

    # Gom nhom tom tat
    groups = defaultdict(lambda: np.zeros(6))  # [n, den, voi, nen, giong, any02]
    for st in sets:
        mp = os.path.join(BASE, "data_labels", "v6", st, "manifest.json")
        if not os.path.exists(mp):
            continue
        for r in json.load(open(mp, encoding="utf-8")):
            i = r["id"]
            if not dung_de_hoc(r) or i not in nen_p:
                continue
            m = r["meta"]
            lg = str(m.get("lang") or "vi")[:2]
            f = int(D.person_fold(m))
            s = [
                float(np.max(den_p[i])) if i in den_p else 0.0,
                float(np.max(voi_p[i])) if i in voi_p else 0.0,
                float(nen_p[i]),
                float(gio_p[i]),
            ]
            hit = [s[k] >= th[(lg, f, k)] for k in range(4)]
            eds = m.get("edits") or []
            lbl = "02" if eds else "01"
            held = "giu_kin" if m.get("giu_kin") else "da_thay"
            e0 = (eds or m.get("edits_khong_tinh") or [{}])[0]
            if lbl == "01":
                sub = "<2nc" if e0.get("f0_shift_st") is not None else ("toc_do" if e0.get("toc_do_pct") is not None else r["kind"])
            else:
                sub = held
            key = (st, lg, lbl, r["kind"], sub)
            groups[key] += np.array([1, hit[0], hit[1], hit[2], hit[3], any(hit)], float)

    L = ["| bo | lg | nhan | kieu | nhom | n | den | voi | nen | giong | bat_ky_02 |",
         "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for k, v in sorted(groups.items()):
        n = int(v[0])
        if n < 5:
            continue
        cs = " | ".join(f"{v[j] / n:.2f}" for j in range(1, 6))
        L.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {k[4]} | {n} | {cs} |")
    return L


def format_summary(name: str, res: dict) -> str:
    lines = [f"=== {name} ==="]
    for s, tag in (("v6naten", "EN"), ("v6natvi", "VI")):
        m = res["sets"][s]
        ex = res["extra"][s]
        ty = {k: v[0] / max(v[1], 1) for (ss, k), v in res["typed"].items() if ss == s and ":" not in k}
        fa = {k: v for k, v in res["fa"][s].items() if k.startswith("02")}
        auc_n = res["auc"][(s, "nen")]
        auc_g = res["auc"][(s, "giong")]
        lines.append(
            f"  {tag}: R1={m['1']:.3f} R2={m['2']:.3f} R3={m['3']:.3f} R4={m['4']:.3f} R5={m['5']:.3f} | "
            f"F1_nen={ex['f1_nen']:.3f} (R={ex['r_nen']:.3f}) | "
            f"TPR den={ty.get('02_nen_cuc_bo',0):.3f} voi={ty.get('02_giong_cuc_bo',0):.3f} "
            f"nen={ty.get('02_nen_toan_cuc',0):.3f} gio={ty.get('02_giong_toan_cuc',0):.3f} | "
            f"AUC n={auc_n:.3f} g={auc_g:.3f} | R10_02={ex['r10_02']:.3f} R11_02={ex['r11_02']:.3f} | "
            f"FA d={fa.get('02_nen_cuc_bo',0):.4f} v={fa.get('02_giong_cuc_bo',0):.4f} "
            f"n={fa.get('02_nen_toan_cuc/toan',0):.4f} g={fa.get('02_giong_toan_cuc/toan',0):.4f}"
        )
    return "\n".join(lines)


def selftest() -> None:
    a = {"x": np.array([0.8, 0.2], np.float32)}
    b = {"x": np.array([0.2, 0.8], np.float32)}
    m = blend_dict([(a, 0.5), (b, 0.5)])
    assert np.allclose(m["x"], [0.5, 0.5], atol=1e-4)
    print("eval_meta_v4 selftest dat")


if __name__ == "__main__":
    selftest()
