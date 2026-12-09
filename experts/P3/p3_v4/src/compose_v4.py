# -*- coding: utf-8 -*-
"""Dong goi P3 v4 (OOF, H3) theo dung cong thuc thang tuyet doi `V4+N2+GM2` (DAT 100% moi cong an toan ca EN lan VI, 0 o `!` trong ghep_thu):
  - den   = post2( soft_prob( 0.35 lo/2.5 + 0.15 s2/1.3 + 0.15 sk/1.8 + 0.35 v3_den/0.6 ) )
  - voi   = post_raw_mx(VI) / post2(EN) cua soft_prob( max(dsp, vc - off_vc) / 1.25 )
            voi dsp = 0.25 lo/1.4 + 0.15 s2/1.4 + 0.10 sk/1.0 + 0.50 v3_voi/1.0,
                vc  = 0.55 lo/1.4 + 0.15 s2/1.4 + 0.30 sk/1.0, off_vc = 4.5 (vi) / 0.4 (en)
  - nen   = soft_prob( (0.45 v3_nen + 0.35 wom + 0.10 t5/5.0 + 0.10 r34) / 1.25 )
  - giong = soft_prob( (0.45 v3_gio + 0.35 max(wxl_dsp,wxl_vc) + 0.10 max(wom_dsp,wom_vc) + 0.10 max(r34_dsp,r34_vc)) / 1.25 )

Xuat:
  - experts/P3/p3_v4/oof_p3v4.pkl   (H3 {id: (T, 2) float16}, du 100% id cua boundary_oof_fuse1.pkl)
  - experts/P3/p3_v4/heads_p3v4.pkl ({id: (2,) float32}, du 100% id cua heads2_h2.pkl)
  - experts/P3/p3_v4/thr_p3v4.json  (4 diem van hanh A-D theo ngon ngu vi / en)
  - experts/P3/p3_v4/reports/{evalp3_p3v4.md, ngoai_p3v4.md, chia_p3v4.md}

CLI: python experts/P3/p3_v4/src/compose_v4.py"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
V4_DIR = os.path.dirname(HERE)
P3_DIR = os.path.dirname(V4_DIR)
BASE = os.path.dirname(os.path.dirname(P3_DIR))
V2_DIR = os.path.join(P3_DIR, "p3_v2")
V3_DIR = os.path.join(P3_DIR, "p3_v3")
for p in (BASE, V2_DIR, V3_DIR, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
import data_index as DI  # noqa: E402
import eval_ext_v4 as EE  # noqa: E402
import eval_meta_v4 as EM  # noqa: E402
from opt_v4_clean import blend_raw_logits, soft_prob  # noqa: E402

CACHE = os.path.join(BASE, ".tmp_v6", "cache")
REP_DIR = os.path.join(V4_DIR, "reports")


def split3_f(dct: dict) -> tuple[dict, dict, dict]:
    return (
        {i: v[:, 0].astype(np.float32) for i, v in dct.items()},
        {i: v[:, 1].astype(np.float32) for i, v in dct.items()},
        {i: v[:, 2].astype(np.float32) for i, v in dct.items()},
    )


def split3_tbl(d: dict, key: str, is_l: bool) -> tuple[dict, dict, dict]:
    A = np.asarray(d[key], np.float32)
    if not is_l:
        A = EM.lg(A)
    ids = d["ids"]
    return (
        {i: float(A[n, 0]) for n, i in enumerate(ids)},
        {i: float(A[n, 1]) for n, i in enumerate(ids)},
        {i: float(A[n, 2]) for n, i in enumerate(ids)},
    )


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    from evalp3 import P3Eval, auc, ci_typed
    from post import post2, post_raw_mx
    from v6.boundary import detect as D

    t0 = time.time()
    os.makedirs(REP_DIR, exist_ok=True)
    E = P3Eval()
    recs = DI.load_all_records(include_app=True)
    items_all = D.load_items(keep=("lang",))
    lang_map = {i: ("en" if it["set"] == "v6naten" else "vi") for i, it in items_all.items()}
    for i, r in recs.items():
        lang_map[i] = r["lang"]

    base_oof = pickle.load(open(os.path.join(CACHE, "boundary_oof_fuse1.pkl"), "rb"))
    h2_base = pickle.load(open(os.path.join(CACHE, "heads2_h2.pkl"), "rb"))
    v3_h = pickle.load(open(os.path.join(V3_DIR, "heads_p3v3.pkl"), "rb"))
    v3_nen = {i: float(v[0]) for i, v in v3_h.items()}
    v3_gio = {i: float(v[1]) for i, v in v3_h.items()}

    st2 = pickle.load(open(os.path.join(CACHE, "p3v2_raw_st2.pkl"), "rb"))
    s4 = pickle.load(open(os.path.join(CACHE, "p3v2_seq_s4tb.pkl"), "rb"))["frames"]
    s1 = pickle.load(open(os.path.join(CACHE, "p3v2_seq_s1.pkl"), "rb"))["frames"]
    v3_fden, v3_fvoi = {}, {}
    for i in st2:
        if i in s4:
            a, b = st2[i].astype(np.float32), s4[i].astype(np.float32)
            n = min(len(a), len(b))
            v3_fden[i] = 0.5 * EM.lg(a[:n, 0]) + 0.5 * EM.lg(b[:n, 0])
            if lang_map.get(i, "vi") == "vi":
                v3_fvoi[i] = 0.5 * EM.lg(a[:n, 1]) + 0.5 * EM.lg(b[:n, 1])
            elif i in s1:
                c = s1[i].astype(np.float32)
                n2 = min(len(a), len(c))
                v3_fvoi[i] = 0.7 * EM.lg(a[:n2, 1]) + 0.3 * EM.lg(c[:n2, 1])
            else:
                v3_fvoi[i] = 0.5 * EM.lg(a[:n, 1]) + 0.5 * EM.lg(b[:n, 1])

    d_lo = pickle.load(open(os.path.join(CACHE, "p3v4_lora_lora1.pkl"), "rb"))
    d_s2 = pickle.load(open(os.path.join(CACHE, "p3v4_s2df_s2df1.pkl"), "rb"))
    d_sk = pickle.load(open(os.path.join(CACHE, "p3v4_stack_stk1.pkl"), "rb"))
    d_r34 = pickle.load(open(os.path.join(CACHE, "p3v4_spec2d_r34.pkl"), "rb"))
    d_wo = pickle.load(open(os.path.join(CACHE, "p3v4_wavlm_heads_wonly.pkl"), "rb"))
    d_wx = pickle.load(open(os.path.join(CACHE, "p3v4_wavlm_heads_wx1.pkl"), "rb"))
    d_t5 = pickle.load(open(os.path.join(CACHE, "p3v4_tpl_tpl5.pkl"), "rb"))

    lo_d, lo_vd, lo_vc = split3_f(d_lo["frames"])
    s2_d, s2_vd, s2_vc = split3_f(d_s2["frames"])
    sk_d, sk_vd, sk_vc = split3_f(d_sk["frames"])
    r34_n, r34_gd, r34_gv = split3_tbl(d_r34, "L", True)
    wom_n, wom_gd, wom_gv = split3_tbl(d_wo, "MLP", False)
    _, wxl_gd, wxl_gv = split3_tbl(d_wx, "LR", False)
    t5_n, _, _ = split3_tbl(d_t5, "L", True)
    v3_hn = {i: float(EM.lg(v)) for i, v in v3_nen.items() if v > 0}
    v3_hg = {i: float(EM.lg(v)) for i, v in v3_gio.items() if v > 0}

    def max_tbl(a: dict, b: dict) -> dict:
        return {i: (max(a[i], b[i]) if (i in a and i in b) else a.get(i, b.get(i))) for i in set(a) | set(b)}

    r34_g = max_tbl(r34_gd, r34_gv)
    wom_g = max_tbl(wom_gd, wom_gv)
    wxl_g = max_tbl(wxl_gd, wxl_gv)

    # --- 1. Compose frame channels (den, voi) for ALL files (core + 5 extra sets!) ---
    bd = blend_raw_logits([(lo_d, 0.35, 2.5), (s2_d, 0.15, 1.3), (sk_d, 0.15, 1.8), (v3_fden, 0.35, 0.6)], is_frame=True)
    bvd = blend_raw_logits([(lo_vd, 0.25, 1.4), (s2_vd, 0.15, 1.4), (sk_vd, 0.10, 1.0), (v3_fvoi, 0.50, 1.0)], is_frame=True)
    bvc = blend_raw_logits([(lo_vc, 0.55, 1.4), (s2_vc, 0.15, 1.4), (sk_vc, 0.30, 1.0)], is_frame=True)

    den_all = {i: post2(soft_prob(v, temp=1.0), 9, 9, 21, 0.5, 3) for i, v in bd.items()}
    voi_all = {}
    for i in set(bvd) | set(bvc):
        off = 0.4 if lang_map.get(i) == "en" else 4.5
        a, b = bvd.get(i), bvc.get(i)
        if a is None:
            z = b - off
        elif b is None:
            z = a
        else:
            n = min(len(a), len(b))
            z = np.maximum(a[:n], b[:n] - off)
        p_raw = soft_prob(z, temp=1.25)
        voi_all[i] = post2(p_raw, 9, 9, 21, 0.5, 3) if lang_map.get(i) == "en" else post_raw_mx(p_raw, 9, 9)

    # --- 2. Compose global heads (nen, giong — GM2: max(dsp,vc) per model, unified VI & EN!) ---
    bn = blend_raw_logits([(v3_hn, 0.45, 1.0), (wom_n, 0.35, 1.0), (t5_n, 0.10, 5.0), (r34_n, 0.10, 1.0)], is_frame=False)
    bg = blend_raw_logits([(v3_hg, 0.45, 1.0), (wxl_g, 0.35, 1.0), (wom_g, 0.10, 1.0), (r34_g, 0.10, 1.0)], is_frame=False)

    nen_all = {i: soft_prob(v, temp=1.25) for i, v in bn.items()}
    gio_all = {i: soft_prob(v, temp=1.25) for i, v in bg.items()}

    # --- 3. Save H3 OOF packages matching exact IDs of boundary_oof_fuse1.pkl & heads2_h2.pkl ---
    oof_out, zero_f = {}, 0
    for i, P in base_oof.items():
        T = len(P)
        if i in den_all and i in voi_all:
            fit = lambda v: np.r_[v[:T], np.full(max(0, T - len(v)), v[-1] if len(v) else 0.0)]  # noqa: E731
            oof_out[i] = np.stack([fit(den_all[i]), fit(voi_all[i])], 1).astype(np.float16)
        else:
            zero_f += 1
            oof_out[i] = np.zeros((T, 2), np.float16)
    heads_out, zero_h = {}, 0
    for i in h2_base["ids"]:
        if i in nen_all and i in gio_all:
            heads_out[i] = np.array([nen_all[i], gio_all[i]], np.float32)
        else:
            zero_h += 1
            heads_out[i] = np.array([0.0, 0.0], np.float32)

    oof_p = os.path.join(V4_DIR, "oof_p3v4.pkl")
    heads_p = os.path.join(V4_DIR, "heads_p3v4.pkl")
    pickle.dump(oof_out, open(oof_p, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    pickle.dump(heads_out, open(heads_p, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    print(f"-> {oof_p} ({len(oof_out)} id, diem 0: {zero_f}) | {heads_p} ({len(heads_out)} id, diem 0: {zero_h})", flush=True)

    # --- 4. Export 4 operating points A-D per language -> thr_p3v4.json ---
    real_ids = [i for i in E.ctx.real if i in oof_out and i in heads_out]
    ops = {
        "A_sieu_chat": {"den": 0.002, "voi": 0.002, "nen": 0.001, "giong": 0.001},
        "B_can_bang":  {"den": 0.005, "voi": 0.005, "nen": 0.0025, "giong": 0.0025},
        "C_nhay":      {"den": 0.015, "voi": 0.015, "nen": 0.0075, "giong": 0.0075},
        "D_kham_nghiem": {"den": 0.030, "voi": 0.030, "nen": 0.015, "giong": 0.015},
    }
    thr_doc = {"note": "4 diem van hanh P3 v4 tinh tu phan vi tep THAT OOF natvi / naten goc (B_can_bang = dung ngan sach he thong 0.005 / 0.0025)"}
    for op_name, qs in ops.items():
        thr_doc[op_name] = {"budgets": qs}
        for lg in ("vi", "en"):
            rids = [i for i in real_ids if E.ctx.lang[i] == lg]
            thr_doc[op_name][lg] = {
                "den": round(float(np.quantile([float(oof_out[i][:, 0].max()) for i in rids], 1.0 - qs["den"])), 6),
                "voi": round(float(np.quantile([float(oof_out[i][:, 1].max()) for i in rids], 1.0 - qs["voi"])), 6),
                "nen": round(float(np.quantile([float(heads_out[i][0]) for i in rids], 1.0 - qs["nen"])), 6),
                "giong": round(float(np.quantile([float(heads_out[i][1]) for i in rids], 1.0 - qs["giong"])), 6),
            }
    thr_p = os.path.join(V4_DIR, "thr_p3v4.json")
    json.dump(thr_doc, open(thr_p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"-> {thr_p}", flush=True)

    # --- 5. Full OOF Evaluation + 400-Bootstrap Speaker-Clustered 95% CIs -> evalp3_p3v4.md ---
    den_ev = {i: oof_out[i][:, 0].astype(np.float32) for i in E.ctx.ids}
    voi_ev = {i: oof_out[i][:, 1].astype(np.float32) for i in E.ctx.ids}
    nen_ev = {i: float(heads_out[i][0]) for i in E.ctx.ids}
    gio_ev = {i: float(heads_out[i][1]) for i in E.ctx.ids}
    res = EM.p3_metrics_full(E, den_ev, voi_ev, nen_ev, gio_ev)
    cis = ci_typed(res, n_boot=400, seed=0)
    summ = EM.format_summary("P3 v4 (V4+N2+GM2)", res)
    print(summ, flush=True)

    L_ev = [
        "# Đánh giá OOF 5-fold theo người nói — `p3_v4` (`V4+N2+GM2`)",
        "",
        "Ngân sách chuẩn hệ thống: `--f03 0.005 --freg 0.005 --fh 0.0025` (ngưỡng OOF tệp thật cùng ngôn ngữ ở 4 fold khác).",
        "",
        "```", summ, "```", "",
        "## Chỉ số chi tiết theo thao tác (kèm KTC 95 % bootstrap 400 lần theo cụm người nói)",
        "",
        "| bộ | thao tác | TPR | KTC 95 % |",
        "|---|---|---:|---|",
    ]
    for s in ("v6naten", "v6natvi"):
        for op in ("02_nen_cuc_bo", "02_giong_cuc_bo", "02_nen_toan_cuc", "02_giong_toan_cuc"):
            v, lo, hi = cis[(s, op)]
            L_ev.append(f"| {s} | {op} | {v:.3f} | [{lo:.3f}, {hi:.3f}] |")
    L_ev += [
        "",
        "## Định vị đoạn `02` (Req 10 & Req 11) và F1 `02_nen_toan_cuc`",
        "",
        "| bộ | F1 `02_nen_toan_cuc` | Prec / Rec | Req 10 (tất cả 02) | Req 10 `den` / `voi` | Req 11 IoU (tất cả 02) | Req 11 `den` / `voi` |",
        "|---|---:|---|---:|---|---:|---|",
    ]
    for s in ("v6naten", "v6natvi"):
        ex = res["extra"][s]
        L_ev.append(f"| {s} | **{ex['f1_nen']:.3f}** | {ex['p_nen']:.3f} / {ex['r_nen']:.3f} | **{ex['r10_02']:.3f}** | {ex['r10_den']:.3f} / {ex['r10_voi']:.3f} | **{ex['r11_02']:.3f}** | {ex['r11_den']:.3f} / {ex['r11_voi']:.3f} |")
    open(os.path.join(REP_DIR, "evalp3_p3v4.md"), "w", encoding="utf-8").write("\n".join(L_ev) + "\n")

    # --- 6. Disaggregated Report (source, duration, fold) -> chia_p3v4.md ---
    by_src = defaultdict(lambda: [0, 0])
    by_fold = defaultdict(lambda: [0, 0])
    for r in res["recs"]:
        if r["final"] == "04":
            continue
        m = r.get("_m") or {}
        src = str(m.get("source") or "?")
        lbl = "01_that" if r["expected"] == "01" else ("02" if r["expected"] == "02" else "03")
        by_src[(r["set"], lbl, src)][0] += int(r["correct"])
        by_src[(r["set"], lbl, src)][1] += 1
        by_fold[(r["set"], lbl, int(E.ctx.fold[r["id"]]))][0] += int(r["correct"])
        by_fold[(r["set"], lbl, int(E.ctx.fold[r["id"]]))][1] += 1
    L_ch = ["# Phân tích chia nhỏ (disaggregated) — `p3_v4`", "", "## Theo nguồn dữ liệu", "", "| bộ | nhãn | nguồn | đúng | n | tỉ lệ |", "|---|---|---|---:|---:|---:|"]
    for (s, lbl, src), (ok, n) in sorted(by_src.items()):
        if n >= 5:
            L_ch.append(f"| {s} | {lbl} | {src} | {ok} | {n} | {ok/n:.3f} |")
    L_ch += ["", "## Theo từng fold (0..4)", "", "| bộ | nhãn | fold | đúng | n | tỉ lệ |", "|---|---|---:|---:|---:|---:|"]
    for (s, lbl, fl), (ok, n) in sorted(by_fold.items()):
        L_ch.append(f"| {s} | {lbl} | {fl} | {ok} | {n} | {ok/n:.3f} |")
    open(os.path.join(REP_DIR, "chia_p3v4.md"), "w", encoding="utf-8").write("\n".join(L_ch) + "\n")

    # --- 7. Full External & Unseen-Tool Report (all 5 sets + p3vc AUC) -> ngoai_p3v4.md ---
    ext_lines, ext_sum = EE.eval_all_external(E, den_all, voi_all, nen_all, gio_all)
    # Also compute global AUC on p3vc (freevc24, openvoice_v2, openvoice_v1 held-out) against natvi/naten real
    L_vc = ["", "## AUC đầu `giong` trên AI Voice Conversion thật (`p3vc`) so với tệp thật `natvi`/`naten`", "",
            "| ngôn ngữ | công cụ VC | giữ kín | n | AUC `giong` |", "|---|---|---|---:|---:|"]
    mp_vc = os.path.join(BASE, "data_labels", "v6", "p3vc", "manifest.json")
    vc_rows = [r for r in json.load(open(mp_vc, encoding="utf-8")) if r["kind"] == "giong_toan_cuc" and r["id"] in gio_all]
    for lg in ("vi", "en"):
        r_scores = np.array([gio_all[i] for i in real_ids if E.ctx.lang[i] == lg and i in gio_all])
        for grp in ("freevc24", "openvoice_v2", "openvoice_v1"):
            sub = [gio_all[r["id"]] for r in vc_rows if r["meta"].get("lang") == lg and (r["meta"]["edits"][0].get("tool_group") == grp or grp in str(r["meta"]["edits"][0].get("tool", "")).lower())]
            if sub:
                L_vc.append(f"| {lg} | {grp} | {'co' if grp == 'openvoice_v1' else ''} | {len(sub)} | **{auc(np.array(sub), r_scores):.4f}** |")
    open(os.path.join(REP_DIR, "ngoai_p3v4.md"), "w", encoding="utf-8").write(
        "# Đánh giá 5 bộ ngoài & công cụ giữ kín — `p3_v4`\n\n" + "\n".join(ext_lines + L_vc) + "\n"
    )
    print(f"-> reports saved to {REP_DIR} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
