# -*- coding: utf-8 -*-
"""12/12 GEM2-A: tai lap nen W45 + cau hoi 1 + cau hoi 3 / M6 nhanh A (BAO_GEM2_A.md). CPU.
  nen          -> bang nen W45 theo nen (so voi N1211_WG) -> n1212/gem2/a/out/nen.md
  so --tag T   -> records chuoi T (LEN o cache/n1212_gem2a/T) + MK1 vs W45: phai trung (tai lap chuoi) -> out/so_<T>.md
  cau1         -> out/cau1.md        cau3 -> out/cau3.md (gom M6 A)"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import du  # noqa: E402
OUT = os.path.join(du.KHO, "experts/P4/n1212/gem2/a/out"); os.makedirs(OUT, exist_ok=True)


def ghi(ten, L):
    s = "\n".join(L); print(s, flush=True); open(os.path.join(OUT, ten), "w", encoding="utf-8").write(s + "\n")


def nen(a):
    import chac as CH
    L = ["# Nền W45 tái lập (records W4 + MK1 vi; en W4) — so `dem/N1211_WG.md`", "", "| lg | chỉ tiêu | vft4v / vft4vs1 / vft4vs2 | TB |", "|---|---|---|---|"]
    for lg in ("vi", "en"):
        X = du.vec3([du.rec_w45(lg, s) for s in du.S3])
        for k in ("7a", "7b", "10P4", "11P4"):
            p = [float(CH.chi(X[j].sum(0))[k]) for j in range(3)]; L.append(f"| {lg} | {k} | {' / '.join('%.4f' % v for v in p)} | {np.mean(p):.4f} |")
        t = [int(X[j][:, 0].sum()) for j in range(3)]; L.append(f"| {lg} | tệp thật bị báo | {' / '.join(map(str, t))} | {np.mean(t):.1f} |")
        if lg == "vi":
            xb = [int(du.xoa_bat(du.rec_w45(lg, s))[:, 1].sum()) for s in du.S3]; L.append(f"| vi | mối xoá bắt (seg_match) | {' / '.join(map(str, xb))} | {np.mean(xb):.1f} |")
    ghi("nen.md", L)


def so(a):
    L = [f"# Tái lập chuỗi `{a.tag}` (cột xoá không đổi) vs nền W45", ""]
    NEW = {}
    for lg in ("vi", "en"):
        NEW[lg + "0"] = du.vec3([du.rec_w45(lg, s) for s in du.S3]); NEW[lg] = du.vec3([du.rec_tag(a.tag, lg, s) for s in du.S3])
        NEW[lg + "_real"] = np.array([r["expected"] == "01" for r in du.rec_w45(lg, du.S3[0])])
        d = np.abs(NEW[lg] - NEW[lg + "0"]).sum((1, 2)); L.append(f"- {lg}: tổng |Δ vec| theo nền {d.tolist()}")
    L2, R, G = du.bang_cham(f"`{a.tag}` vs W45", NEW); ghi(f"so_{a.tag}.md", L + [""] + L2)


# ---------------------------------------------------------------- cau 1
def cau1(a):
    from v6.natural import req_check as RC
    import importlib.util
    sp = importlib.util.spec_from_file_location("ga", os.path.join(du.KHO, "experts/P4/n1211/gem/goc/audit_oof_p4.py")); GA = importlib.util.module_from_spec(sp); sp.loader.exec_module(GA)
    I = du.it(); vad = {}

    def huu(i, tsec):
        if i not in vad:
            vad[i] = ~GA.compute_vad_silence_flags(I[i]["wav"])
        f = int(tsec / du.DT); return bool(vad[i][min(max(f, 0), len(vad[i]) - 1)])
    A = {"top20": [], "sot": [], "bat": []}; nkhop = []
    for s in du.S3:
        df = du.bang_de_cu(s); mu = du.nap(f"{du.O}/h6w6b2m3mulcqg_{s}.pkl"); G = {i: g for i, g in df.groupby("file")}
        rs = du.rec_w45("vi", s); real = [r["id"] for r in rs if r["expected"] == "01"]
        fm = sorted(((float(np.asarray(mu[i], np.float32)[:, 1].max()), int(np.argmax(np.asarray(mu[i], np.float32)[:, 1])), i) for i in real), reverse=True)[:20]
        k = 0
        for v, t, i in fm:
            g = G.get(i); row = None
            if g is not None:
                gg = g[np.abs(g["t"] - t) <= 2]
                row = gg.iloc[0] if len(gg) else None
            k += row is not None
            S = row[["logit_w2v_s0", "logit_w2v_s1", "logit_w2v_s2"]].to_numpy(float) if row is not None else None
            A["top20"].append(dict(nen=s, id=i, p=v, de_cu=row is not None, std=float(S.std()) if S is not None else np.nan, mn=float(S.min()) if S is not None else np.nan,
                                   mean=float(S.mean()) if S is not None else np.nan, src=str((I[i]["meta"] or {}).get("source")), huu=huu(i, (t + 0.5) * du.DT)))
        nkhop.append(k)
        for r in rs:
            i = r["id"]; X = [x for x in RC.live_rows(r) if RC.row_type(x) == "xoa" and RC.is_segment(x)]
            for e in (r.get("_m") or {}).get("edits") or []:
                if RC.edit_type(e) != "xoa" or not RC.is_segment(e) or RC.constraint_reasons(r) is not None:
                    continue
                j = RC.joint_of(e); g = G.get(i)
                if g is None:
                    continue
                gg = g[np.abs((g["t"] + 0.5) * du.DT - j) <= 0.5]
                if not len(gg):
                    continue
                S = gg[["logit_w2v_s0", "logit_w2v_s1", "logit_w2v_s2"]].to_numpy(float); b = int(np.argmax(S.mean(1))); S = S[b]
                A["bat" if any(RC.seg_match(e, x, "xoa") for x in X) else "sot"].append(dict(nen=s, id=i, std=float(S.std()), mn=float(S.min()), mean=float(S.mean()),
                                                                                            sb=float(gg["score_base"].iloc[b]), fade=float(e.get("fade_ms") or 0),
                                                                                            src=str((I[i]["meta"] or {}).get("source")), huu=huu(i, j)))
    from collections import Counter
    from sklearn.metrics import roc_auc_score
    L = ["# Câu hỏi 1 — chân dung top-20 file-max tệp thật vi vs mối xoá vi bị sót có đề cử (nền W45, gộp 3 nền)", "",
         f"Khung max của top-20 tệp thật là đề cử (khớp bảng ±2 khung): {nkhop} / 20 theo nền.", "",
         "| nhóm | n (3 nền) | std(s0..s2) TB / trung vị | min TB / trung vị | mean TB / trung vị | hữu thanh tại mốc | cross-fade > 5 ms |", "|---|---|---|---|---|---|---|"]
    for nm, x in (("top-20 file-max tệp thật (có đề cử)", [d for d in A["top20"] if d["de_cu"]]), ("xoá bị sót có đề cử ±0,5 s", A["sot"]), ("xoá bắt được có đề cử", A["bat"])):
        q = lambda f: f"{np.mean([d[f] for d in x]):.2f} / {np.median([d[f] for d in x]):.2f}"  # noqa: E731
        cf = f"{np.mean([d['fade'] > 5 for d in x]):.2f}" if "fade" in x[0] else "—"
        L.append(f"| {nm} | {len(x)} | {q('std')} | {q('mn')} | {q('mean')} | {np.mean([d['huu'] for d in x]):.2f} | {cf} |")
    t20 = [d for d in A["top20"] if d["de_cu"]]; so = A["sot"]
    y = np.r_[np.ones(len(so)), np.zeros(len(t20))]
    L += ["", "AUC tách «xoá sót» (dương) khỏi «top-20 file-max tệp thật» (âm), mô tả, không học:"]
    for f, sg in (("std", -1), ("mn", 1), ("mean", 1)):
        L.append(f"- {'−' if sg < 0 else ''}{f}: {roc_auc_score(y, sg * np.r_[[d[f] for d in so], [d[f] for d in t20]]):.3f}")
    so_hi = [d for d in so if d["mean"] >= np.median([d["mean"] for d in t20])]
    L += [f"- xoá sót có mean ≥ trung vị mean top-20 tệp thật: {len(so_hi)} / {len(so)}; trong nhóm đó std TB {np.mean([d['std'] for d in so_hi]) if so_hi else np.nan:.2f}, min TB {np.mean([d['mn'] for d in so_hi]) if so_hi else np.nan:.2f}"]
    L += ["", "Nguồn top-20 tệp thật (3 nền): " + ", ".join(f"{k} {v}" for k, v in Counter(d["src"] for d in A["top20"]).most_common()),
          "Nguồn xoá sót có đề cử: " + ", ".join(f"{k} {v}" for k, v in Counter(d["src"] for d in so).most_common()),
          f"Top-20 tệp thật: khung max không phải đề cử {sum(not d['de_cu'] for d in A['top20'])} / {len(A['top20'])}; khung max nằm ở hữu thanh {np.mean([d['huu'] for d in A['top20']]):.2f}"]
    L += ["", "Danh sách top-20 nền vft4v (p, std, min, mean, nguồn, hữu thanh):"] + [
        f"- {d['id']}: p {d['p']:.4f}, std {d['std']:.2f}, min {d['mn']:.2f}, mean {d['mean']:.2f}, {d['src']}, {'hữu thanh' if d['huu'] else 'lặng'}" for d in A["top20"] if d["nen"] == du.S3[0]]
    ghi("cau1.md", L); json.dump(A, open(os.path.join(OUT, "cau1.json"), "w"), indent=0, default=str)


# ---------------------------------------------------------------- cau 3 / M6 A
def cau3(a):
    from v6.natural import req_check as RC
    from experts.P4.n1111.q03_xoa_tvien import x0 as X0
    G6m = du.goc("step0_v2_m6_proposal_recall_and_len_gate")
    tab = du.nap(du.VA + "/cache/n1113_h6i8/ung.pkl"); vids = set(tab["id"][tab["vi"]].tolist()); res = {}
    for s in du.S3:
        mu, dep, v = du.nap(f"{du.O}/h6w6b2m3mulcqg_{s}.pkl"), du.nap(f"{du.O}/q06i8d_{s}.pkl"), du.nap(f"{du.O}/q06i8d_zw_{s}q.pkl")
        hr = []; nsot = 0
        for r in du.rec_w45("vi", s):
            if RC.constraint_reasons(r) is not None:
                continue
            i = r["id"]; T = len(mu[i]); X = [x for x in RC.live_rows(r) if RC.row_type(x) == "xoa" and RC.is_segment(x)]
            c0 = np.asarray(v[i] if (i in vids and i in v) else dep[i], np.float32)[:, 1]; D = [t for t in X0.dinh(c0) if t < T]
            z = du.lg6(c0[:T]); pk = G6m.find_local_maxima(z.astype(np.float32)); K = sum(c0[p] >= X0.SAN for p in pk)
            for e in (r.get("_m") or {}).get("edits") or []:
                if RC.edit_type(e) != "xoa" or not RC.is_segment(e) or any(RC.seg_match(e, x, "xoa") for x in X):
                    continue
                nsot += 1; j = RC.joint_of(e)
                if any(abs((t + 0.5) * du.DT - j) <= 0.5 for t in D):
                    continue
                h = next((q + 1 for q, p in enumerate(pk) if abs(p * 0.02 - j) <= 0.5), None)   # = script: idx * 0,02
                hr.append((h, K, i, j, float(e.get("fade_ms") or 0)))
        n = len(hr); flat = sum(h is None for h, *_ in hr); ex = [h - K for h, K, *_ in hr if h is not None]
        res[s] = dict(sot=nsot, n=n, phang=flat, ex=ex, k4=sum(0 < x <= 4 for x in ex), le_K=sum(x <= 0 for x in ex),
                      cf=float(np.mean([f > 5 for *_, f in hr])) if hr else np.nan)
    L = ["# Câu hỏi 3 + M6 nhánh A — mối xoá vi bị sót KHÔNG có đề cử ±0,5 s (nền W45)", "",
         "| nền | xoá sót | không đề cử | phẳng (không cực đại ±0,5 s) | hạng ≤ K (NMS khác dinh) | K+1..K+4 | K+5..K+10 | > K+10 | cross-fade > 5 ms |", "|---|---|---|---|---|---|---|---|---|"]
    for s, d in res.items():
        ex = np.array(d["ex"]); L.append(f"| {s} | {d['sot']} | {d['n']} | {d['phang']} | {d['le_K']} | {d['k4']} | {int(((ex > 4) & (ex <= 10)).sum())} | {int((ex > 10).sum())} | {d['cf']:.2f} |")
    by = {k: np.mean([sum(0 < x <= k for x in d["ex"]) for d in res.values()]) for k in (1, 2, 4, 6, 8, 10)}
    k4 = by[4]; L += ["", "Phủ thêm theo số đỉnh nới / tệp (TB 3 nền): " + ", ".join(f"+{k}: {v:.1f}" for k, v in by.items()),
                      "", f"**M6 A cổng #600: phủ thêm ≥ 25 với ≤ 4 cửa sổ thêm / tệp: {k4:.1f} ⇒ {'QUA' if k4 >= 25 else 'TRƯỢT'}**",
                      "(script `run_part_a_proposal_audit`: hit_rank ≤ K + 4; K = số đỉnh sau NMS có c0 ≥ 0,02; phần đỉnh cross-fade không có trong script, không tính)"]
    ghi("cau3.md", L); json.dump(res, open(os.path.join(OUT, "cau3.json"), "w"), default=str)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["nen", "so", "cau1", "cau3"]); ap.add_argument("--tag"); a = ap.parse_args()
    {"nen": nen, "so": so, "cau1": cau1, "cau3": cau3}[a.cmd](a)
