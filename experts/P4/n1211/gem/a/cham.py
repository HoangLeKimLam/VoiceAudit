# -*- coding: utf-8 -*-
"""11/12 GEM-A — cham thuoc cuoi (KHO GOC) cho records cay da chep ve cache/n1211_gema/rec_<T>_<s>.pkl.
  len --ten T --lg vi|en [--pb T2]   them LEN nhu n1210/chac/chac.py cham (vi LEN7V-R1, en LEN2 R0); vi LOAI doc pb_<T2>_<s> (bound moi) neu co
                                     -> cache/n1211_gema/<T>/rec_<lg>_<T>_<R>_<s>.pkl   (vi / en PHAI la tien trinh rieng)
  bang --ten T --pp 1|2|3 [--khong_len]  so nen n1210_chac (G1-G4 + cong #593 cua PP) -> experts/P4/n1211/gem/a/out/bang_<T>.md"""
import argparse, os, pickle, sys
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path[:0] = [KHO, os.path.join(KHO, "experts/P4/n1210/chac"), os.path.join(KHO, "experts/P4/n1211/w")]
CD = os.path.join(KHO, "experts/P4/cache/n1211_gema"); S3 = ("vft4v", "vft4vs1", "vft4vs2"); RR = {"vi": "R1", "en": "R0"}
OUT = os.path.join(KHO, "experts/P4/n1211/gem/a/out")


def rec_moi(T, lg, s):
    return pickle.load(open(os.path.join(CD, f"rec_{T}_{s}.pkl"), "rb"))[lg]


def len_(a):
    import chac as CH
    if a.lg == "vi" and a.pb:
        sys.path.insert(0, os.path.join(KHO, "experts/P4/n1209/len5")); import len5 as L5
        L5.PB = os.path.join(CD, f"pb_{a.pb}_{{s}}.pkl"); L5._pb.clear()
    CH.CD = os.path.join(CD, a.ten)
    CH.variants = lambda lg: [(a.ten, 1.0 if lg == "vi" else 0.995, (RR[lg],), lambda s: os.path.join(CD, f"rec_{a.ten}_{s}.pkl"))]
    CH.cham(a)


def vec3(T, lg, ids, khong_len):
    import chac as CH
    X = []
    for s in S3:
        d = {r["id"]: r for r in (rec_moi(T, lg, s) if khong_len else pickle.load(open(os.path.join(CD, T, f"rec_{lg}_{T}_{RR[lg]}_{s}.pkl"), "rb")))}
        X.append(CH.vec([d[i] for i in ids]))
    return np.stack(X)


def chi_xoa_bat(rs_list):
    """so tep vi CHI co thao tac xoa (P4) co >= 1 moi xoa trung (seg_match) — moi nen."""
    from v6.natural import req_check as RC
    out = []
    for rs in rs_list:
        n = 0
        for r in rs:
            ed = [(e, RC.edit_type(e)) for e in (r.get("_m") or {}).get("edits") or [] if RC.edit_type(e) in ("ghep", "xoa") and RC.is_segment(e)]
            if not ed or any(t == "ghep" for _, t in ed) or RC.constraint_reasons(r) is not None:
                continue
            X = [x for x in RC.live_rows(r) if RC.row_type(x) == "xoa" and RC.is_segment(x)]
            n += any(RC.seg_match(e, x, "xoa") for e, _ in ed for x in X)
        out.append(n)
    return out


def bang(a):
    import w as Wm
    CH = Wm.CH; NEW = {}; R0 = {}; R1 = {}
    for lg in ("vi", "en"):
        b = [Wm.rec(lg, s) for s in S3]; ids = [r["id"] for r in b[0]]; R0[lg] = b
        NEW[lg + "0"] = np.stack([CH.vec(x) for x in b]); NEW[lg] = vec3(a.ten, lg, ids, a.khong_len)
        NEW[lg + "_real"] = np.array([r["expected"] == "01" for r in b[0]])
        if lg == "vi":
            R1[lg] = [[{r["id"]: r for r in (rec_moi(a.ten, lg, s) if a.khong_len else pickle.load(open(os.path.join(CD, a.ten, f"rec_{lg}_{a.ten}_{RR[lg]}_{s}.pkl"), "rb")))}[i] for i in ids] for s in S3]
    g2 = "7b" if a.pp == 1 else "10P4"
    L = [f"## GEM-A PP{a.pp} — `{a.ten}` — thước cuối TB 3 nền{' (KHÔNG LEN sau giải mã: đã nội tuyến)' if a.khong_len else ' (+ LEN vi R1 / en R0)'}", ""] + Wm.bang_g(NEW, g2=g2)
    rng = np.random.default_rng(0); B = 500; J = {}
    L += ["", "### Số theo nền + Req 4", "", "| lg | chỉ tiêu | nền (3 nền) | mới (3 nền) | Δ TB |", "|---|---|---|---|---|"]
    for lg in ("vi", "en"):
        X0, X1, real = NEW[lg + "0"], NEW[lg], NEW[lg + "_real"]; ir, ie = np.where(real)[0], np.where(~real)[0]
        W = np.zeros((B, len(real)))
        for bb in range(B):
            np.add.at(W[bb], rng.choice(ir, len(ir)), 1); np.add.at(W[bb], rng.choice(ie, len(ie)), 1)
        for k in ("7a", "7b", "10P4", "11P4", "4"):
            p0 = [float(CH.chi(X0[j].sum(0))[k]) for j in range(3)]; p1 = [float(CH.chi(X1[j].sum(0))[k]) for j in range(3)]; J[(lg, k)] = (p0, p1)
            f = (lambda z: f"{100 * z:.2f} %") if k == "4" else (lambda z: f"{z:.4f}")
            L.append(f"| {lg} | {k} | {' / '.join(map(f, p0))} | {' / '.join(map(f, p1))} | {np.mean(p1) - np.mean(p0):+.4f} |")
        t0 = [int(X0[j][:, 0].sum()) for j in range(3)]; t1 = [int(X1[j][:, 0].sum()) for j in range(3)]; J[(lg, "that")] = (t0, t1)
        L.append(f"| {lg} | tệp thật bị báo | {' / '.join(map(str, t0))} | {' / '.join(map(str, t1))} | {np.mean(t1) - np.mean(t0):+.1f} |")
        for nm, X in (("nền", X0), ("mới", X1)):
            x = np.mean([CH.chi(W @ X[j])["4"] for j in range(3)], 0); J[(lg, "P4", nm)] = float(np.mean(x <= 0.03))
        L.append(f"| {lg} | P(Req 4 ≤ 3 %) | {J[(lg, 'P4', 'nền')]:.2f} | {J[(lg, 'P4', 'mới')]:.2f} | |")
    d = lambda lg, k: np.mean(J[(lg, k)][1]) - np.mean(J[(lg, k)][0])  # noqa: E731
    dt = lambda lg: np.mean(J[(lg, "that")][1]) - np.mean(J[(lg, "that")][0])  # noqa: E731
    L += ["", f"### Cổng bước 0 #593 — PP{a.pp}", ""]
    if a.pp == 1:
        c0, c1 = chi_xoa_bat(R0["vi"]), chi_xoa_bat(R1["vi"])
        v = [("7b vi ≥ +0,012", d("vi", "7b") >= 0.012, f"{d('vi', '7b'):+.4f}"), ("Req 10 P4 vi ≥ +0,010", d("vi", "10P4") >= 0.010, f"{d('vi', '10P4'):+.4f}"),
             ("tệp 01 vi ≤ nền + 0", dt("vi") <= 0, f"{dt('vi'):+.1f} ({J[('vi', 'that')]})"),
             ("tệp chỉ-xoá bắt được giảm 0 (mỗi nền)", all(y >= x for x, y in zip(c0, c1)), f"{c0} → {c1}")]
    elif a.pp == 2:
        v = [("Req 10 P4 vi ≥ +0,012", d("vi", "10P4") >= 0.012, f"{d('vi', '10P4'):+.4f}"), ("Req 11 P4 vi tụt ≤ 0,005", d("vi", "11P4") >= -0.005, f"{d('vi', '11P4'):+.4f}"),
             ("tệp 01 vi +0", dt("vi") <= 0, f"{dt('vi'):+.1f} ({J[('vi', 'that')]})")]
    else:
        v = []
        for lg in ("vi", "en"):
            t0, t1 = J[(lg, "that")]; p1 = J[(lg, "4")][1]
            v += [(f"{lg} Req 4 giảm ≥ 2 tệp thật ở mỗi nền", all(y <= x - 2 for x, y in zip(t0, t1)), f"{t0} → {t1}"),
                  (f"{lg} cả 3 nền Req 4 < 2,80 %", max(p1) < 0.028, " / ".join(f"{100 * z:.2f} %" for z in p1)),
                  (f"{lg} P(Req 4 ≤ 3 %) ≥ 0,85", J[(lg, "P4", "mới")] >= 0.85, f"{J[(lg, 'P4', 'mới')]:.2f}")]
            for k in ("7a", "7b", "10P4"):
                v.append((f"{lg} {k} tụt ≤ 0,003", d(lg, k) >= -0.003, f"{d(lg, k):+.4f}"))
        v.append(("ô kênh gốc (bộ thực tế)", None, "chỉ chấm nếu mọi vế natvi qua"))
    for nm, ok, s in v:
        L.append(f"- {nm}: {s} ⇒ {'ĐẠT' if ok else 'TRƯỢT' if ok is not None else '—'}")
    qua = all(ok for _, ok, _ in v if ok is not None)
    L += ["", f"⇒ **PP{a.pp} bước 0 (vế natvi): {'QUA' if qua else 'TRƯỢT'}**", ""]
    s = "\n".join(L); print(s); os.makedirs(OUT, exist_ok=True); open(os.path.join(OUT, f"bang_{a.ten}.md"), "w", encoding="utf-8").write(s + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["len", "bang"]); ap.add_argument("--ten", required=True); ap.add_argument("--lg", default="vi")
    ap.add_argument("--pb"); ap.add_argument("--pp", type=int, default=3); ap.add_argument("--khong_len", action="store_true"); a = ap.parse_args()
    {"len": len_, "bang": bang}[a.cmd](a)
