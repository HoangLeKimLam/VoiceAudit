# -*- coding: utf-8 -*-
"""27/11 (CONTEXT #428-#429): bang chi tieu theo DUNG v6/natural/req_check cua P0 — hai cot «he thong» (req_check.metrics) va «phan P4»
(Req 10 gop ghep + xoa; Req 11 chi ghep) — kem bootstrap TEP (P(dat), KTC 90 %, nen thap nhat).
Bien the: UV (ung vien, f03 0,5 %), A1R (f03 0,5 %), A1R_EN045 (A1R, f03 en 0,45 %; vi giu 0,5 %).
  python experts/P4/n1126/kiem/s5b.py --B 500 --md experts/P4/dem/N1127_CHI_TIEU_P0.md"""
import argparse, json, os, pickle, sys
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, KHO)
from v6.natural import req_check as RC  # noqa: E402
S3 = ("vft4v", "vft4vs1", "vft4vs2"); C4 = os.path.join(KHO, "experts", "P4", "cache")
CT = {"4": (0.03, -1), "7a": (0.80, 1), "7b": (0.65, 1), "10": (0.78, 1), "11": (0.80, 1), "10P4": (0.78, 1), "11P4": (0.80, 1)}
TEN = {"4": "Req 4 báo nhầm tệp thật (hệ thống)", "7a": "7a F1 ghép", "7b": "7b F1 xoá", "10": "Req 10 mốc ≤ 500 ms — hệ thống (mọi loại sửa)",
       "11": "Req 11 IoU — hệ thống (mọi loại sửa, trừ xoá)", "10P4": "Req 10 — phần P4 (ghép + xoá gộp)", "11P4": "Req 11 — phần P4 (ghép)"}


def nap(v, s, lg):
    if v == "UV":
        d = pickle.load(open(os.path.join(C4, "n1122_bs", f"rec_{s}.pkl"), "rb")); f = 0.005
    else:
        d = pickle.load(open(os.path.join(C4, "n1126_kiem", f"rec_A1R_{s}.pkl"), "rb")); f = 0.0045 if (v == "A1R_EN045" and lg == "en") else 0.005
    return [d[f][i] for i in d["sets"][lg]]


def p4(rs):
    """(k10, n10) ghep + xoa; (s11, n11) ghep — dung nguyen ham P0, bo tep Constraint."""
    k10 = n10 = s11 = n11 = 0.0
    for r in rs:
        if RC.constraint_reasons(r) is not None:
            continue
        rows = RC.live_rows(r); rt = [RC.row_type(x) for x in rows]
        for e in (r.get("_m") or {}).get("edits") or []:
            t = RC.edit_type(e)
            if t not in ("ghep", "xoa") or not RC.is_segment(e):
                continue
            same = [x for x, tt in zip(rows, rt) if tt == t and RC.is_segment(x)]
            n10 += 1; k10 += any(RC.edge_ok(e, x, t) for x in same)
            if t == "ghep":
                ov = [q for q in (RC.iou((x["start"], x["end"]), (e["start"], e["end"])) for x in same) if q > 0]
                if ov:
                    s11 += max(ov); n11 += 1
    return {"10P4": k10 / max(n10, 1), "11P4": s11 / max(n11, 1)}


def chi(rs):
    m = RC.metrics(rs); return {k: float(m[k]) for k in ("4", "7a", "7b", "10", "11")} | p4(rs)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--B", type=int, default=500); ap.add_argument("--md", required=True); a = ap.parse_args()
    rng = np.random.default_rng(0); J = {}
    L = ["# N1127 — Chỉ tiêu theo ĐÚNG `v6/natural/req_check` của P0: số hệ thống và phần P4, kèm độ chắc", "",
         f"Thước cuối (A2X, phân vị higher, tách dòng xoá); vi = natvi (b) không VSS, en = naten; TB 3 nền; bootstrap tệp {a.B} lần (thật / sửa lấy riêng, ngưỡng giữ nguyên). "
         "«Hệ thống» = `req_check.metrics` (Req 10 / 11 gộp MỌI loại sửa dạng đoạn, kể cả loại của lane khác). «Phần P4» = cùng hàm P0, chỉ thao tác ghép + xoá (Req 10) / ghép (Req 11). "
         "Không phủ nhiễu học lại mô hình.", ""]
    for v, tv in (("UV", "ứng viên W6B2M3"), ("A1R", "ứng viên + A1R"), ("A1R_EN045", "ứng viên + A1R + ngân sách en 0,45 % (vi 0,5 %)")):
        for lg in ("vi", "en"):
            R = [nap(v, s, lg) for s in S3]
            real = np.array([r["expected"] == "01" for r in R[0]]); ir, ie = np.where(real)[0], np.where(~real)[0]
            g = [chi(r) for r in R]; bs = {k: np.zeros(a.B) for k in CT}
            for b in range(a.B):
                j = np.r_[rng.choice(ir, len(ir)), rng.choice(ie, len(ie))]
                m = [chi([r[x] for x in j]) for r in R]
                for k in CT:
                    bs[k][b] = np.mean([x[k] for x in m])
            L += [f"## {tv} — {lg}", "", "| chỉ tiêu | cần | TB | nền thấp nhất | KTC 90 % | P(đạt) | xếp loại |", "|---|---|---|---|---|---|---|"]
            for k, (c, sg) in CT.items():
                x = bs[k]; p = float(np.mean(sg * (x - c) >= 0)); tb = float(np.mean([q[k] for q in g])); lo = (max if sg < 0 else min)(q[k] for q in g)
                fm = (lambda z: f"{100 * z:.2f} %") if k == "4" else (lambda z: f"{z:.4f}")
                xl = "chắc đạt" if p >= 0.95 else "mỏng" if p >= 0.7 else "đồng xu" if p >= 0.3 else "chắc trượt"
                L.append(f"| {TEN[k]} | {'≤' if sg < 0 else '≥'} {fm(c)} | {fm(tb)} | {fm(lo)} | [{fm(np.quantile(x, .05))}; {fm(np.quantile(x, .95))}] | {p:.2f} | {xl} |")
                J[f"{v}|{lg}|{k}"] = {"tb": tb, "thap": lo, "p": p}
            L.append(""); print(v, lg, "xong", flush=True)
    open(a.md, "w", encoding="utf-8").write("\n".join(L) + "\n"); json.dump(J, open(os.path.join(C4, "n1126_kiem", "s5b.json"), "w"), indent=1); print("\n".join(L))


if __name__ == "__main__":
    main()
