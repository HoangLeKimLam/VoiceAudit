# -*- coding: utf-8 -*-
"""q12_rtf_bag bao: gop out/{xlsr,tv}_t{4,1}.json -> bang RTF (truc tiep 20 tep + quan the OOF qua mo hinh chi phi theo lo) -> experts/P4/dem/N1112_RTF_BAG2.md
  python experts/P4/n1111/q12_rtf_bag/bao.py [--out <md>]"""
import json
import os
import pickle
import sys
import time

import numpy as np

K = "/data/work/longvnm/local/VoiceAudit_longvnm"
OUT = os.path.join(K, "experts", "P4", "n1111", "q12_rtf_bag", "out")
MD = os.path.join(K, "experts", "P4", "dem", "N1112_RTF_BAG2.md")
VER4 = 0.0025                     # verify_v1, 4 nhan (do_rtf.py, CONTEXT) — KHONG do lai
TRAN = 0.06
SEEDS = ("", "_s1", "_s2")
# uoc luong ghep q06 §5 (4 nhan, TB tep vi): nen + K x (A1 + Zipformer sau cong); khong co X0 / W
UOC = {("S-a", 1): 0.049 + 0.0116, ("S-a", 2): 0.049 + 2 * 0.0116, ("S-a", 3): 0.049 + 3 * 0.0116,
       ("S-b", 1): 0.025 + 0.0116, ("S-b", 2): 0.025 + 2 * 0.0116, ("S-b", 3): 0.025 + 3 * 0.0116}


def dinh(c, san=None):
    c = np.asarray(c, np.float32); l = np.r_[-1, c[:-1]]; r = np.r_[c[1:], -1]
    return np.where(((c >= san) if san else (c > 2e-4)) & (c >= l) & (c >= r))[0]


def chiphi(micro: dict, nm: str, n: int, j: int) -> float:
    """chi phi 1 tep co n ung vien (lo 16 nhu do.py): noi suy tuyen tinh tren median micro[nm_k] (j = 0 wall, 1 cpu)."""
    if n <= 0:
        return 0.0
    ks = sorted(int(k.split("_")[1]) for k in micro if k.startswith(nm + "_"))
    v = [np.median([x[j] for x in micro[f"{nm}_{k}"]]) for k in ks]
    q, r = divmod(n, 16)
    return q * v[ks.index(16)] + (np.interp(r, [0] + ks, [0.0] + v) if r else 0.0)


def nap(part, thr):
    p = os.path.join(OUT, f"{part}_t{thr}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def cau_hinh(xr: dict, tr: dict, j: int, lap: int) -> dict:
    """RTF theo tep (truc tiep) cho moi (kich ban, so seed) + phan chung; j = 0 wall, 1 cpu. Moi phan lay vong `lap`."""
    X, T = xr["laps"][lap]["rec"], tr["laps"][min(lap, len(tr["laps"]) - 1)]
    ver = VER4 * (4 if tr["thr"] == 1 and j == 1 else 1)              # verify: 4 nhan; quy cpu-s 1 luong = x4
    out = {}
    for i, fi in xr["files"].items():
        d = fi["dur"]; x = X[i]; t = T[i]
        g = lambda k: t.get(k, (0.0, 0.0))[j]  # noqa: E731
        than, ft2, ft4 = x["than"][j] / d, x["ft2"][j] / d, x["ft4"][j] / d
        tv = {}
        for k in (1, 2, 3):
            if fi["lang"] == "vi":
                zg = sum(g("a1g" + s) + g("zfg" + s) for s in SEEDS[:k]); zn = sum(g("a1n" + s) + g("zfn" + s) for s in SEEDS[:k])
                tv[k] = ((zg + g("x0zf")) / d, (zn + g("x0zf")) / d)
            else:
                tv[k] = ((g("W") + g("x0a1") + g("x0zf")) / d,) * 2
        out[i] = dict(than=than, ft2=ft2, ft4=ft4, nen={"S-a": ft4 + ver, "S-b": ft4 - ft2 + ver}, tv=tv)
    return out


def quan_the(micro: dict, rb: dict, j: int) -> dict:
    """RTF P4 theo tep tren quan the OOF: nen = he so/giay do truc tiep (rb), thanh vien = chi phi theo lo (micro) x so ung vien tu OOF."""
    O = os.path.join(K, "experts", "P4", "oof")
    V0 = pickle.load(open(os.path.join(O, "vft4v.pkl"), "rb")); VS = pickle.load(open(os.path.join(O, "m01_nen_vi_vft4v.pkl"), "rb"))
    Q = {}
    for lang, s in (("vi", "natvi"), ("en", "naten")):
        for e in json.load(open(f"{K}/data_labels/v6/{s}/manifest.json", encoding="utf-8")):
            m = e["meta"]; i = e["id"]
            if e["cfg"] != "goc" or m.get("source") == "vss" or m.get("lockbox") or i not in V0 or i not in VS:
                continue
            c0 = np.asarray(V0[i])[:, 0] if lang == "vi" else np.asarray(VS[i])[:, 0]; c1 = np.asarray(VS[i])[:, 1]
            D = dinh(c0); ng, na, nx = int((c0[D] >= 0.1).sum()), len(D), len(dinh(c1, 0.02))
            d = len(c0) * 0.02
            if lang == "vi":
                tg = {k: (k * (chiphi(micro, "a1", ng, j) + chiphi(micro, "zf", ng, j)) + chiphi(micro, "zf", nx, j)) / d for k in (1, 2, 3)}
                tn = {k: (k * (chiphi(micro, "a1", na, j) + chiphi(micro, "zf", na, j)) + chiphi(micro, "zf", nx, j)) / d for k in (1, 2, 3)}
            else:
                tg = tn = {k: (chiphi(micro, "a1", na, j) + chiphi(micro, "a1", nx, j) + chiphi(micro, "zf", nx, j)) / d for k in (1, 2, 3)}
            Q[i] = dict(lang=lang, that=not m.get("level2"), ng=ng, na=na, nx=nx, d=d, tg=tg, tn=tn)
    return Q


def f4(x):
    return f"{x:.4f}"


def main():
    md = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else MD
    x4, t4, x1, t1 = nap("xlsr", 4), nap("tv", 4), nap("xlsr", 1), nap("tv", 1)
    assert x4 and t4, "thieu out/xlsr_t4.json / tv_t4.json"
    nl = len(x4["laps"])
    R4 = [cau_hinh(x4, t4, 0, l) for l in range(nl)]
    R1 = [cau_hinh(x1, t1, 1, l) for l in range(len(x1["laps"]))] if x1 and t1 else None
    ids = list(x4["files"]); grp = lambda i: ("vi" if x4["files"][i]["lang"] == "vi" else "en") + (" thật" if "nguyen_ban" in i else " sửa")  # noqa: E731
    L = [f"# N1112 — RTF THẬT bản ứng viên ZW(bagK) + X0 + W + X, CPU 4 nhân ({time.strftime('%d/%m %H:%M')})", ""]
    tai = [(l["load"], l["busy"], l["other"]) for l in x4["laps"]] + [(a["load"], a["busy"], a["other"]) for l in t4["laps"] for a in l.get("_tai", [])]
    L += ["**Cách đo.** `experts/P4/n1111/q12_rtf_bag/do.py` (job `00_0uutien_q12_b_x4` / `_c_c1`). Wall-clock `perf_counter`, `torch.set_num_threads(4)`, "
          f"`taskset -c {x4['cores'][0]}-{x4['cores'][-1]}`; song song cpu-s 1 luồng `taskset -c 35` như q06. {nl} vòng / phần, khởi động trước khi đo, mô hình nạp sẵn (không tính).",
          "- 20 tệp goc 8–30 s, 1 / fold, không VSS, không lockbox: natvi `nguyen_ban` (đúng 5 tệp q06 §1), naten `nguyen_ban`, natvi + naten `ghep_thay` "
          "(tệp sửa — tệp thật gần như **không có ứng viên qua cổng**, nên phải có tệp sửa mới đo được thành viên).",
          "- Thân XLS-R int8 16 tầng · FT-2 (hs[6]) · FT-4v 12 tầng int8 (hs[0], dựng đúng) như `rtf_probe.py` q06. Thành viên fp32, lô ≤ 16, gồm cả mel / fbank: "
          "ZW = A1 whisper + Zipformer × K seed trên đỉnh cột 0 vft4v p ≥ 0,1 (G1); X0 = đỉnh cột 1 ≥ 0,02 (vi: Zipformer s0; en: A1 s0 + Zipformer s0); "
          "W = A1 s0 trên mọi đỉnh cột 0 tệp en (không cổng, như `wx.py`). Ứng viên lấy từ OOF (`vft4v.pkl`, `m01_nen_vi_vft4v.pkl`).",
          f"- verify_v1 = {VER4} (4 nhân, CONTEXT `do_rtf.py`) **cộng hằng, không đo lại**. Giải mã A1 / A2X ≈ 0 (q06 §1) — không đo.",
          "- S-a = FT-4v nhánh riêng (P4 trả FT-4v + verify + thành viên). S-b = FT-4v thay FT-2 (P4 trả FT-4v − FT-2 + verify + thành viên). Trần lane P4 0,06 tính trên **phần P4**.",
          f"- **Tải máy:** load 1 phút {min(t[0] for t in tai):.0f}–{max(t[0] for t in tai):.0f} / 40 nhân; 4 nhân ghim bận TB {np.mean([t[1] for t in tai]):.2f} / 4, "
          f"trong đó tiến trình khác chiếm {np.mean([t[2] for t in tai]):.2f} nhân (TB), tối đa {max(t[2] for t in tai):.2f}.", ""]

    # ---- 1. phan chung + nen
    def agg(R, key, sub=None, fil=lambda i: True):
        """TB theo tep, p90 theo tep (vong median), sd giua cac vong cua TB"""
        per = [np.mean([(r[i][key] if sub is None else r[i][key][sub]) for i in ids if fil(i)]) for r in R]
        mat = np.array([[(r[i][key] if sub is None else r[i][key][sub]) for i in ids if fil(i)] for r in R])
        med = np.median(mat, 0)
        return float(np.mean(per)), float(np.percentile(med, 90)), float(np.std(per, ddof=1)) if len(per) > 1 else float("nan")
    L += ["## 1. Phần chung hệ thống và nền (20 tệp; TB / p90 theo tệp / sd giữa các vòng)", "",
          "| phần | 4 luồng thật (wall/s) | 1 luồng cpu-s/s | «/4» lý tưởng | thật ÷ (/4) | thuộc |", "|---|---|---|---|---|---|"]
    for k, nm, th in (("than", "thân XLS-R int8 16 tầng", "chung"), ("ft2", "nhánh FT-2", "chung (S-a) / bị thay (S-b)"), ("ft4", "nhánh FT-4v 12 tầng", "P4")):
        a = agg(R4, k); b = agg(R1, k) if R1 else (np.nan,) * 3
        L.append(f"| {nm} | {f4(a[0])} / {f4(a[1])} / ±{f4(a[2])} | {f4(b[0])} / {f4(b[1])} | {f4(b[0] / 4)} | ×{a[0] / (b[0] / 4):.2f} | {th} |")
    for s in ("S-a", "S-b"):
        a = agg(R4, "nen", s); b = agg(R1, "nen", s) if R1 else (np.nan,) * 3
        L.append(f"| **nền P4 {s}** (+ verify {VER4}) | **{f4(a[0])}** / {f4(a[1])} / ±{f4(a[2])} | {f4(b[0])} | {f4(b[0] / 4)} | ×{a[0] / (b[0] / 4):.2f} | P4 |")
    L.append("")

    # ---- 2. truc tiep
    L += ["## 2. Phần P4 đo trực tiếp trên 20 tệp, 4 luồng thật (TB / p90 theo tệp / sd giữa vòng)", "",
          "| nhóm tệp | ứng viên / tệp (cổng / mọi / X0) | thành viên K=1 | K=2 | K=3 | **S-b K=1 / 2 / 3** | **S-a K=1 / 2 / 3** |", "|---|---|---|---|---|---|---|"]
    tot = lambda r, i, s, k: r[i]["nen"][s] + r[i]["tv"][k][0]  # noqa: E731
    for G in ("vi thật", "vi sửa", "en thật", "en sửa", "mọi"):
        fil = (lambda i: True) if G == "mọi" else (lambda i, G=G: grp(i) == G)
        n = [(len(t4["files"][i]["g"]), len(t4["files"][i]["all"]), len(t4["files"][i]["x0"])) for i in ids if fil(i)]
        cells = []
        for k in (1, 2, 3):
            per = [np.mean([r[i]["tv"][k][0] for i in ids if fil(i)]) for r in R4]
            cells.append(f"{f4(np.mean(per))} ±{f4(np.std(per, ddof=1))}")
        for s in ("S-b", "S-a"):
            c = []
            for k in (1, 2, 3):
                per = [np.mean([tot(r, i, s, k) for i in ids if fil(i)]) for r in R4]
                med = np.median([[tot(r, i, s, k) for i in ids if fil(i)] for r in R4], 0)
                c.append(f"{f4(np.mean(per))} ({f4(np.percentile(med, 90))})")
            cells.append(" / ".join(c))
        L.append(f"| {G} | {' '.join(f'{a}/{b}/{x}' for a, b, x in n)} | " + " | ".join(cells) + " |")
    L += ["", "Ô S-a / S-b: TB (p90 theo tệp). Thành viên không cổng (vi, K = 1/2/3, TB 20 tệp): "
          + " / ".join(f4(np.mean([np.mean([r[i]['tv'][k][1] for i in ids]) for r in R4])) for k in (1, 2, 3)), ""]

    # ---- 3. micro
    mi = t4["micro"]; m1 = t1["micro"] if t1 else None
    L += ["## 3. Chi phí 1 lần gọi theo số ứng viên (fold 0, s0; đặc trưng + forward; median các lần)", "",
          "| n | A1 4 luồng wall ms | A1 1 luồng cpu ms | thật ÷ (/4) | Zipformer 4 luồng ms | Zipformer 1 luồng ms | thật ÷ (/4) |", "|---|---|---|---|---|---|---|"]
    for n in (1, 2, 3, 4, 6, 8, 12, 16):
        w = lambda M, nm, j: np.median([x[j] for x in M[f"{nm}_{n}"]]) * 1000 if M else np.nan  # noqa: E731
        L.append(f"| {n} | {w(mi, 'a1', 0):.0f} | {w(m1, 'a1', 1):.0f} | ×{w(mi, 'a1', 0) / (w(m1, 'a1', 1) / 4):.2f} | {w(mi, 'zf', 0):.0f} | {w(m1, 'zf', 1):.0f} | ×{w(mi, 'zf', 0) / (w(m1, 'zf', 1) / 4):.2f} |")
    L.append("")

    # ---- 4. quan the
    rb = R4
    Q4 = quan_the(mi, rb, 0)
    nen = {s: float(np.mean([agg(R4, "nen", s)[0]])) for s in ("S-a", "S-b")}
    nen_p90 = {s: agg(R4, "nen", s)[1] for s in ("S-a", "S-b")}
    L += ["## 4. Quần thể (số ứng viên theo tệp từ OOF × chi phí theo lô §3; nền = hệ số 4 luồng §1) — **BẢNG CHÍNH**", "",
          "Nền P4 theo giây gần như hằng (khúc 32 s), nên RTF tệp = nền §1 + thành viên(tệp). p90 = p90 theo tệp của phần thành viên + nền TB.", "",
          "| quần thể | N tệp | ứng viên / s TB (cổng / mọi / X0) | thành viên K=1 / 2 / 3: TB (p90) | **S-b K=1 / 2 / 3: TB (p90)** | **S-a K=1 / 2 / 3: TB (p90)** |", "|---|---|---|---|---|---|"]
    TOM = {}
    for nm, fil in (("vi goc không VSS (mọi tệp, thước (b))", lambda q: q["lang"] == "vi"), ("vi thật không VSS", lambda q: q["lang"] == "vi" and q["that"]),
                    ("en goc (mọi tệp)", lambda q: q["lang"] == "en"), ("en thật", lambda q: q["lang"] == "en" and q["that"])):
        qs = [q for q in Q4.values() if fil(q)]
        rate = [np.mean([q[k] / q["d"] for q in qs]) for k in ("ng", "na", "nx")]
        tvk = {k: np.array([q["tg"][k] for q in qs]) for k in (1, 2, 3)}
        c = [" / ".join(f"{f4(tvk[k].mean())} ({f4(np.percentile(tvk[k], 90))})" for k in (1, 2, 3))]
        for s in ("S-b", "S-a"):
            v = {k: (nen[s] + tvk[k].mean(), nen[s] + np.percentile(tvk[k], 90)) for k in (1, 2, 3)}
            TOM[(nm, s)] = v
            c.append(" / ".join(f"{'**' if v[k][0] <= TRAN else '❌'}{f4(v[k][0])}{'**' if v[k][0] <= TRAN else ''} ({f4(v[k][1])})" for k in (1, 2, 3)))
        L.append(f"| {nm} | {len(qs)} | {rate[0]:.3f} / {rate[1]:.3f} / {rate[2]:.3f} | " + " | ".join(c) + " |")
    L.append("")
    # ---- 5. so uoc luong + bien
    V = "vi goc không VSS (mọi tệp, thước (b))"
    L += ["## 5. So trần 0,06 và ước lượng q06 §5 (quần thể vi mọi tệp, 4 luồng thật)", "",
          "| kịch bản | K seed | RTF thật TB | p90 | ước lượng q06 (không X0 / W) | thật ÷ ước | biên còn lại tới 0,06 (TB / p90) |", "|---|---|---|---|---|---|---|"]
    for s in ("S-b", "S-a"):
        for k in (1, 2, 3):
            a, p = TOM[(V, s)][k]
            L.append(f"| {s} | {k}{' (bag2)' if k == 2 else ' (bag3)' if k == 3 else ''} | **{f4(a)}** | {f4(p)} | {f4(UOC[(s, k)])} | ×{a / UOC[(s, k)]:.2f} | {TRAN - a:+.4f} / {TRAN - p:+.4f} |")
    L.append("")
    open(md, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L)); print("->", md)
    json.dump({f"{a}|{b}|{k}": v for (a, b), d in TOM.items() for k, v in d.items()}, open(os.path.join(OUT, "tom.json"), "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
