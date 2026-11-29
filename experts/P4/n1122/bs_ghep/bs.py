# -*- coding: utf-8 -*-
"""22/11 (Long: «cac req da dat co on dinh khong?»): bootstrap THUOC CUOI cho ung vien W6B2M3 (7a / 10g / 11g / 7b / Req 4).
  ghi  : giai ma A2X (higher + tach xoa) 3 nen x f03 {0,0025; 0,005; 0,0075} (nguong dich ~ -1 / 0 / +1 hang tep that), luu records -> cache/n1122_bs/
  bao  : (A) lay lai TEP (that va sua tach rieng, cung chi so cho 3 nen) nguong co dinh -> P(chi so TB 3 nen >= chi tieu), KTC 90 %;
         (B) do nhay nguong: chi so o f03 0,0025 / 0,0075.
  python experts/P4/n1122/bs_ghep/bs.py ghi ; python experts/P4/n1122/bs_ghep/bs.py bao --md experts/P4/dem/N1122_BS_GHEP.md"""
import argparse, os, pickle, sys
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, KHO)
CD = os.path.join(KHO, "experts", "P4", "cache", "n1122_bs")
SEEDS = ("vft4v", "vft4vs1", "vft4vs2"); FS = (0.0025, 0.005, 0.0075); BOUND = "gt_p4_w6b2m3_{s}_ns005"
CT = {"7a": (0.80, 1), "7b": (0.65, 1), "10g": (0.78, 1), "11g": (0.80, 1), "4": (0.03, -1)}   # chi tieu P0; -1 = phai <=


def ghi(a):
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    from experts.P4.n1111.q02_req10_en import wx
    F9.PHAN_VI, F.TACH_XOA = "higher", True
    os.makedirs(CD, exist_ok=True)
    for s in SEEDS:
        p = os.path.join(CD, f"rec_{s}.pkl")
        if os.path.exists(p):
            continue
        b = BOUND.format(s=s); ctx = F9.Ctx9(b, b, "h2", F.NAT_SETS, drop_real_src=("vss",))
        src = {i: str(ctx.items[i]["meta"].get("source")) for i in ctx.ids}
        sets = {"vi": [i for i in ctx.ids if ctx.items[i]["set"] == "v6natvi" and src[i] != "vss"], "en": [i for i in ctx.ids if ctx.items[i]["set"] == "v6naten"]}
        out = {"sets": sets}
        for f in FS:
            ctx._r3.clear(); u = wx.giai_ma("A2X")
            try:
                R = {r["id"]: r for r in ctx.records(f, 0.005, 0.0025, 0.0)}
            finally:
                u()
            out[f] = R; print(s, f, len(R), flush=True)
        pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)


def bao(a):
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
    chi = lambda rs: {k: v for k, v in KCD._chi(rs).items() if k in CT}  # noqa: E731
    D = {s: pickle.load(open(os.path.join(CD, f"rec_{s}.pkl"), "rb")) for s in SEEDS}
    L = ["# N1122 — các chỉ số ĐÃ ĐẠT có ổn định không: bootstrap thước cuối (ứng viên W6B2M3)", "",
         f"Giải mã A2X, phân vị «higher», tách dòng xoá; vi = (b) không VSS, en = naten. (A) {a.B} lần lấy lại TỆP có hoàn lại (tệp thật và tệp sửa lấy riêng, "
         "cùng chỉ mục cho 3 nền ⇒ chỉ số = TB 3 nền như báo cáo); ngưỡng giữ nguyên (đã đặt từ tệp thật fold khác). "
         "(B) độ nhạy ngưỡng: f03 0,25 % / 0,75 % ≈ ngưỡng dời ±1 hạng tệp thật. Không phủ nhiễu học lại mô hình.", ""]
    rng = np.random.default_rng(0)
    for lg in ("vi", "en"):
        ids = D[SEEDS[0]]["sets"][lg]; R0 = {s: [D[s][0.005][i] for i in ids] for s in SEEDS}
        real = np.array([r["expected"] == "01" for r in R0[SEEDS[0]]]); ir, ie = np.where(real)[0], np.where(~real)[0]
        goc = {s: chi(R0[s]) for s in SEEDS}
        bs = {k: np.zeros(a.B) for k in CT}
        for b in range(a.B):
            j = np.r_[rng.choice(ir, len(ir)), rng.choice(ie, len(ie))]
            m = [chi([R0[s][x] for x in j]) for s in SEEDS]
            for k in CT:
                bs[k][b] = np.mean([x[k] for x in m])
            if b % 100 == 0:
                print(lg, b, flush=True)
        nh = {f: {s: chi([D[s][f][i] for i in ids]) for s in SEEDS} for f in FS if f != 0.005}
        L += [f"## {lg} — {len(ir)} tệp thật, {len(ie)} tệp sửa", "",
              "| chỉ số | chỉ tiêu | gốc TB 3 nền (từng nền) | (A) TB ± sd | (A) KTC 90 % | (A) P(đạt) | (B) ngưỡng −1 hạng (f03 0,25 %) | (B) ngưỡng +1 hạng (f03 0,75 %) |", "|---|---|---|---|---|---|---|---|"]
        for k, (c, sg) in CT.items():
            g = [goc[s][k] for s in SEEDS]; x = bs[k]; p = np.mean(sg * (x - c) >= 0)
            fm = lambda v: f"{100 * v:.2f} %" if k == "4" else f"{v:.4f}"  # noqa: E731
            L.append(f"| {k} | {'≤' if sg < 0 else '≥'} {fm(c)} | {fm(np.mean(g))} ({' / '.join(fm(v) for v in g)}) | {fm(x.mean())} ± {fm(x.std())} | "
                     f"[{fm(np.quantile(x, .05))}; {fm(np.quantile(x, .95))}] | **{p:.2f}** | "
                     + " | ".join(fm(np.mean([nh[f][s][k] for s in SEEDS])) for f in (0.0025, 0.0075)) + " |")
        L.append("")
    s = "\n".join(L); print(s); open(os.path.join(KHO, a.md), "w", encoding="utf-8").write(s + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["ghi", "bao"]); ap.add_argument("--B", type=int, default=1000); ap.add_argument("--md")
    a = ap.parse_args(); {"ghi": ghi, "bao": bao}[a.cmd](a)
