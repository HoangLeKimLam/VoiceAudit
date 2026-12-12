# -*- coding: utf-8 -*-
"""10/12 CHAC2 (CONTEXT #567): ngan sach RIENG cot ghep b0 (fg) / cot xoa b1 (fx), RIENG tung ngon ngu -> lam chac Req 4.
  rec --s S              (TRONG CAY VA_i8du) records MULCQG cho 25 cap (fg, fx) -> n1210_chac2/rec_g{fg}x{fx}_<s>.pkl (phan nghin)
  cham --lg vi|en        (kho goc) them LEN: vi LEN7V-R1, en LEN2 QTH 0,995 / 1,0
  bang --B 500 --md M    bootstrap + cong #567 + luat chon"""
import argparse, json, os, pickle, sys
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts/P4/n1210/chac"))
import chac as C  # noqa: E402
V = os.environ.get("CHAC_V", "2")                                     # 3 = CHAC3 (#570): bound mulcqgn, chi en, g in {5, 2}
VA2 = f"/data/work/longvnm/local/VA_i8du/experts/P4/cache/n1210_chac{V}"
CD2 = os.path.join(KHO, f"experts/P4/cache/n1210_chac{V}")
GS = (5, 4, 3, 2, 1); CB = [(g, x) for g in GS for x in GS] if V == "2" else [(g, x) for g in (5, 3, 2) for x in (5, 7, 8, 10, 15)] if V == "5" else [(g, x) for g in (5, 2) for x in GS]; S3 = C.S3
PAT = "gt_p4_w6b2m3mulcqg_{s}_ns005" if V in ("2", "5") else "gt_p4_w6b2m3mulcqgn_{s}_ns005"; LGS = ("vi", "en") if V in ("2", "5") else ("en",)


def rec(a):
    sys.path.insert(0, os.path.join(KHO, "experts/P4/n1126/kiem")); import on_dinh as OD
    from v6.boundary import fuse9 as F9
    from experts.P4.n1111.q02_req10_en import wx
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
    code = {100 + k: c for k, c in enumerate(CB)}; th0 = F9.Ctx9.th; gm0 = wx.giai_ma

    def th(self, key, vals, q):
        c = round(q)                                   # A2X goi b0 voi q - q2 (cot ghep chia q - q2 / q2) -> giu do lech
        if key in ("b0", "b1") and c in code:
            q = max(0.0, round(code[c][int(key[1])] / 1000 + (q - c), 9))
        return th0(self, key, vals, q)
    F9.Ctx9.th = th; wx.giai_ma = lambda gm, q2=None: gm0(gm, KCD.Q2)
    os.makedirs(CD2, exist_ok=True)
    for s in a.s:
        b = PAT.format(s=s); o = OD.ghi_rec(b, OD.za1(b), f03s=tuple(code))
        for c, (g, x) in code.items():
            d = {lg: [o[c][i] for i in ids] for lg, ids in o["sets"].items()}; p = os.path.join(CD2, f"rec_g{g}x{x}_{s}.pkl")
            pickle.dump(d, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
        print(s, "xong", len(code), flush=True)


def dung(a):
    """CHAC3 (#570, TRONG CAY): cot 1 = h6w6b2m3mulcqg (vi y nguyen) + en tu h6w6b2m3n (khong bao hoa) -> oof/h6w6b2m3mulcqgn_<s>.pkl"""
    from experts.P4 import common as CM
    it = CM.items_nat()
    for s in S3:
        A = pickle.load(open(os.path.join(CM.OOF_DIR, f"h6w6b2m3mulcqg_{s}.pkl"), "rb")); N = pickle.load(open(os.path.join(CM.OOF_DIR, f"h6w6b2m3n_{s}.pkl"), "rb"))
        en = [i for i in A if i in it and it[i]["set"] == "v6naten" and i in N]
        out = {**A, **{i: N[i] for i in en}}; print(s, "thay en", len(en), "/", len(A), "->", CM.save_oof(f"h6w6b2m3mulcqgn_{s}", out), flush=True)


def bien(lg):
    return [(f"g{g}x{x}" + ("" if lg == "vi" else f"q{q}"), q, ("R1",) if lg == "vi" else ("R0",), lambda s, g=g, x=x: os.path.join(VA2, f"rec_g{g}x{x}_{s}.pkl"))
            for g, x in CB for q in ((1.0,) if lg == "vi" else (0.995, 1.0) if V == "2" else (0.995,))]


def cham(a):
    C.CD = CD2; C.variants = bien; C.cham(a)


GK = {"vi": ("7a", "11P4"), "en": ("7a", "7b", "10P4", "11P4")}


def bang(a):
    rng = np.random.default_rng(0); J = {}
    L = [f"# CHAC{V} ({ {'2': '#567', '3': '#570', '5': '#575'}[V] }) — ngân sách riêng cột ghép (fg) / cột xoá (fx), TB 3 nền, bootstrap theo tệp {a.B} lần", "",
         "Mỗi ô: TB · P(đạt). «tệp thật» = số tệp thật bị báo / nền. Cổng: G4 = Req 4 P ≥ 0,95 ∧ mọi nền ≤ 3 %; GK = req đang đạt P ≥ 0,95.", ""]
    goc = pickle.load(open(C.nen(5, S3[0]), "rb"))
    for lg in LGS:
        ids = [r["id"] for r in goc[lg]]; real = np.array([r["expected"] == "01" for r in goc[lg]]); ir, ie = np.where(real)[0], np.where(~real)[0]
        W = np.zeros((a.B, len(ids)))
        for b in range(a.B):
            np.add.at(W[b], rng.choice(ir, len(ir)), 1); np.add.at(W[b], rng.choice(ie, len(ie)), 1)
        R = []
        for tag, q, Rs, _ in bien(lg):
            X = []
            for s in S3:
                d = {r["id"]: r for r in pickle.load(open(os.path.join(CD2, f"rec_{lg}_{tag}_{Rs[0]}_{s}.pkl"), "rb"))}; X.append(C.vec([d[i] for i in ids]))
            per = [C.chi(x.sum(0)) for x in X]; bs = [C.chi(W @ x) for x in X]; o = {"ten": tag, "that": [int(x[:, 0].sum()) for x in X]}
            for k, (c, sg) in C.CT.items():
                v = np.mean([b_[k] for b_ in bs], 0)
                o[k] = (float(np.mean([p[k] for p in per])), float(np.mean(sg * (v - c) >= 0)))
            o["nen4"] = [float(p["4"]) for p in per]
            o["G4"] = bool(o["4"][1] >= 0.95 and max(o["nen4"]) <= 0.03); o["GK"] = bool(all(o[k][1] >= 0.95 for k in GK[lg])); R.append(o); J[f"{lg}|{tag}"] = o
        ok = [o for o in R if o["G4"] and o["GK"]]; ch = max(ok, key=lambda o: (o["10P4"][0], o["7b"][0])) if ok else None
        L += [f"## {lg} ({len(ir)} tệp thật) — {len(ok)} / {len(R)} biến thể qua G4 ∧ GK; **chọn theo luật: {ch['ten'] if ch else 'KHÔNG CÓ'}**", "",
              "| biến thể | Req 4 TB · P | theo nền (%) | tệp thật | 7a | 7b | Req 10 P4 | Req 11 P4 | G4 | GK |", "|---|---|---|---|---|---|---|---|---|---|"]
        for o in sorted(R, key=lambda o: (-o["4"][1], -o["10P4"][0])):
            f = lambda k: f"{o[k][0]:.4f} · {o[k][1]:.2f}"  # noqa: E731
            L.append(f"| {'**' + o['ten'] + '**' if ch is o else o['ten']} | {100 * o['4'][0]:.2f} % · {o['4'][1]:.3f} | {' / '.join('%.2f' % (100 * v) for v in o['nen4'])} | "
                     f"{' / '.join(map(str, o['that']))} | {f('7a')} | {f('7b')} | {f('10P4')} | {f('11P4')} | {'✓' if o['G4'] else '✗'} | {'✓' if o['GK'] else '✗'} |")
        L.append("")
    s = "\n".join(L); print(s); open(a.md, "w", encoding="utf-8").write(s + "\n"); json.dump(J, open(a.md.replace(".md", ".json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["dung", "rec", "cham", "bang"]); ap.add_argument("--lg", default="vi"); ap.add_argument("--s", nargs="+", default=list(S3))
    ap.add_argument("--B", type=int, default=500); ap.add_argument("--md", default=os.path.join(KHO, f"experts/P4/n1210/chac/out/chac{V}.md"))
    a = ap.parse_args(); {"dung": dung, "rec": rec, "cham": cham, "bang": bang}[a.cmd](a)
