# -*- coding: utf-8 -*-
"""C2 sau khi hoc (lanes/P4/moi_1116/BAO_C2.md): W6B2M3K = TB logit 4 LoRA (_w6b2, _w6b2_s1, _w6b2_s2, _w6b2k).
  gop_oof            : oof_ft{4 tag}.npy -> oof_ft_w6b2m3k.npy
  gop_day --bo ..    : day_ft{4 tag}_<bo>.pkl -> day_ft_w6b2m3k_<bo>.pkl
  tt --md M --bo ..  : (env FT_CD=.../ft8 FT_TAG=_w6b2m3k) harness bao_kv, OOF natvi h6w6b2m3k_vft4v -> tt_rows_w6b2m3k.json
  cong_nat --md M    : muc 1-3 ; cong_tt --md M : muc 4-7"""
import argparse, json, os, pickle, sys
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, KHO)
P4 = os.path.join(KHO, "experts", "P4"); FT8 = os.path.join(P4, "cache", "n1118_vong", "ft8"); TT = os.path.join(P4, "cache", "n1116_thuc_te", "ft")
TAGS = ("_w6b2", "_w6b2_s1", "_w6b2_s2", "_w6b2k"); RA = "_w6b2m3k"; SEEDS = ("vft4v", "vft4vs1", "vft4vs2"); CD = os.path.join(P4, "cache", "n1122_c2")


def gop_oof(a):
    X = [np.load(os.path.join(FT8, f"oof_ft{t}.npy")) for t in TAGS]; n = min(len(x) for x in X); M = np.nanmean(np.stack([x[:n] for x in X]), 0)
    ok = ~np.isnan(X[0][:n]) & ~np.isnan(X[3][:n]); r = np.corrcoef(X[0][:n][ok], X[3][:n][ok])[0, 1]
    p = os.path.join(FT8, f"oof_ft{RA}.npy"); np.save(p + ".tmp.npy", M); os.replace(p + ".tmp.npy", p)
    print(f"gop_oof: {n} hang, NaN {int(np.isnan(M).sum())}; tuong quan logit _w6b2 vs _w6b2k {r:.3f} -> {p}")


def gop_day(a):
    for b in a.bo:
        D = [pickle.load(open(os.path.join(TT, f"day_ft{t}_{b}.pkl"), "rb")) for t in TAGS]; ids = set(D[0]).intersection(*D[1:]); out = {}
        for i in ids:
            v = [np.asarray(d[i], np.float32) for d in D]; m = min(len(x) for x in v); out[i] = np.mean([x[:m] for x in v], 0).astype(np.float16)
        p = os.path.join(TT, f"day_ft{RA}_{b}.pkl"); pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
        print(f"gop_day {b}: {len(out)} tep (thieu so voi seed 0: {len(D[0]) - len(out)})", flush=True)


def tt(a):
    for p in ("experts/P4/n1116/thuc_te", "experts/P4/n1116/nen_cuc_bo", "experts/P4/n1116/vong_1118", "experts/P4/n1116/ghep_en", "experts/P4/n1116/ket_hop", "experts/P4/h6i8_v1"):
        sys.path.insert(0, os.path.join(KHO, p))
    assert os.environ.get("FT_TAG") == RA
    import bao_kv as B
    import ft8_tt
    B.FT = ft8_tt; goc = B.tt.oof; B.tt.oof = lambda n: goc("h6w6b2m3k_vft4v" if n == "h6ftbe_vft4v" else n)
    import v18
    v18.tt_bang(argparse.Namespace(md=a.md, ban=["FBGE_FTBE"], bo=a.bo, tag="_w6b2m3k", cong=[]))


def ghi(md, tieu, ok, ten):
    qua = all(o for _, o, _ in ok)
    L = ["", f"**{tieu}**", ""] + [f"- {k}: {v} {'✅' if o else '❌'}" for k, o, v in ok] + ["", f"⇒ **{ten}: {'QUA' if qua else 'TRƯỢT'}**", ""]
    open(md, "a", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L)); os.makedirs(CD, exist_ok=True)
    open(os.path.join(CD, ("QUA_" if qua else "TRUOT_") + ten.split()[-1].upper()), "w").write("")


def cong_nat(a):
    TC = os.path.join(P4, "cache", "n1113_thuoc_cuoi")
    R = lambda nm: {s: json.load(open(os.path.join(TC, f"cuoi_gt_p4_{nm}_{s}_ns005.json"))) for s in SEEDS}  # noqa: E731
    r0, r1 = R("w6b2m3"), R("w6b2m3k")
    d = lambda lg, k: float(np.mean([r1[s][lg][k] - r0[s][lg][k] for s in SEEDS]))  # noqa: E731
    c = lambda lg, k: float(sum(r1[s][lg][k] - r0[s][lg][k] for s in SEEDS))  # noqa: E731
    ok = [("1. 7b vi, en ≥ −0,01; 10x ≥ −0,02", all(d(lg, "7b") >= -0.01 and d(lg, "10x") >= -0.02 for lg in ("vi", "en")),
           "; ".join(f"{lg} 7b {d(lg, '7b'):+.4f} ({' / '.join(f'{r1[s][lg]['7b'] - r0[s][lg]['7b']:+.3f}' for s in SEEDS)}) 10x {d(lg, '10x'):+.4f}" for lg in ("vi", "en"))),
          ("2. 7a / 10g / 11g vi, en ≥ −0,005", all(d(lg, k) >= -0.005 for lg in ("vi", "en") for k in ("7a", "10g", "11g")),
           "; ".join(f"{lg} " + " / ".join(f"{d(lg, k):+.4f}" for k in ("7a", "10g", "11g")) for lg in ("vi", "en"))),
          ("3. vu oan (vg + v03, tổng 3 nền) ≤ +1 mỗi ngôn ngữ; Req 4 en không tăng", all(c(lg, "vg") + c(lg, "v03") <= 1 for lg in ("vi", "en")) and d("en", "4") <= 0,
           "; ".join(f"{lg} {c(lg, 'vg') + c(lg, 'v03'):+.0f}" for lg in ("vi", "en")) + f"; Req 4 en {d('en', '4'):+.4f}")]
    ghi(a.md, "Cổng natvi C2 (đặt trước, BAO_C2.md): W6B2M3K − W6B2M3", ok, "C2 nat")


def cong_tt(a):
    VC = os.path.join(P4, "cache", "n1118_vong"); O_ = ["vi thay", "vi chen", "vi xoa", "vi vu oan", "en thay", "en chen", "en xoa", "en vu oan"]
    R0 = json.load(open(os.path.join(VC, "tt_rows_w6b2m3.json"))); R1 = json.load(open(os.path.join(VC, "tt_rows_w6b2m3k.json")))
    keys = [k for k in R0 if k.endswith("|FBGE_FTBE") and k in R1]
    cell = lambda k, j: ((R1[k][j], R0[k][j]) if (R0[k][j] and R1[k][j] and R0[k][j][1]) else None)  # noqa: E731
    KENH = [k for k in keys if k.startswith("p4_dieukien_kenh:") and not k.startswith("p4_dieukien_kenh:goc")]; DL = ["p4_tachkenh|FBGE_FTBE", "p4_vangtruoc|FBGE_FTBE"]

    def tong(ks, j):
        cs = [cell(k, j) for k in ks]; cs = [x for x in cs if x]
        return sum(x[1][0] for x in cs), sum(x[0][0] for x in cs), sum(x[1][1] for x in cs)
    g = {lg: tong(KENH + DL, j) for lg, j in (("vi", 2), ("en", 6))}; dl = {lg: tong(DL, j) for lg, j in (("vi", 2), ("en", 6))}
    a0, a1 = sum(v[0] for v in g.values()), sum(v[1] for v in g.values())
    vu = {lg: tong(keys, j) for lg, j in (("vi", 3), ("en", 7))}
    tut = [f"{k.split('|')[0]} {nm}: {cell(k, j)[1][0]}/{cell(k, j)[1][1]} → {cell(k, j)[0][0]}/{cell(k, j)[0][1]}" for k in keys for j, nm in enumerate(O_)
           if cell(k, j) and "vu oan" not in nm and cell(k, j)[0][0] / cell(k, j)[0][1] - cell(k, j)[1][0] / cell(k, j)[1][1] < -0.02 and cell(k, j)[0][0] - cell(k, j)[1][0] < -1]
    cl, ic = cell("p4_catlang_B|FBGE_FTBE", 7), cell("p4_that_ngoai_icsi|FBGE_FTBE", 7)
    ok = [("4. bắt xoá gộp qua kênh / phòng (5 kênh + vangtruoc + tachkenh), vi + en: tăng ≥ 10 % tương đối, không ngôn ngữ nào giảm",
           a1 >= 1.10 * a0 and all(v[1] >= v[0] for v in g.values()), "; ".join(f"{lg} {v[0]}/{v[2]} → {v[1]}/{v[2]}" for lg, v in g.items()) + f"; gộp {a0} → {a1} ({a1 / max(a0, 1) - 1:+.1%})"),
          ("5. phần độc lập (tachkenh + vangtruoc), vi + en: không giảm", sum(v[1] for v in dl.values()) >= sum(v[0] for v in dl.values()),
           "; ".join(f"{lg} {v[0]}/{v[2]} → {v[1]}/{v[2]}" for lg, v in dl.items())),
          ("6. không ô bắt nào tụt > 2 điểm % và > 1 tệp", not tut, f"{len(tut)} ô" + "".join(f"\n  - {x}" for x in tut)),
          ("7. vu oan gộp mỗi ngôn ngữ tăng ≤ 1 điểm % và ≤ 3 %; catlang_B en ≤ 3/23; ICSI en ≤ 5/100",
           all(v[1] / v[2] - v[0] / v[2] <= 0.01 and v[1] / v[2] <= 0.03 for v in vu.values()) and bool(cl and ic and cl[0][0] <= 3 and ic[0][0] <= 5),
           "; ".join(f"{lg} {v[0]}/{v[2]} → {v[1]}/{v[2]}" for lg, v in vu.items()) + (f"; catlang_B {cl[1][0]} → {cl[0][0]}/{cl[0][1]}; ICSI {ic[1][0]} → {ic[0][0]}/{ic[0][1]}" if cl and ic else "; thiếu ô"))]
    L = ["", "Ô kênh (xoá, ứng viên → W6B2M3K; ×gốc tính trên ô `goc` của chính bản đó):", "", "| kênh | vi xoá | en xoá |", "|---|---|---|"]
    gk = "p4_dieukien_kenh:goc|FBGE_FTBE"
    for k in [gk] + KENH + DL:
        c = []
        for j in (2, 6):
            x = cell(k, j); b0 = cell(gk, j)
            if not x:
                c.append("-"); continue
            xs = f"{x[1][0]}/{x[1][1]} → {x[0][0]}/{x[0][1]}"
            if k in KENH and b0 and b0[1][0] and b0[0][0]:
                xs += f" (×{x[1][0] / b0[1][0]:.2f} → ×{x[0][0] / b0[0][0]:.2f})"
            c.append(xs)
        L.append(f"| {k.split('|')[0]} | " + " | ".join(c) + " |")
    open(a.md, "a", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
    ghi(a.md, "Cổng thực tế C2 (đặt trước, BAO_C2.md): W6B2M3K − ứng viên W6B2M3 (nền vft4v, bao_kv, τ vi bỏ VSS)", ok, "C2 tt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["gop_oof", "gop_day", "tt", "cong_nat", "cong_tt"]); ap.add_argument("--md"); ap.add_argument("--bo", nargs="+", default=[])
    a = ap.parse_args(); {"gop_oof": gop_oof, "gop_day": gop_day, "tt": tt, "cong_nat": cong_nat, "cong_tt": cong_tt}[a.cmd](a)
