# -*- coding: utf-8 -*-
"""sua_nguoi: CONG (dat TRUOC khi xem so, lanes/P4/moi_1116/BAO_sua_nguoi.md §3). Ban sao co sua cua dd_hoc/cong.py (doc bang tc.py + bang thuc_te).
  python cong_ng.py --tc <md tc> --moi NG --ref FTBE [--tt <md thuc te moi> --tt_moi NG --tt_ref_md experts/P4/dem/N1116_THUC_TE.md --tt_ref FTBE] --ra <txt>
Dong cuoi: 'KET QUA: QUA' | 'KET QUA: TRUOT'."""
from __future__ import annotations

import argparse
import re

COT = ["vi thay", "vi chen", "vi xoa", "vi vu oan", "en thay", "en chen", "en xoa", "en vu oan"]
SUA_TAY = ("p4_suatay_claude", "p4_suatay_mophong", "p4_xoakhop_mophong", "p4_catlang_B")
KHAC = ("p4_tepdai_dev_vi", "p4_tepdai_dev_en", "p4_vangtruoc")


def tc_hang(md, ban):
    for ln in open(md, encoding="utf-8"):
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c) > 10 and c[0] == "cuoi" and c[1] == ban:
            return {"7a vi": float(c[2]), "7b vi": float(c[3]), "vg vi": float(c[6]), "7b en": float(c[8])}
    raise SystemExit(f"khong thay ban {ban} trong {md}")


def tt_bang(md, ban):
    R = {}
    for ln in open(md, encoding="utf-8"):
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c) >= 11 and c[1] == ban and c[2].isdigit():
            R[c[0]] = {k: (tuple(map(int, re.match(r"(\d+)/(\d+)", v).groups())) if re.match(r"\d+/\d+", v) else None) for k, v in zip(COT, c[3:11])}
    return R


def pct(x):
    return 100.0 * x[0] / x[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    for k in ("tc", "moi", "ref", "tt", "tt_moi", "tt_ref_md", "tt_ref", "ra"):
        ap.add_argument("--" + k, required=k not in ("tt", "tt_moi", "tt_ref_md", "tt_ref"))
    a = ap.parse_args(); out, ok = [], True
    m, r = tc_hang(a.tc, a.moi), tc_hang(a.tc, a.ref)
    for k, ng in (("7a vi", -0.005), ("7b vi", -0.01), ("7b en", -0.01)):
        d = m[k] - r[k]; q = d >= ng - 1e-9; ok &= q
        out.append(f"(i) {k}: {a.moi} {m[k]:.4f} vs {a.ref} {r[k]:.4f} (Δ {d:+.4f}, can >= {ng}) -> {'QUA' if q else 'TRUOT'}")
    q = m["vg vi"] <= r["vg vi"] + 1; ok &= q
    out.append(f"(i) vu oan ghep vi: {m['vg vi']:.0f} vs {r['vg vi']:.0f} (can <= +1) -> {'QUA' if q else 'TRUOT'}")
    if a.tt:
        M, Rf = tt_bang(a.tt, a.tt_moi), tt_bang(a.tt_ref_md, a.tt_ref)
        thieu = [b for b in SUA_TAY + KHAC if b in Rf and b not in M]
        if thieu:
            ok = False; out.append(f"(ii) THIEU bo trong bang moi: {thieu} -> TRUOT")
        # (ii-a) chinh: p4_suatay_claude, TB 3 loai, +5 diem % o vi HOAC en
        lai = []
        for lg in ("vi", "en"):
            x = [M["p4_suatay_claude"][f"{lg} {o}"] for o in ("thay", "chen", "xoa")]; y = [Rf["p4_suatay_claude"][f"{lg} {o}"] for o in ("thay", "chen", "xoa")]
            d = sum(map(pct, x)) / 3 - sum(map(pct, y)) / 3; lai.append(d)
            out.append(f"(ii-a) suatay_claude {lg} TB thay/chen/xoa: {sum(map(pct, x)) / 3:.1f} vs {sum(map(pct, y)) / 3:.1f} % (Δ {d:+.1f} diem %)")
        q = max(lai) >= 5.0 - 1e-9; ok &= q
        out.append(f"(ii-a) can >= +5 diem % o vi hoac en -> {'QUA' if q else 'TRUOT'}")
        # (ii-b) khong loai nao tut > 2 diem %: moi (ngon ngu, thao tac), GOP 4 bo sua tay
        for lg in ("vi", "en"):
            for o in ("thay", "chen", "xoa"):
                k = f"{lg} {o}"; xs = [M[b][k] for b in SUA_TAY if b in M and M[b][k]]; ys = [Rf[b][k] for b in SUA_TAY if b in Rf and Rf[b][k]]
                if not xs:
                    continue
                X, Y = (sum(t[0] for t in xs), sum(t[1] for t in xs)), (sum(t[0] for t in ys), sum(t[1] for t in ys))
                d = pct(X) - pct(Y); q = d >= -2.0 - 1e-9; ok &= q
                out.append(f"(ii-b) gop 4 bo sua tay {k}: {X[0]}/{X[1]} vs {Y[0]}/{Y[1]} (Δ {d:+.1f} diem %, can >= -2) -> {'QUA' if q else 'TRUOT'}")
        # (ii-c) vu oan tep that ngoai khong tang; tep dai / vang truoc khong tut > 2 diem % (1 tep voi n < 50: ghi, khong truot)
        vm = sum((M[b][k] or (0, 0))[0] for b in M if b.startswith("p4_that_ngoai_") for k in ("vi vu oan", "en vu oan"))
        vr = sum((Rf[b][k] or (0, 0))[0] for b in Rf if b.startswith("p4_that_ngoai_") and b in M for k in ("vi vu oan", "en vu oan"))
        q = vm <= vr; ok &= q
        out.append(f"(ii-c) vu oan p4_that_ngoai_* tong: {vm} vs {vr} (can khong tang) -> {'QUA' if q else 'TRUOT'}")
        for b in KHAC + SUA_TAY:
            if b not in M or b not in Rf:
                continue
            for k in COT:
                x, y = M[b][k], Rf[b][k]
                if not x or not y or x[1] != y[1]:
                    continue
                d = (x[0] - y[0]) / x[1]; xau = d > 0.02 if "vu oan" in k else (d < -0.02 and b in KHAC)
                if xau:
                    mot = abs(x[0] - y[0]) == 1 and x[1] < 50
                    out.append(f"(ii-c) {b} {k}: {x[0]}/{x[1]} vs {y[0]}/{y[1]} ({d * 100:+.1f} diem %)" + (" — 1 tep, n < 50: GHI, khong truot" if mot else " -> TRUOT"))
                    ok &= mot
    out.append(f"KET QUA: {'QUA' if ok else 'TRUOT'}")
    open(a.ra, "w", encoding="utf-8").write("\n".join(out) + "\n"); print("\n".join(out))


if __name__ == "__main__":
    main()
