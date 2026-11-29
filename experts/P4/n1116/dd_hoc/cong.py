# -*- coding: utf-8 -*-
"""dd_hoc: CONG (dat truoc khi xem so, lanes/P4/moi_1116/BAO_dd_hoc.md §1). Doc bang tc.py (thuoc cuoi) + bang bo thuc te, so ban MOI voi ban DOI CHUNG.
  python cong.py --tc <md tc> --moi DD --ref FTBE --tt <md thuc te moi> --tt_moi DD --tt_ref_md experts/P4/dem/N1116_THUC_TE.md --tt_ref FTBE --ra <txt>
Dong cuoi tep ra: 'KET QUA: QUA' hoac 'KET QUA: TRUOT'."""
from __future__ import annotations

import argparse
import re

COT = ["vi thay", "vi chen", "vi xoa", "vi vu oan", "en thay", "en chen", "en xoa", "en vu oan"]
NGOAI = ("p4_that_ngoai_",)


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


def main() -> None:
    ap = argparse.ArgumentParser()
    for k in ("tc", "moi", "ref", "tt", "tt_moi", "tt_ref_md", "tt_ref", "ra"):
        ap.add_argument("--" + k, required=k not in ("tt", "tt_moi", "tt_ref_md", "tt_ref"))
    a = ap.parse_args(); out, ok = [], True
    m, r = tc_hang(a.tc, a.moi), tc_hang(a.tc, a.ref)
    for k, nguong in (("7b vi", -0.01), ("7b en", -0.01), ("7a vi", -0.005)):
        d = m[k] - r[k]; q = d >= nguong - 1e-9; ok &= q
        out.append(f"(i) {k}: {a.moi} {m[k]:.4f} vs {a.ref} {r[k]:.4f} (Δ {d:+.4f}, can >= {nguong}) -> {'QUA' if q else 'TRUOT'}")
    q = m["vg vi"] <= r["vg vi"] + 1; ok &= q
    out.append(f"(i) vu oan ghep vi: {m['vg vi']:.0f} vs {r['vg vi']:.0f} (can <= +1) -> {'QUA' if q else 'TRUOT'}")
    if a.tt:
        M, Rf = tt_bang(a.tt, a.tt_moi), tt_bang(a.tt_ref_md, a.tt_ref)
        tdv = M.get("p4_tepdai_dev_vi", {}).get("vi xoa"); tdr = Rf["p4_tepdai_dev_vi"]["vi xoa"]
        q = tdv is not None and tdv[0] / tdv[1] - tdr[0] / tdr[1] >= 0.10 - 1e-9; ok &= q
        out.append(f"(ii-a) tep dai vi xoa: {tdv} vs {tdr} (can >= +10 diem %) -> {'QUA' if q else 'TRUOT'}")
        vm =sum((M[b][k] or (0, 0))[0] for b in M if b.startswith(NGOAI) for k in ("vi vu oan", "en vu oan"))
        vr = sum((Rf[b][k] or (0, 0))[0] for b in Rf if b.startswith(NGOAI) and b in M for k in ("vi vu oan", "en vu oan"))
        q = vm <= vr; ok &= q
        out.append(f"(ii-c) vu oan tep that ngoai (tong p4_that_ngoai_*): {vm} vs {vr} (can khong tang) -> {'QUA' if q else 'TRUOT'}")
        thieu = [b for b in Rf if b not in M]
        if thieu:
            ok = False; out.append(f"(ii) THIEU bo trong bang moi: {thieu} -> TRUOT")
        for b in M:
            if b not in Rf:
                continue
            for k in COT:
                x, y = M[b][k], Rf[b][k]
                if not x or not y or x[1] != y[1]:
                    if (x is None) != (y is None) or (x and y and x[1] != y[1]):
                        out.append(f"   canh bao: {b} {k} n khac nhau {x} vs {y}")
                    continue
                d = (x[0] - y[0]) / x[1]; xau = d > 0.02 if "vu oan" in k else d < -0.02
                if xau:
                    mot = abs(x[0] - y[0]) == 1 and x[1] < 50
                    out.append(f"(ii-b) {b} {k}: {x[0]}/{x[1]} vs {y[0]}/{y[1]} ({d * 100:+.1f} diem %)" + (" — chi 1 tep, n < 50: GHI, khong truot" if mot else " -> TRUOT"))
                    ok &= mot
    out.append(f"KET QUA: {'QUA' if ok else 'TRUOT'}")
    open(a.ra, "w", encoding="utf-8").write("\n".join(out) + "\n"); print("\n".join(out))


if __name__ == "__main__":
    main()
