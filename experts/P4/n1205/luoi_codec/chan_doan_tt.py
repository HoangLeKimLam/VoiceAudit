# -*- coding: utf-8 -*-
"""05/12 toi (reopen dieu kien 1 cua #474): CHI DOC — tep THAT vi cua mot bo thuc te bi MULCQG bao THEM so nen (cung harness luoi_tt.chay:
bao_kv FBG_FTBE, ft8_tt, tau vi bo VSS, nen vft4v). Moi tep: dong 03 moi (thoi diem), ung vien H6 duoc cong luoi (d, z tung gia thuyet codec, Z0, add),
cot xoa nen / sau cong, nguong xoa nen / sau cong. KHONG viet luat / nguong tu day (khong hoc tu tap danh gia).
  python chan_doan_tt.py --bo p4_catlang_B [--nat_nen h6w6b2m3_vft4v --nat_luoi h6w6b2m3mulcqg_vft4v]"""
from __future__ import annotations

import argparse
import collections
import os
import sys

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
os.environ.update(FT8_K="6", FT8_DOAN="6", FT8_TAM="0.75", FT8_ONLINE="1", FT8_HOP="2", FT_CD=f"{KHO}/experts/P4/cache/n1118_vong/ft8", FT_TAG="_w6b2m3",
                  HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="")
sys.path.insert(0, os.path.join(KHO, "experts/P4/n1205/luoi_codec"))
import numpy as np  # noqa: E402
import luoi_tt as LT  # noqa: E402  (dat sys.path harness)


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--bo", default="p4_catlang_B"); ap.add_argument("--nat_nen", default="h6w6b2m3_vft4v")
    ap.add_argument("--nat_luoi", default="h6w6b2m3mulcqg_vft4v"); a = ap.parse_args()
    import bao_kv as B
    import ft8_tt
    import tt
    from experts.P4 import common as C
    B.FT = ft8_tt; goc = B.tt.oof
    CB, _, _, Z = LT.z0(); G, R, tb = LT.nap(a.bo), tt.gop_bo(a.bo), tt.tep_bo(a.bo)
    that = sorted(i for i, v in tb.items() if str(v[1].get("lang", ""))[:2] == "vi" and v[3].startswith("nguyen_ban"))
    if not that:
        that = sorted(i for i, v in tb.items() if str(v[1].get("lang", ""))[:2] == "vi" and not [e for e in v[1].get("edits", []) if str(e.get("level2", "")).startswith("03")])

    def chay(nat):
        B.nat.cache_clear(); B.muc_nat.cache_clear(); B.tt.oof = lambda n_: goc(nat if n_ == "h6ftbe_vft4v" else n_)
        return B.muc_nat("FBG_FTBE")[0], B.bo_diem("FBG_FTBE", a.bo)
    th0, P0 = chay(a.nat_nen); th1, P1 = chay(a.nat_luoi)
    print(f"Z0 theo fold: {Z}\nnguong vi (ghep, xoa) nen / luoi: " + "; ".join(f"f{f} {th0[('vi', f)][0]:.4f}/{th0[('vi', f)][1]:.4f} -> {th1[('vi', f)][0]:.4f}/{th1[('vi', f)][1]:.4f}" for f in range(5)))
    print(f"tep vi THAT trong bo: {len(that)} (fold 0: {sum(tb[i][2] == 0 for i in that)})")
    nn = collections.Counter(); hs = [f"{r}/{N}" for r, N in __import__('luoi_gpu').H]
    for i in that:
        if i not in P1:
            continue
        f = tb[i][2]; dur = len(P1[i]) * LT.DT; c0 = P1[i][:, 1].copy(); n = collections.Counter(); log = []
        c = c0.copy(); T = len(c)
        if i in G and R[i].get("h6") is not None:
            pg, tg = P1[i][:, 0], th1[("vi", f)][0]
            for t in sorted(set(int(x) for x in R[i]["h6"]["D"])):                  # = LT.tang, ghi chi tiet tung ung vien
                lo, hi = max(t - 2, 0), min(t + 3, T)
                if lo >= hi:
                    continue
                d = lo + int(np.argmax(c0[lo:hi])); zs = [CB.zloc([r], d * LT.DT - 0.5, d * LT.DT + 0.5) for r in G[i]]; add = max(0.0, max(zs) - Z[f])
                bg = pg[max(d - 25, 0): d + 26].max() >= tg
                if not bg:
                    truoc = c[d]; ok = CB.cong(c0, c, d, add, LT.lg)
                    if ok:
                        log.append((d * LT.DT, zs, add, float(c0[d]), float(c[d])))
                n["ung"] += 1; n["bo_ghep"] += bg
        P1[i][:, 1] = c
        r0 = C.D.decode_file(P0[i], th0[("vi", f)], dur); r1 = C.D.decode_file(P1[i], th1[("vi", f)], dur)
        nn["bao_nen"] += bool(r0); nn["bao_luoi"] += bool(r1)
        print(f"  {i}: f{f} {tb[i][1].get('source')} rut_tai {tb[i][1].get('rut_tai')} ung {n['ung']} bo_ghep {n['bo_ghep']} cong {[(round(x[0], 2), round(max(x[1]), 1), round(x[3], 3), round(x[4], 3)) for x in log]} "
              f"nguong xoa {th1[('vi', f)][1]:.4f} bao nen/luoi {bool(r0)}/{bool(r1)}")
        if bool(r1) and not r0:
            nn["them"] += 1
            print(f"\n### {i} (fold {f}, {dur:.1f} s, nguon {tb[i][1].get('source')}, {tb[i][1].get('speaker', '')}) — ung {n['ung']}, bo_ghep {n['bo_ghep']}, cong {len(log)}")
            print(f"  max cot xoa nen {c0.max():.4f} (nguong xoa nen {th0[('vi', f)][1]:.4f}); sau cong max {c.max():.4f} (nguong sau cong {th1[('vi', f)][1]:.4f})")
            for x in r1:
                print(f"  dong moi: {x['start']:.2f}-{x['end']:.2f} s via {x['via']} margin {x['margin']:.4f}")
            for t_, zs, add, p0, p1 in log:
                print(f"  cong t {t_:.2f} s: z {' / '.join(f'{h} {z:.2f}' for h, z in zip(hs, zs))}; add {add:.2f}; cot xoa {p0:.4f} -> {p1:.4f}")
        elif not r1 and r0:
            nn["bot"] += 1
    print(f"\ntong: {dict(nn)}")


if __name__ == "__main__":
    main()
