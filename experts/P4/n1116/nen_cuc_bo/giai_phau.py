# -*- coding: utf-8 -*-
"""nen_cuc_bo — giai phau cot xoa tren tep dai (CPU, chi doc diem day da co cua thuc_te; khong hoc, khong chon tham so).
  python experts/P4/n1116/nen_cuc_bo/giai_phau.py --bo p4_tepdai_dev_vi --ban FTBE TR3 [--nat]
Moi moi xoa: max ±0,5 s (cot xoa ban va nen verify cot 3), tau (bao.muc_nat), trung vi / p99 / max ngoai ±2 s cua CHINH tep, hang cua dinh moi trong tep.
--nat: cung thong ke tren natvi goc (OOF) de so thang diem tep ngan."""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1116", "thuc_te")); sys.path.insert(0, KHO)
import bao as B  # noqa: E402
import tt  # noqa: E402
from experts.P4 import common as C  # noqa: E402

DT = C.DT


def thong_ke(c: np.ndarray, j: float, w: float = 0.5, ngoai: float = 2.0) -> dict:
    T = len(c); a, b = max(0, int((j - w) / DT)), min(T, int((j + w) / DT) + 1); m = float(c[a:b].max()) if b > a else np.nan
    o = np.ones(T, bool); o[max(0, int((j - ngoai) / DT)):min(T, int((j + ngoai) / DT) + 1)] = False; n = c[o]
    pk = C.peaks(c, k=10 ** 6, floor=0.02); hp = c[pk]
    return {"m": m, "med": float(np.median(c)), "p99": float(np.percentile(c, 99)), "mx_ngoai": float(n.max()) if len(n) else np.nan,
            "hang": int((hp > m).sum()) + 1, "n_dinh": len(pk), "dur": T * DT}


def bang(rows: list, tau_of) -> list:
    L = ["| id | dur s | joint s | tau | max±0,5 | nen v (cot 3) ±0,5 | trung vi tep | p99 tep | max ngoai ±2 s | hang dinh / so dinh ≥0,02 |", "|---" * 10 + "|"]
    for r in sorted(rows, key=lambda r: -r["m"]):
        L.append(f"| {r['id'][-28:]} | {r['dur']:.0f} | {r['j']:.1f} | {tau_of(r):.3f} | {r['m']:.3f} | {r.get('mv', np.nan):.3f} | {r['med']:.4f} | {r['p99']:.3f} | "
                 f"{r['mx_ngoai']:.3f} | {r['hang']} / {r['n_dinh']} |")
    return L


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--bo", default="p4_tepdai_dev_vi"); ap.add_argument("--ban", nargs="+", default=["FTBE"])
    ap.add_argument("--nat", action="store_true"); ap.add_argument("--md", default="")
    a = ap.parse_args(); tb = tt.tep_bo(a.bo); R = tt.gop_bo(a.bo); out = []
    for ban in a.ban:
        th, base = B.muc_nat(ban); Bd = B.bo_diem(ban, a.bo)
        rows, that = [], []
        for i, P in Bd.items():
            meta, f, kind = tb[i][1], tb[i][2], tb[i][3]; lg = str(meta.get("lang", ""))[:2]; c = np.asarray(P, np.float32)[:, 1]
            tau = th[(lg, f)][1]
            if kind.startswith("xoa"):
                for j in C.joints2(meta)[1]:
                    s = thong_ke(c, j); s.update(id=i, j=j, tau=tau, lg=lg)
                    s["mv"] = thong_ke(np.asarray(R[i]["P"], np.float32)[:, 3], j)["m"]; rows.append(s)
            elif kind.startswith("nguyen"):
                pk = C.peaks(c, k=5, floor=0.02)
                that.append({"id": i, "tau": tau, "max": float(c.max()), "dur": len(c) * DT, "top": [(round(float(c[t]), 3), round(t * DT, 1)) for t in pk],
                             "n_vuot": int((c[pk] >= tau).sum()) if len(pk) else 0, "med": float(np.median(c)), "p99": float(np.percentile(c, 99))})
        m = np.array([r["m"] for r in rows]); tau = np.array([r["tau"] for r in rows]); mn = np.array([r["mx_ngoai"] for r in rows])
        out += [f"## {a.bo} · {ban} · cot xoa (tau xoa theo fold: {sorted({round(v[1], 3) for k, v in th.items() if k[0] == 'vi'})})", "",
                f"- {len(rows)} moi xoa: max±0,5 ≥ tau {int((m >= tau).sum())}; ≥ 0,9 {int((m >= .9).sum())}; ≥ 0,5 {int((m >= .5).sum())}; ≥ 0,3 {int((m >= .3).sum())}; "
                f"< 0,02 {int((m < .02).sum())}; trung vi {np.median(m):.3f}",
                f"- moi > max ngoai ±2 s cua chinh tep (dinh cao nhat tep): {int((m > mn).sum())}/{len(rows)}; hang trung vi {np.median([r['hang'] for r in rows]):.0f} "
                f"tren {np.median([r['n_dinh'] for r in rows]):.0f} dinh",
                f"- tep that dai: {len(that)}; max trung vi {np.median([t['max'] for t in that]):.3f}, p90 {np.percentile([t['max'] for t in that], 90):.3f}, "
                f"tep co dinh ≥ tau {sum(t['n_vuot'] > 0 for t in that)}; trung vi tep {np.median([t['med'] for t in that]):.4f}", ""]
        out += bang(rows, lambda r: r["tau"]) + ["", "Tep that dai: top-5 dinh (diem, giay)", ""]
        out += [f"- {t['id'][-26:]} dur {t['dur']:.0f} s max {t['max']:.3f} med {t['med']:.4f} p99 {t['p99']:.3f}: {t['top']}" for t in sorted(that, key=lambda t: -t["max"])[:15]]
        out.append("")
        if a.nat:
            S_ = B.nat(ban); items = C.items_nat(); nm, nmed, nmx = [], [], []
            for i, it in items.items():
                if i not in S_ or it["set"] not in C.NAT or it["cfg"] != "goc" or it["meta"].get("lang") != "vi":
                    continue
                c = np.asarray(S_[i], np.float32)[:, 1]
                if it["kind"].startswith("xoa"):
                    for j in C.joints2(it["meta"])[1]:
                        s = thong_ke(c, j); nm.append(s["m"]); nmx.append(s["mx_ngoai"]); nmed.append(s["med"])
            nm, nmx = np.array(nm), np.array(nmx)
            out += [f"natvi goc {ban} (OOF, tep ngan): {len(nm)} moi xoa; max±0,5 trung vi {np.median(nm):.3f}; ≥0,9 {np.mean(nm >= .9):.1%}; ≥0,5 {np.mean(nm >= .5):.1%}; "
                    f"<0,02 {np.mean(nm < .02):.1%}; moi > max ngoai ±2 s {np.mean(nm > nmx):.1%}; trung vi tep {np.median(nmed):.4f}", ""]
    s = "\n".join(out); print(s)
    if a.md:
        open(a.md, "w", encoding="utf-8").write(s + "\n")


if __name__ == "__main__":
    main()
