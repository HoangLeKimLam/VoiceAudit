# -*- coding: utf-8 -*-
"""m08_kenh: bang T4.5 do lai tren m08_dieukien2 cho cac ban verify (mac dinh vft4v / vft4vs1 / vft4vs2), cach cham nhu do_dieu_kien
(nguong q 0,5 % tu tep that natvi / naten goc fold khac, cham_tep), GOP 3 seed (tong bat dk / tong bat goc) + KTC 95 % bootstrap ghep doi
theo nguon (2000 lan) + P(x >= 0,6). Nhom gop them: on10bc = on10b + on10c (hai lan rut on). So sanh ghep doi tren cung nguon:
on10 MUSAN-60 (da hoc) vs on10b/c (on moi): nguon cu dung p4_dieukien on10, nguon moi dung on10 trong m08_dieukien2.
Luat kich y 2 (dat truoc): on10bc gop 3 seed co BAT KY o nao (vi / en x thay / chen / xoa) < 0,60 -> ghi <cache>/kich_y2.txt, rc 0.
  python experts/P4/n1111/m08_kenh/tong.py [--ban vft4v vft4vs1 vft4vs2] [--out experts/P4/dem/N1111_M08_KENH.md]"""
from __future__ import annotations

import argparse
import collections
import json
import os
import pickle
import sys

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
from experts.P4 import common as C  # noqa: E402
from experts.P4.do_dieu_kien import cham_tep, nguong, op_of  # noqa: E402

BO = "m08_dieukien2"
CACHE = os.path.join(KHO, "experts", "P4", "cache", "n1111_m08_kenh")
NHOM = {"on10bc": ("on10b", "on10c")}
OPS = ("thay", "chen", "xoa")


def cof(r: dict) -> str:
    return r["id"][:-len(r["src"]) - 1].split("_", 1)[1]


def thu(bans: list) -> tuple[dict, dict]:
    """F[(cond, lang, op)][src] = [(goc_bat, dk_bat) moi ban]; V[(cond, lang)] = [vu oan goc, vu oan dk, n] moi ban (tep that)."""
    it = C.items_nat()
    real = {i: (v["meta"]["lang"], v["fold"]) for i, v in it.items() if v["set"] in C.NAT and v["cfg"] == "goc" and v["real"]}
    bo_dk = {"m08": json.load(open(os.path.join(KHO, "data_labels", "v6", BO, "manifest.json"), encoding="utf-8")),
             "p4": [r for r in json.load(open(os.path.join(KHO, "data_labels", "v6", "p4_dieukien", "manifest.json"), encoding="utf-8")) if cof(r) == "on10"]}
    F = collections.defaultdict(lambda: collections.defaultdict(list))
    V = collections.defaultdict(lambda: np.zeros(3, int))
    for b in bans:
        pkl = pickle.load(open(os.path.join(C.OOF_DIR, f"{b}.pkl"), "rb"))
        th = nguong(pkl, real)
        for nb, recs in bo_dk.items():
            K = pickle.load(open(os.path.join(C.OOF_DIR, f"{b}_{BO if nb == 'm08' else 'p4_dieukien'}.pkl"), "rb"))
            for r in recs:
                if r["id"] not in K or r["src"] not in pkl:
                    continue
                c = cof(r) if nb == "m08" else "on10_p4"
                lg, f, op = r["meta"]["lang"], C.D.person_fold(r["meta"]), op_of(r["kind"])
                g, gb = cham_tep(pkl[r["src"]], th[(lg, f)], r["meta"])
                k, kb = cham_tep(K[r["id"]], th[(lg, f)], r["meta"])
                for cc in [c] + [n for n, cs in NHOM.items() if c in cs]:
                    if op == "that":
                        V[(cc, lg)] += (gb, kb, 1)
                    else:
                        F[(cc, lg, op)][r["src"]].append((g, k))
    return F, V


def gop(F: dict, key: tuple, srcs: set | None = None, rng=None) -> tuple:
    """(x, lo, hi, P(x>=0,6), bat goc, bat dk, n nguon) — gop moi ban / moi lan rut cua nguon."""
    A = np.array([np.sum(v, 0) for s, v in F[key].items() if srcs is None or s in srcs], float)
    if not len(A) or A[:, 0].sum() == 0:
        return (float("nan"),) * 4 + (0, 0, len(A))
    x = A[:, 1].sum() / A[:, 0].sum()
    B = A[(rng or np.random.default_rng(0)).integers(0, len(A), (2000, len(A)))]
    xb = B[..., 1].sum(1) / np.maximum(B[..., 0].sum(1), 1)
    return x, float(np.quantile(xb, .025)), float(np.quantile(xb, .975)), float(np.mean(xb >= 0.6)), int(A[:, 0].sum()), int(A[:, 1].sum()), len(A)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--ban", nargs="+", default=["vft4v", "vft4vs1", "vft4vs2"])
    ap.add_argument("--out", default=os.path.join(C.DEM, "N1111_M08_KENH.md"))
    a = ap.parse_args()
    F, V = thu(a.ban)
    L = [f"## T4.5 đo lại trên `{BO}` — gộp {len(a.ban)} bản ({', '.join(a.ban)}), q 0,5 %/kênh, cách chấm do_dieu_kien", "",
         "× = tổng bắt dưới điều kiện / tổng bắt ở gốc (cùng nguồn, cùng ngưỡng); KTC 95 % bootstrap ghép đôi theo nguồn; P = P(× ≥ 0,6).", "",
         "| cond | lang | thay: × (KTC) P | chèn | xoá | vu oan tệp thật gốc → dk (tổng các bản) |", "|---|---|---|---|---|---|"]
    conds = sorted({k[0] for k in F}, key=lambda c: (c not in ("on10bc", "on10b", "on10c", "on25b", "on10", "on10_p4"), c))
    kich = []
    for c in conds:
        for lg in ("vi", "en"):
            cells = []
            for o in OPS:
                x, lo, hi, p, kg, kd, n = gop(F, (c, lg, o))
                cells.append(f"{x:.2f} ({lo:.2f}–{hi:.2f}) P{p:.2f} [{kg}→{kd}; n{n}]" + (" !" if x < 0.6 else ""))
                if c == "on10bc" and not (x >= 0.6):
                    kich.append(f"{lg} {o} {x:.2f}")
            v = V[(c, lg)]
            L.append(f"| {c} | {lg} | " + " | ".join(cells) + f" | {v[0]} → {v[1]} / {v[2]} |")
    # ghep doi on cu (MUSAN-60, da hoc) vs on moi tren CUNG nguon
    L += ["", "### On đã học (MUSAN-60) vs ồn mới, cùng nguồn (gộp các bản)", "",
          "| nguồn | lang | thao tác | × on10 MUSAN-60 | × on10b+c ồn mới | Δ |", "|---|---|---|---|---|---|"]
    for lab, cu in (("cũ (p4_dieukien)", "on10_p4"), ("mới", "on10")):
        for lg in ("vi", "en"):
            for o in OPS:
                s = set(F[(cu, lg, o)])
                x0 = gop(F, (cu, lg, o))[0]; x1 = gop(F, ("on10bc", lg, o), s)[0]
                L.append(f"| {lab} | {lg} | {o} | {x0:.2f} | {x1:.2f} | {x1 - x0:+.2f} |")
    quyet = (f"**Kích ý 2: CÓ** — on10bc dưới 0,60 ở: {', '.join(kich)}" if kich else "**Kích ý 2: KHÔNG** — on10bc mọi ô ≥ 0,60")
    L += ["", quyet]
    md = "\n".join(L) + "\n"
    with open(a.out, "a", encoding="utf-8") as f:
        f.write("\n" + md)
    print(md)
    os.makedirs(CACHE, exist_ok=True)
    p = os.path.join(CACHE, "kich_y2.txt")
    if kich:
        open(p, "w", encoding="utf-8").write(", ".join(kich) + "\n")
    elif os.path.exists(p):
        os.remove(p)


if __name__ == "__main__":
    main()
