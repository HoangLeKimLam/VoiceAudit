# -*- coding: utf-8 -*-
"""P4 - so sanh FT-3r pilot fold 0 (h08 §7): A = FT-2 (ft2), B = hoc ca tang 7-12 CE (ft3b), D' = B + p4_hoc_ft3 (ft3d). FT DUNG RIENG (chua tron TCN):
nguong = phan vi 99,5 % max tep THAT fold 0 cung ngon ngu (trong mau fold 0, nhu h08), dong (a) moi tep that / (b) khong VSS; giai ma chinh thuc (do_tep_dai.dem_tep).
Bao % bat dung (ghep / xoa) + vu oan tren: natvi / naten fold 0 theo nhom kind, catlang B, noi khop, suatay mo phong, vang truoc khi sua, tach kenh,
p4_dieukien (x so muc goc cung nguon), suatay Claude (chi bao), tep that ngoai (vu oan).
CONG sang 5 fold (h08 §7.3, noi rong vi 1 fold SE ~ +-0,04): (B hoac D') - A >= +4 diem o xoa hoac ghep (vi hoac en) natvi / naten fold 0, vu oan khong tang;
VA (catlang B xoa >= 15 % hoac vang03 >= x0,3).
  python -m experts.P4.ft3_so [--arms ft2 ft3b ft3d]   -> experts/P4/dem/FT3_SO.md"""
from __future__ import annotations

import argparse
import json
import os
import pickle
from collections import defaultdict

import numpy as np

from experts.P4 import common as C
from experts.P4.do_tep_dai import dem_tep

V6 = os.path.join(C.BASE, "data_labels", "v6")
XOA = ("xoa_loi", "xoa_loi_ky", "xoa_loi_vung")
GHEP = ("ghep_thay", "ghep_chen", "ghep_thay_ky", "ghep_chen_ky", "ghep_thay_vung", "ghep_chen_vung")


def nap(tag: str, folds=(0,)) -> tuple[dict, dict]:
    nat, bo = {}, {}
    for k in folds:
        nat.update(pickle.load(open(os.path.join(C.BASE, ".tmp_v6", "cache", f"boundary_oof_{tag}_f{k}.pkl"), "rb")))
        for f in os.listdir(os.path.join(C.P4, "oof")):
            if f.startswith(f"ft_{tag}_f{k}_") and f.endswith(".pkl"):
                bo.setdefault(f[len(f"ft_{tag}_f{k}_"):-4], {}).update(pickle.load(open(os.path.join(C.P4, "oof", f), "rb")))
    return nat, bo


def nguong(nat: dict, real: list, items: dict) -> dict:
    out = {}
    for lg in ("vi", "en"):
        mx = np.array([np.asarray(nat[i], np.float32)[:, :2].max(0) for i in real if items[i]["meta"]["lang"] == lg and i in nat])
        out.update({(lg, k): tuple(float(np.quantile(mx[:, c], 0.995)) for c in (0, 1)) for k in range(5)})   # mot nguong gop cho moi fold
    return out


def pct(o: dict, k: str) -> str:
    return f"{o[k][0]}/{o[k][1]}={o[k][0] / o[k][1]:.0%}" if o[k][1] else "—"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["ft2", "ft3b", "ft3d"])
    ap.add_argument("--folds", nargs="+", type=int, default=[0])
    a = ap.parse_args()
    items = C.items_nat()
    nat_recs = {i: {"id": i, "meta": v["meta"]} for i, v in items.items() if v["set"] in C.NAT and v.get("cfg") == "goc" and v["fold"] in a.folds}
    vss = lambda i: str(items[i]["meta"].get("source")) == "vss"
    L = [f"# FT-3r fold {a.folds} — FT dùng riêng, ngưỡng p99,5 max tệp thật cùng các fold đó (h08 §7)", "",
         "A = FT-2 (LoRA r16, 8 lượt) · B = học cả tầng 7–12, CE, lr 3e-5, 8 lượt · D′ = B + tập học sát thực tế `p4_hoc_ft3` (cắt giữa lặng, vang trước khi sửa, NS 2 + AGC; người nói ngoài bộ chấm). "
         "Cột = % bắt đúng (giải mã chính thức); vu oan = tệp thật có dòng 03.", ""]
    R = {}
    for tag in a.arms:
        try:
            nat, bo = nap(tag, a.folds)
        except FileNotFoundError:
            L.append(f"*{tag}: chưa có kết quả*"); continue
        for dong in ("a", "b"):
            real = [i for i, r in nat_recs.items() if items[i]["real"] and i in nat and (dong == "a" or not vss(i))]
            th = nguong(nat, real, items)
            g = defaultdict(list)
            for i, r in nat_recs.items():
                if i not in nat or (dong == "b" and vss(i)):
                    continue
                lg = r["meta"]["lang"]
                k = items[i]["kind"]
                g[f"nat {lg} {'xoá' if k in XOA else 'ghép' if k in GHEP else 'thật' if items[i]['real'] else 'khác'}"].append(r)
            for b, sc in bo.items():
                for r in json.load(open(os.path.join(V6, b, "manifest.json"), encoding="utf-8")):
                    if r["id"] not in sc:
                        continue
                    if b == "p4_dieukien":
                        cond = r["id"][:-len(r["src"]) - 1].split("_", 1)[1]
                        if r["src"] in nat:
                            g[f"dk {cond} {r['meta']['lang']}"].append(r); g[f"dk goc {r['meta']['lang']}"].append({"id": r["src"], "meta": items[r["src"]]["meta"]})
                    elif b == "p4_tachkenh":
                        g[f"kenh {r['cfg']} {r['meta']['lang']}"].append(r)
                    else:
                        g[f"{b.replace('p4_', '')} {r['meta']['lang']}"].append(r)
            scores = {**nat, **{k: v for sc in bo.values() for k, v in sc.items()}}
            for nm, rs in g.items():
                uniq = list({r["id"]: r for r in rs}.values())
                R[(tag, dong, nm)] = dem_tep(uniq, scores, th)
    nhom = sorted({k[2] for k in R})
    for dong in ("a", "b"):
        L += [f"## Dòng ({dong}) {'mọi tệp thật' if dong == 'a' else 'không VSS'}", "", "| nhóm | " + " | ".join(f"{t} ghép · xoá · vu oan" for t in a.arms) + " |",
              "|---|" + "---|" * len(a.arms)]
        for nm in nhom:
            cells = []
            for t in a.arms:
                o = R.get((t, dong, nm))
                cells.append("—" if o is None else f"{pct(o, 'ghep')} · {pct(o, 'xoa')} · {pct(o, 'vu_oan')}")
            L.append(f"| {nm} | " + " | ".join(cells) + " |")
        L.append("")
    def tpr(t, nm, k, dong="a"):
        o = R.get((t, dong, nm)); return (o[k][0] / o[k][1]) if o and o[k][1] else float("nan")
    if "ft2" in a.arms:
        L += ["## Cổng sang 5 fold", ""]
        for t in a.arms[1:]:
            d = {f"{lg} {k}": 100 * (tpr(t, f"nat {lg} {'xoá' if k == 'xoa' else 'ghép'}", k) - tpr("ft2", f"nat {lg} {'xoá' if k == 'xoa' else 'ghép'}", k))
                 for lg in ("vi", "en") for k in ("ghep", "xoa")}
            cl = np.nanmean([tpr(t, f"catlang_B {lg}", "xoa") for lg in ("vi", "en")])
            vg = np.nanmean([tpr(t, f"dk vang03 {lg}", k) / max(tpr(t, f"dk goc {lg}", k), 1e-9) for lg in ("vi", "en") for k in ("ghep", "xoa")])
            ok1 = max(d.values()) >= 4.0
            ok2 = cl >= 0.15 or vg >= 0.3
            L.append(f"- **{t} − ft2** (natvi / naten fold 0, dòng a, điểm %): " + ", ".join(f"{k} {v:+.1f}" for k, v in d.items())
                     + f" · catlang B xoá {cl:.0%} · vang03 ×{vg:.2f} → điều kiện 1 {'ĐẠT' if ok1 else 'không'}, điều kiện 2 {'ĐẠT' if ok2 else 'không'} → **{'QUA' if ok1 and ok2 else 'KHÔNG QUA'}**")
    p = os.path.join(C.DEM, "FT3_SO.md" if a.folds == [0] else "FT3_SO_5F.md")
    open(p, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L)); print("->", p)


if __name__ == "__main__":
    main()
