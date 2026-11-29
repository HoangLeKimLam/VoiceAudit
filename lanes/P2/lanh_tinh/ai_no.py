# -*- coding: utf-8 -*-
"""P2 — AI NO, O DAU: doc ho so (ho_so.json) cua luot e2e tren bo lanh tinh ghep cap de biet chuyen gia nao gay vu oan,
vu oan co bam theo tep goc khong, va dong bao co nam cung mot cho qua cac dieu kien khong (= co gi do trong ban ghi goc).

  python lanes/P2/lanh_tinh/ai_no.py [--tag _p2_lanh_gpu] [--top 10]
Doc: .tmp_v6/results/e2e_v9F<tag>.json, .tmp_v6/e2e9/e2e_v9F<tag>_s0of1/<id>/ho_so.json, manifest p2xlanhvi / p2xlanhen."""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RES = os.path.join(BASE, ".tmp_v6", "results")
SETS = ("p2xlanhvi", "p2xlanhen")
FA = ("02", "03")
C04 = ("04", "tu_choi")
GAN_S = 1.0                       # hai dong cach nhau <= 1 s (sau khi quy ve truc thoi gian tep goc) coi la cung mot cho
KHONG_DOI_TRUC = {"cat_dau_cuoi": -0.5}   # dieu kien lam lech truc thoi gian mot hang so (giay cong vao de ve truc tep goc)
BO_TRUC = ("toc_p5", "toc_m5", "tam_dung")  # truc thoi gian bi co gian / cat: khong so vi tri


def tai(tag: str) -> tuple[list[dict], dict[str, dict], str]:
    rows = json.load(open(os.path.join(RES, f"e2e_v9F{tag}.json"), encoding="utf-8"))["rows"]
    meta = {}
    for s in SETS:
        meta.update({e["id"]: e["meta"] for e in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8"))})
    out_root = os.path.join(BASE, ".tmp_v6", "e2e9", f"e2e_v9F{tag}_s0of1")
    return [r for r in rows if r["id"] in meta], meta, out_root


def dong_bao(out_root: str, rid: str) -> list[dict]:
    """Cac dong thao tac trong ho so: chuyen gia, nhan cap 2, pham vi, vi tri, diem / nguong."""
    p = os.path.join(out_root, rid, "ho_so.json")
    if not os.path.exists(p):
        return []
    out = []
    for t in json.load(open(p, encoding="utf-8"))["output_chinh"].get("thao_tac", []):
        d = t.get("diem") or {}
        out.append({"l2": t.get("nhan_cap2"), "cg": d.get("chuyen_gia"), "ca_tep": t.get("pham_vi") != "một đoạn", "a": t.get("bat_dau_s"), "b": t.get("ket_thuc_s"),
                    "diem": d.get("diem"), "nguong": d.get("nguong")})
    return out


def khoa_dong(d: dict) -> str:
    return f"{d['l2']}{' (cả tệp)' if d['ca_tep'] else ''}"


def cum_vi_tri(ts: list[float], gan: float = GAN_S) -> list[list[float]]:
    """Gom cac moc thoi gian cach nhau <= gan giay thanh cum."""
    out: list[list[float]] = []
    for t in sorted(ts):
        if out and t - out[-1][-1] <= gan:
            out[-1].append(t)
        else:
            out.append([t])
    return out


def selftest() -> None:
    assert cum_vi_tri([5.0, 1.0, 1.4, 9.0, 5.9]) == [[1.0, 1.4], [5.0, 5.9], [9.0]] and cum_vi_tri([]) == []
    assert khoa_dong({"l2": "02_nen_cuc_bo", "ca_tep": False}) == "02_nen_cuc_bo" and "cả tệp" in khoa_dong({"l2": "02_nen_toan_cuc", "ca_tep": True})
    print("selftest dat")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="chay", choices=("chay", "selftest"))
    ap.add_argument("--tag", default="_p2_lanh_gpu")
    ap.add_argument("--top", type=int, default=10)
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        selftest()
        return 0
    sys.stdout.reconfigure(encoding="utf-8")
    rows, meta, out_root = tai(a.tag)
    sc = [r for r in rows if r.get("k1") not in C04]
    fa = [r for r in sc if r["got"] in FA]
    print(f"tep duoc cham {len(sc)} · vu oan {len(fa)}")

    # 1) chuyen gia nao gay vu oan
    ops = {r["id"]: dong_bao(out_root, r["id"]) for r in fa}
    c_all, c_goc, c_only = Counter(), Counter(), Counter()
    for r in fa:
        ks = {khoa_dong(d) for d in ops[r["id"]]}
        c_all.update(ks)
        if len(ks) == 1:
            c_only.update(ks)
        if meta[r["id"]]["cond"] == "goc":
            c_goc.update(ks)
    print("\n== 1. Loai dong gay vu oan (so tep vu oan co dong do) ==")
    for k, n in c_all.most_common():
        print(f"  {k:32s} {n:4d} tep ({n / len(fa):.0%}) · la dong DUY NHAT o {c_only[k]:3d} tep · o ban goc {c_goc[k]}")
    print("  so dong / tep vu oan:", dict(sorted(Counter(len(v) for v in ops.values()).items())))

    # 2) theo tep goc
    per = defaultdict(lambda: {"n": 0, "fa": 0, "conds": [], "ks": Counter()})
    for r in sc:
        m = meta[r["id"]]
        p = per[m["base"]]
        p["n"] += 1
        p["meta"] = m
        p["set"] = r["set"]
        if r["got"] in FA:
            p["fa"] += 1
            p["conds"].append(m["cond"])
            p["ks"].update({khoa_dong(d) for d in ops[r["id"]]})
    order = sorted(per, key=lambda b: -per[b]["fa"])
    print(f"\n== 2. {a.top} tep goc bi vu oan nhieu nhat ==")
    for b in order[:a.top]:
        p, m = per[b], per[b]["meta"]
        s = m.get("scrape", {})
        print(f"  {b} [{p['set'][-2:]}] {p['fa']}/{p['n']} dieu kien · goc {'VU OAN' if 'goc' in p['conds'] else '01'} · {m['person']} · {s.get('kenh')} {s.get('bitrate')} kbps "
              f"· pool {s.get('pool')} · co {s.get('flags')}\n      dong: {dict(p['ks'].most_common())}")

    # 3) vi tri dong doan co lap lai qua cac dieu kien khong (chi tep goc top)
    print("\n== 3. Dong doan co nam cung cho qua cac dieu kien? (truc thoi gian tep goc; bo toc do / tam dung) ==")
    for b in order[:a.top]:
        pos = defaultdict(list)
        n_cond = 0
        for r in sc:
            m = meta[r["id"]]
            if m["base"] != b or r["got"] not in FA or m["cond"] in BO_TRUC:
                continue
            n_cond += 1
            for d in ops[r["id"]]:
                if not d["ca_tep"] and d["a"] is not None:
                    pos[d["l2"]].append(round((d["a"] + d["b"]) / 2 - KHONG_DOI_TRUC.get(m["cond"], 0.0), 2))
        txt = []
        for l2, ts in pos.items():
            cl = sorted(cum_vi_tri(ts), key=len, reverse=True)
            txt.append(f"{l2}: {len(ts)} dong, cum lon nhat {len(cl[0])} dong quanh {sum(cl[0]) / len(cl[0]):.1f} s" + (f", cum 2: {len(cl[1])} quanh {sum(cl[1]) / len(cl[1]):.1f} s" if len(cl) > 1 else ""))
        print(f"  {b} ({n_cond} dieu kien vu oan): " + (" | ".join(txt) if txt else "khong co dong doan (chi dau ca tep)"))

    # 4) dac diem tep goc: vu oan nhieu vs khong bao gio
    print("\n== 4. Tep goc: bi vu oan >= 1/2 so dieu kien vs khong bao gio ==")
    hi = [b for b in per if per[b]["fa"] >= per[b]["n"] / 2]
    lo = [b for b in per if per[b]["fa"] == 0]
    for ten, g in (("nhieu", hi), ("khong", lo)):
        ms = [per[b]["meta"] for b in g]
        print(f"  {ten} ({len(g)} tep): ngon ngu {dict(Counter(m['lang'] for m in ms))} · kenh {dict(Counter(m.get('scrape', {}).get('kenh') for m in ms))} "
              f"· pool {dict(Counter(m.get('scrape', {}).get('pool') for m in ms))}\n      co: {dict(Counter(f for m in ms for f in (m.get('scrape', {}).get('flags') or ['(khong)'])))}"
              f"\n      nhom: {dict(Counter(m['person'] for m in ms).most_common(6))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
