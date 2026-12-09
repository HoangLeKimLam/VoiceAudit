# -*- coding: utf-8 -*-
"""Cham chi tiet tren 5 bo ngoai / giu kin (p3nen, p3ai_nen, p3giong, p3vc, p3dai) bang DUNG nguong he thong OOF tu natvi/naten!
Tinh them:
  - Do tut cong cu GIU KIN (unseen tool drop) cho tung nhom:
      * p3nen: da_thay (afftdn/noisereduce/rnnoise/webrtc3) vs giu_kin (anlmdn/afwtdn)
      * p3ai_nen: da_thay (fb_dns64/deepfilternet3) vs giu_kin (metricgan_plus)
      * p3giong: da_thay (pedalboard/signalsmith/rubberband/world) vs giu_kin (asetrate/pv)
      * p3vc: da_thay (freevc24/openvoice_v2) vs giu_kin (openvoice_v1)
  - Vu oan tren cac am cung: WebRTC <= 2, < 2 nc, doi toc do 5-12%, hoi thoai 2-4 nguoi noi 01 (p3dai).
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
V4_DIR = os.path.dirname(HERE)
P3_DIR = os.path.dirname(V4_DIR)
BASE = os.path.dirname(os.path.dirname(P3_DIR))
V2_DIR = os.path.join(P3_DIR, "p3_v2")
for p in (BASE, V2_DIR, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402


def compute_sys_thresholds(E, den_p: dict, voi_p: dict, nen_p: dict, gio_p: dict) -> dict:
    """Nguong OOF theo (lang, fold, ch 0..3) tai dung ngan sach (0.005, 0.005, 0.0025, 0.0025)."""
    real_ids = [i for i in E.ctx.real if i in den_p and i in voi_p and i in nen_p and i in gio_p]
    sc = {i: (float(np.max(den_p[i])), float(np.max(voi_p[i])), float(nen_p[i]), float(gio_p[i])) for i in real_ids}
    th = {}
    for lg in ("vi", "en"):
        for f in range(5):
            r = [i for i in real_ids if E.ctx.lang[i] == lg and E.ctx.fold[i] != f]
            for k, q in enumerate((0.005, 0.005, 0.0025, 0.0025)):
                th[(lg, f, k)] = float(np.quantile([sc[i][k] for i in r], 1.0 - q)) if r else 1.0
    return th


def eval_all_external(E, den_p: dict, voi_p: dict, nen_p: dict, gio_p: dict) -> tuple[list[str], dict]:
    from v6.boundary import detect as D
    from v6.data.kiem_bo import dung_de_hoc
    th = compute_sys_thresholds(E, den_p, voi_p, nen_p, gio_p)
    groups = defaultdict(lambda: np.zeros(6))  # n, den, voi, nen, gio, any02
    unseen_acc = defaultdict(lambda: [0, 0])   # (set, kind, lg, held) -> [hit_target_ch, n]

    for st in ("p3nen", "p3ai_nen", "p3giong", "p3vc", "p3dai"):
        mp = os.path.join(BASE, "data_labels", "v6", st, "manifest.json")
        if not os.path.exists(mp):
            continue
        for r in json.load(open(mp, encoding="utf-8")):
            i = r["id"]
            if not dung_de_hoc(r) or r["meta"].get("nhom_do_dai") == "1-10ph":
                continue
            if i not in nen_p and i not in den_p:
                continue
            m = r["meta"]
            lg = str(m.get("lang") or "vi")[:2]
            f = int(D.person_fold(m))
            s = [
                float(np.max(den_p[i])) if i in den_p else 0.0,
                float(np.max(voi_p[i])) if i in voi_p else 0.0,
                float(nen_p[i]) if i in nen_p else 0.0,
                float(gio_p[i]) if i in gio_p else 0.0,
            ]
            hit = [s[k] >= th[(lg, f, k)] for k in range(4)]
            eds = m.get("edits") or []
            lbl = "02" if eds else "01"
            held = "giu_kin" if m.get("giu_kin") else "da_thay"
            e0 = (eds or m.get("edits_khong_tinh") or [{}])[0]
            if lbl == "01":
                if e0.get("f0_shift_st") is not None:
                    sub = "<2nc"
                elif e0.get("toc_do_pct") is not None:
                    sub = "toc_do"
                elif e0.get("ns_level") is not None:
                    sub = f"webrtc_ns{e0['ns_level']}"
                else:
                    sub = r["kind"]
            else:
                sub = held
            key = (st, lg, lbl, r["kind"], sub)
            groups[key] += np.array([1, hit[0], hit[1], hit[2], hit[3], any(hit)], float)
            if lbl == "02":
                l2 = str(e0.get("level2", ""))
                # Target channel hit (any 02 of matching family den/nen or voi/giong)
                ok_fam = (hit[0] or hit[2]) if "_nen_" in l2 else (hit[1] or hit[3])
                ok_exact = hit[0] if l2 == "02_nen_cuc_bo" else (hit[2] if l2 == "02_nen_toan_cuc" else (hit[1] if l2 == "02_giong_cuc_bo" else hit[3]))
                unseen_acc[(st, l2, lg, held)][0] += int(ok_exact)
                unseen_acc[(st, l2, lg, held)][1] += 1
                unseen_acc[(st, l2 + "_fam", lg, held)][0] += int(ok_fam)
                unseen_acc[(st, l2 + "_fam", lg, held)][1] += 1

    L = [
        "## Kết quả 5 bộ ngoài / giữ kín (dùng ĐÚNG ngưỡng hệ thống OOF từ `natvi`/`naten`)",
        "",
        "| bộ | lg | nhãn | kiểu | nhóm | n | den | voi | nen | giong | bất_kỳ_02 |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in sorted(groups.items()):
        n = int(v[0])
        if n < 5:
            continue
        cs = " | ".join(f"{v[j] / n:.2f}" for j in range(1, 6))
        L.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {k[4]} | {n} | {cs} |")

    L += [
        "",
        "## Độ tụt công cụ giữ kín (unseen tool drop, mục tiêu ≤ 10 điểm)",
        "",
        "| bộ | thao tác | lg | đã thấy (n) | giữ kín (n) | chênh (giữ kín − đã thấy) |",
        "|---|---|---|---:|---:|---:|",
    ]
    summary = {}
    keys_u = sorted({(st, l2, lg) for (st, l2, lg, _) in unseen_acc if not l2.endswith("_fam")})
    for st, l2, lg in keys_u:
        a = unseen_acc.get((st, l2, lg, "da_thay"))
        b = unseen_acc.get((st, l2, lg, "giu_kin"))
        if a and b and a[1] >= 10 and b[1] >= 10:
            pa, pb = a[0] / a[1], b[0] / b[1]
            diff = pb - pa
            summary[(st, l2, lg)] = (pa, pb, diff)
            L.append(f"| {st} | {l2} | {lg} | {pa:.3f} ({a[1]}) | {pb:.3f} ({b[1]}) | {diff:+.3f} |")
    return L, summary


if __name__ == "__main__":
    print("eval_ext_v4 ready")
