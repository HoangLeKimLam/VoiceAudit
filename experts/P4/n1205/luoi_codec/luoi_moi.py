# -*- coding: utf-8 -*-
"""05/12 DINH GIA «luoi khung codec nguon doi pha» (luoi.py) tren natvi goc khong VSS: tep THAT + tep co xoa loi / ghep. KHONG hoc, KHONG khop tham so
tren nhan (dai 3-7,5 kHz, nguong 1e-4, m 25 khung, canh 2 khung dat truoc; chi kiem bang vet cat TU TAO tren tep that). Gia thuyet codec theo nguon
(do o buoc quet 05/12): celeb / vsasv = MP3 48 kHz buoc 576; vox = AAC 44,1 kHz buoc 1024.
  trich --shard j --nshard m   -> cache/n1205_luoi/s{j}of{m}.pkl {id: {"zg", "o", "z" (n,) f16, "oT", "oP", "hop" s, "rate", "N"}}
  danh_gia                     -> experts/P4/n1205/luoi_codec/DINH_GIA_LUOI.md"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, KHO); sys.path.insert(0, HERE)
LG = "en" if "--en" in sys.argv else "vi"                     # --en: naten (voxp = 48 kHz buoc 1024; edacc / ami khong co luoi -> khong chay)
CD = os.path.join(KHO, "experts", "P4", "cache", "n1205_luoi" + ("_en" if LG == "en" else ""))
GT = {"voxp": (48000, 1024)} if LG == "en" else {"celeb": (48000, 576), "vsasv": (48000, 576), "vox": (44100, 1024)}
BO, TIEN = ("v6naten", "v6naten_") if LG == "en" else ("v6natvi", "v6nat_")


def ds() -> list:
    """[(id, wav, nguon, kind)] vi goc khong VSS: tep that + tep co thao tac xoa / ghep (ham thuan theo dia)."""
    from experts.P4 import common as C
    items = C.items_nat(); out = []
    for i in sorted(items):
        it = items[i]; s = str(it["meta"].get("source"))
        if it["set"] != BO or it["cfg"] != "goc" or not it.get("wav") or s not in GT:
            continue
        g, x = C.joints2(it["meta"])
        if it["real"] or g or x:
            out.append((i, it["wav"], s, i.rsplit("_", 1)[0].replace(TIEN, "")))
    return out


def trich(a) -> None:
    import soundfile as sf
    import luoi as L
    os.makedirs(CD, exist_ok=True); D = [x for k, x in enumerate(ds()) if k % a.nshard == a.shard]; out, t0, giay = {}, time.time(), 0.0
    for k, (i, w, s, _) in enumerate(D):
        x, sr = sf.read(w, dtype="float64"); assert sr == 16000; rate, N = GT[s]; giay += len(x) / sr
        r = L.z_cat(L.ma_tran(L.len_tan(x, rate), rate, N))
        out[i] = {"zg": r["zg"], "o": r["o"], "z": r["z"].astype(np.float16), "oT": r["oT"], "oP": r["oP"], "hop": N / rate, "rate": rate, "N": N}
        if k % 25 == 0:
            print(f"  {k}/{len(D)} tep, {giay:.0f} s am, {time.time() - t0:.0f} s", flush=True)
    p = os.path.join(CD, f"s{a.shard}of{a.nshard}.pkl"); pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    print(f"trich {a.shard}/{a.nshard}: {len(D)} tep, {giay:.0f} s am, {time.time() - t0:.0f} s -> {p}", flush=True)


def danh_gia(a) -> None:
    import collections
    import glob
    from experts.P4 import common as C
    from v6.boundary import fuse9 as F9, fusion as F
    from v6.natural import req_check as RC
    S = {}
    for p in sorted(glob.glob(os.path.join(CD, "s*of*.pkl"))):
        S.update(pickle.load(open(p, "rb")))
    items = C.items_nat(); D = [x for x in ds() if x[0] in S]
    b = "gt_p4_ghep_xoa_v1_0412nm"; ctx = F9.Ctx9(b, b, "h2", F.NAT_SETS); REC = {r["id"]: r for r in ctx.cham(ctx.records(0.005, 0.005, 0.0025, 0.0))}

    def zmax(i, t0, t1):
        r = S[i]; a_, b_ = max(int(t0 / r["hop"]), 0), int(t1 / r["hop"]) + 1; w = np.asarray(r["z"], np.float32)[a_:b_]
        return float(w.max()) if len(w) else 0.0
    that = [x for x in D if items[x[0]]["real"]]
    L = ["# Định giá: lưới khung codec nguồn đổi pha tại chỗ cắt — 05/12", "", __doc__.split("\n", 1)[1].strip().replace("\n", "  \n"), "",
         "## 1. Tệp thật: có lưới không, có «đổi pha giả» không", "", "| nguồn | tệp | zg trung vị | có lưới (zg ≥ 8) | z đổi pha max: trung vị | p95 | p99 | max |", "|---|---|---|---|---|---|---|---|"]
    for s in tuple(GT) + ("TẤT CẢ",):
        r = [x for x in that if s in (x[2], "TẤT CẢ")]; zg = np.array([S[x[0]]["zg"] for x in r]); zm = np.array([float(np.asarray(S[x[0]]["z"], np.float32).max()) for x in r])
        L.append(f"| {s} | {len(r)} | {np.median(zg):.1f} | {np.mean(zg >= 8):.2f} | {np.median(zm):.2f} | {np.quantile(zm, .95):.2f} | {np.quantile(zm, .99):.2f} | {zm.max():.2f} |")
    zm_all = np.array([float(np.asarray(S[x[0]]["z"], np.float32).max()) for x in that])
    TH = {bud: float(np.quantile(zm_all, 1 - bud, method="higher")) for bud in (0.005, 0.01, 0.02)}
    L += ["", "Ngưỡng (phân vị «higher» của z max mỗi tệp thật, gộp fold — thô): " + ", ".join(f"{k:.1%} → {v:.2f}" for k, v in TH.items()), "",
          "## 2. Mối xoá: bắt theo lưới (z ≥ ngưỡng 0,5 % trong ±0,5 s / ±1,0 s quanh mối), so với hệ thống hiện tại", "",
          "| loại | nguồn | mối | hệ thống đang bắt | lưới ±0,5 s | lưới ±1,0 s | lưới bắt trong số ĐANG SÓT (±0,5 s) | hợp (hệ thống ∪ lưới ±0,5 s) |", "|---|---|---|---|---|---|---|---|"]
    g = collections.defaultdict(lambda: np.zeros(6)); th = TH[0.005]
    for i, _, s, kind in D:
        r = REC.get(i)
        if r is None or r["final"] == "04":
            continue
        xs = [x for x in (r["rows"] or []) if RC.row_type(x) == "xoa" and RC.is_segment(x)]
        for e in r["_m"].get("edits") or []:
            if not RC.is_segment(e) or RC.edit_type(e) != "xoa":
                continue
            j = RC.joint_of(e); hit = any(RC.seg_match(e, x, "xoa") for x in xs); l5, l10 = zmax(i, j - 0.5, j + 0.5) >= th, zmax(i, j - 1.0, j + 1.0) >= th
            for k in ((kind, s), (kind, "mọi nguồn"), ("TẤT CẢ", "mọi nguồn"), ("TẤT CẢ không kỹ", "mọi nguồn") if "ky" not in kind else ("-", "-")):
                g[k] += [1, hit, l5, l10, (not hit) and l5, hit or l5]
    for (kind, s), v in sorted(g.items()):
        if kind != "-":
            L.append(f"| {kind} | {s} | {v[0]:.0f} | {v[1]:.0f} ({v[1] / v[0]:.2f}) | {v[2]:.0f} ({v[2] / v[0]:.2f}) | {v[3]:.0f} ({v[3] / v[0]:.2f}) | "
                     f"{v[4]:.0f} / {v[0] - v[1]:.0f} | {v[5]:.0f} ({v[5] / v[0]:.2f}) |")
    L += ["", "## 3. Thao tác ghép: có z ≥ ngưỡng trong [đầu − 0,5 s, cuối + 0,5 s]", "", "| loại | thao tác | lưới bắt |", "|---|---|---|"]
    g2 = collections.defaultdict(lambda: np.zeros(2))
    for i, _, s, kind in D:
        r = REC.get(i)
        if r is None or r["final"] == "04":
            continue
        for e in r["_m"].get("edits") or []:
            if RC.is_segment(e) and RC.edit_type(e) == "ghep":
                g2[kind] += [1, zmax(i, float(e["start"]) - 0.5, float(e["end"]) + 0.5) >= th]
    L += [f"| {k} | {v[0]:.0f} | {v[1]:.0f} ({v[1] / v[0]:.2f}) |" for k, v in sorted(g2.items())]
    ra = os.path.join(HERE, "DINH_GIA_LUOI" + ("_EN" if LG == "en" else "") + ".md"); open(ra, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["trich", "danh_gia", "dem"]); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1); ap.add_argument("--en", action="store_true")
    a = ap.parse_args()
    if a.cmd == "dem":
        import collections
        print(len(ds()), collections.Counter(x[2] for x in ds()), collections.Counter(x[3] for x in ds()))
    else:
        {"trich": trich, "danh_gia": danh_gia}[a.cmd](a)
