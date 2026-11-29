# -*- coding: utf-8 -*-
"""m08_kenh y 2 — CONG fold 0 (luat dat truoc trong lanes/P4/nghien_cuu_1111/m08_kenh.md §6), so FT dung rieng <ref> (ft4v) va <tag> (m08on):
dev = tep natvi / naten goc fold 0 NGOAI nguon cua p4_dieukien, p4_dieukien_kenh, m08_dieukien2; ba ban moi tep:
  goc · on (DEMAND NRIVER + OMEETING, cache/n1111_m08_kenh/on/dev — khong trung on hoc / on cham, SNR 10 dB, rng crc32(id)) ·
  vang (rir_bank.npz, KHONG phai rir_bank_day ma FT-4v / m08on hoc; nhu cong k04).
Diem dinh moi noi = max cot trong +-0,1 s quanh moc; nguong = phan vi (1 - 2 %) max ca tep tren am (nguyen_ban* ban goc + ban on), rieng tung mo hinh.
DAT khi du ca ba:
  1. TPR ban on o (vi ghep) va (en xoa) deu >= ref + 1 SE;
  2. TPR ban goc moi o (vi / en x ghep / xoa) >= ref - 1 SE;
  3. TPR ban vang moi ngon ngu (gop ghep + xoa) >= ref - 1 SE.
  .venv/bin/python experts/P4/n1111/m08_kenh/cong_on.py --ref ft4v --tag m08on [--limit 40] [--out md]   -> rc 0 = DAT, 3 = TRUOT"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1011", "k04_kenh"))
import cong_k04 as G  # noqa: E402  (dat FT4_BANK=rir_bank.npz truoc khi nap ft4k; nap / diem / dinh / vang)

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

K, FTM, D, HT = G.K, G.FTM, G.D, G.HT
KIND = re.compile(r"^(ghep_thay|ghep_chen|xoa_loi|nguyen_ban)(_ky|_vung|_vsasv)?$")
FPR, SNR = 0.02, 10.0
COT = {1: 0, 2: 1}
DEV = os.path.join(KHO, "experts", "P4", "cache", "n1111_m08_kenh", "on", "dev")


def dev(limit: int) -> dict:
    loai = set()
    for b in ("p4_dieukien", "p4_dieukien_kenh", "m08_dieukien2"):
        p = os.path.join(KHO, "data_labels", "v6", b, "manifest.json")
        if os.path.exists(p):
            loai |= {r["src"] for r in json.load(open(p, encoding="utf-8"))}
    goc = {}
    for s in ("natvi", "naten"):
        for e in json.load(open(os.path.join(HT, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            m = e["meta"]
            if (e["cfg"] == "goc" and e.get("wav") and KIND.match(e["kind"]) and not m.get("lockbox") and not m.get("ngoai_pham_vi")
                    and D.person_fold(m) == 0 and e["id"] not in loai):
                goc[e["id"]] = (os.path.normpath(os.path.join(D.V4, e["wav"])), m, s[-2:])
    if limit:
        ks = sorted(i for i in goc if "nguyen_ban" not in i)[:limit] + sorted(i for i in goc if "nguyen_ban" in i)[:limit]
        goc = {i: goc[i] for i in ks}
    return goc


def on_dev(y: np.ndarray, i: str, bank: list) -> np.ndarray:
    rng = np.random.default_rng(zlib.crc32(("dev" + i).encode()))
    z, _ = sf.read(bank[rng.integers(len(bank))], dtype="float32")
    z = z.mean(1) if z.ndim > 1 else z
    if len(z) < len(y):
        z = np.tile(z, len(y) // len(z) + 1)
    o = rng.integers(len(z) - len(y) + 1)
    z = z[o:o + len(y)]
    g = np.sqrt((y ** 2).mean() / ((z ** 2).mean() + 1e-12) / 10 ** (SNR / 10))
    x = y + g * z
    pk = float(np.abs(x).max())
    return (x * 0.99 / pk if pk > 0.99 else x).astype(np.float32)


def cham(tag: str, goc: dict, bank: list) -> dict:
    import torch
    m, out = G.nap(tag), {}
    for i, (w, _, _) in goc.items():
        y, _ = sf.read(w, dtype="float32")
        y = y.mean(1) if y.ndim > 1 else y
        out[(i, "goc")] = G.diem(m, y)
        out[(i, "on")] = G.diem(m, on_dev(y, i, bank))
        out[(i, "vang")] = G.diem(m, K.vang(y, np.random.default_rng(zlib.crc32(i.encode()))))
    del m
    torch.cuda.empty_cache()
    return out


def thong_ke(S: dict, goc: dict) -> dict:
    r = {}
    for lang in ("vi", "en"):
        ids = [i for i in goc if goc[i][2] == lang]
        neg = [i for i in ids if "nguyen_ban" in i]
        for cls, c in COT.items():
            am = [S[(i, b)][:, c].max() for i in neg for b in ("goc", "on") if S.get((i, b)) is not None]
            thr = float(np.quantile(am, 1 - FPR)) if am else 1.0
            ev = [(i, t) for i in ids if "nguyen_ban" not in i for t, k in D.joints(goc[i][1]) if k == cls]
            row = {"thr": thr, "n_am": len(am)}
            for b in ("goc", "on", "vang"):
                v = [G.dinh(S[(i, b)], t, c) for i, t in ev if S.get((i, b)) is not None]
                row[b] = (float(np.mean(np.array(v) >= thr)) if v else float("nan"), len(v))
            r[(lang, cls)] = row
    return r


def se(p: float, n: int) -> float:
    return float(np.sqrt(max(p * (1 - p), 1e-4) / max(n, 1)))


def xet(R: dict, B: dict) -> tuple[bool, list]:
    ok, ly = True, []
    for k in (("vi", 1), ("en", 2)):
        p, n = B[k]["on"]
        if not R[k]["on"][0] >= p + se(p, n):
            ok = False; ly.append(f"TPR on {k}: {R[k]['on'][0]:.3f} < ref {p:.3f} + SE {se(p, n):.3f}")
    for k in R:
        p, n = B[k]["goc"]
        if R[k]["goc"][0] < p - se(p, n):
            ok = False; ly.append(f"TPR goc {k}: {R[k]['goc'][0]:.3f} < ref {p:.3f} − SE {se(p, n):.3f}")
    for lang in ("vi", "en"):
        ks = [k for k in R if k[0] == lang]
        n = sum(B[k]["vang"][1] for k in ks)
        pb = sum(B[k]["vang"][0] * B[k]["vang"][1] for k in ks) / max(n, 1)
        pr = sum(R[k]["vang"][0] * R[k]["vang"][1] for k in ks) / max(n, 1)
        if pr < pb - se(pb, n):
            ok = False; ly.append(f"TPR vang {lang}: {pr:.3f} < ref {pb:.3f} − SE {se(pb, n):.3f}")
    return ok, ly


def bang(tag: str, R: dict) -> list:
    L = [f"| {tag} | thr | TPR goc (n) | TPR on dev 10 dB (n) | × on/goc | TPR vang rir_bank (n) |", "|---|---|---|---|---|---|"]
    for (lang, cls), x in R.items():
        L.append(f"| {lang} {'ghép' if cls == 1 else 'xoá'} | {x['thr']:.3f} | {x['goc'][0]:.3f} ({x['goc'][1]}) | {x['on'][0]:.3f} ({x['on'][1]}) | "
                 f"{x['on'][0] / x['goc'][0] if x['goc'][0] else float('nan'):.2f} | {x['vang'][0]:.3f} ({x['vang'][1]}) |")
    return L


def main(ref: str, tag: str, limit: int, out: str) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    FTM.cap_gpu_memory()
    FTM.T.set_regions(2)
    bank = sorted(glob.glob(os.path.join(DEV, "*.wav")))
    assert bank, DEV
    goc = dev(limit)
    print(f"dev fold 0: {len(goc)} tep goc ({sum('nguyen_ban' in i for i in goc)} that); on dev {len(bank)} tep", flush=True)
    B, R = thong_ke(cham(ref, goc, bank), goc), thong_ke(cham(tag, goc, bank), goc)
    ok, ly = xet(R, B)
    L = [f"## Cổng fold 0 ý 2 — {tag} vs {ref} (dev riêng: ồn DEMAND NRIVER/OMEETING 10 dB, vang rir_bank; FPR {FPR:.0%} trên âm gốc + ồn)", "",
         f"dev: {len(goc)} tệp gốc fold 0, ngoài nguồn p4_dieukien / p4_dieukien_kenh / m08_dieukien2.", "",
         *bang(ref, B), "", *bang(tag, R), "", f"**Cổng: {'ĐẠT' if ok else 'TRƯỢT'}**" + ("" if ok else " — " + "; ".join(ly))]
    print("\n".join(L), flush=True)
    if out:
        with open(out, "a", encoding="utf-8") as f:
            f.write("\n" + "\n".join(L) + "\n")
    return 0 if ok else 3


if __name__ == "__main__":
    import argparse
    a = argparse.ArgumentParser()
    a.add_argument("--ref", default="ft4v")
    a.add_argument("--tag", default="m08on")
    a.add_argument("--limit", type=int, default=0)
    a.add_argument("--out", default="")
    a = a.parse_args()
    sys.exit(main(a.ref, a.tag, a.limit, a.out))
