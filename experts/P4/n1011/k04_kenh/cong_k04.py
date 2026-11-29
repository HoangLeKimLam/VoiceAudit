# -*- coding: utf-8 -*-
"""k04_kenh — CONG fold 0 (khong dung p4_dieukien_kenh / p4_dieukien): so FT dung rieng <ref> (ft4v) va <tag> (k04kenh) tren
  (a) cap natvi / naten fold 0: tep goc <-> ban app_* CO SAN trong natvi / naten (cung tep nguon, moc giu), BO cac nguon cua p4_dieukien (952);
  (b) vang dev: tep goc fold 0 qua rir_bank.npz (KHONG phai rir_bank_day ma FT-4v / k04 hoc), RNG crc32(id).
Diem dinh moi noi = max cot (ghep / xoa) trong +-0,1 s quanh moc; nguong = phan vi (1 - FPR) cua max ca tep tren am (nguyen_ban* goc + app), rieng tung mo hinh.
  .venv/bin/python experts/P4/n1011/k04_kenh/cong_k04.py --ref ft4v --tag k04kenh [--limit 40] [--out md]   -> rc 0 = DAT, 3 = TRUOT"""
from __future__ import annotations

import json
import os
import re
import sys
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["FT4_BANK"] = "rir_bank.npz"                                # vang dev: ngan hang KHAC rir_bank_day
import ft4k as K  # noqa: E402  (nap ft3 -> v6 he thong P0)

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

FTM, D, HT = K.FTM, K.F3.D, K.F3.HT
APP = ("app_zalo_tin_nhan", "app_goi_ghi_lai", "app_volte_ghi_cuoc_goi", "app_whatsapp_telegram")
KHO_APP = APP[:3]                                                      # 3 o hut cua T4.5 (whatsapp da dat)
KIND = re.compile(r"^(ghep_thay|ghep_chen|xoa_loi|nguyen_ban)(_ky|_vung|_vsasv)?$")
FPR = 0.02
COT = {1: 0, 2: 1}                                                     # lop joints -> cot chambo (0 ghep, 1 xoa)


def dev(limit: int) -> tuple[dict, dict]:
    """goc: id -> (wav, meta, lang); app: id_goc -> {cfg: wav}. Fold 0, khong lockbox, nguon ngoai p4_dieukien."""
    loai = {r["src"] for r in json.load(open(os.path.join(K.KHO, "data_labels", "v6", "p4_dieukien", "manifest.json"), encoding="utf-8"))}
    goc, app = {}, {}
    for s in ("natvi", "naten"):
        es = json.load(open(os.path.join(HT, "data_labels", "v6", s, "manifest.json"), encoding="utf-8"))
        for e in es:
            m = e["meta"]
            if (e["cfg"] in ("goc",) + APP and e.get("wav") and KIND.match(e["kind"]) and not m.get("lockbox") and not m.get("ngoai_pham_vi")
                    and D.person_fold(m) == 0 and e["src"] not in loai):
                w = os.path.normpath(os.path.join(D.V4, e["wav"]))
                if e["cfg"] == "goc":
                    goc[e["id"]] = (w, m, s[-2:])
                else:
                    app.setdefault(e["src"], {})[e["cfg"]] = w
    app = {i: v for i, v in app.items() if i in goc}
    if limit:
        keep = sorted(app)[:limit] + [i for i in sorted(goc) if "nguyen_ban" in i][:limit]
        goc = {i: goc[i] for i in keep if i in goc}
        app = {i: v for i, v in app.items() if i in goc}
    return goc, app


def diem(model, wav: np.ndarray) -> np.ndarray | None:
    import torch
    with torch.no_grad():
        p = FTM.infer_file(model, wav)
    if p is None or not np.isfinite(p).all():
        return None
    return np.stack([D.smooth(p[:, c]) for c in (1, 2)], 1)          # (T, 2): ghep, xoa


def nap(tag: str):
    import torch
    sd = torch.load(os.path.join(FTM.CDIR, f"ft_{tag}_f0.pt"), map_location="cpu", weights_only=True)
    m = FTM.FT(FTM.n_train_of(sd), FTM.T.N_CLS, FTM.rank_of(sd)).to(FTM.DEV).eval()
    assert not m.load_state_dict(sd, strict=False).unexpected_keys
    return m


def cham(tag: str, goc: dict, app: dict) -> dict:
    """{(id, ban)} -> (T, 2); ban = goc | vang | <cfg>."""
    import torch
    m, out = nap(tag), {}
    for i, (w, meta, _) in goc.items():
        y, _ = sf.read(w, dtype="float32")
        y = y.mean(1) if y.ndim > 1 else y
        out[(i, "goc")] = diem(m, y)
        out[(i, "vang")] = diem(m, K.vang(y, np.random.default_rng(zlib.crc32(i.encode()))))
        for c, wa in app.get(i, {}).items():
            z, _ = sf.read(wa, dtype="float32")
            out[(i, c)] = diem(m, z.mean(1) if z.ndim > 1 else z)
    del m
    torch.cuda.empty_cache()
    return out


def dinh(s: np.ndarray, t: float, c: int) -> float:
    a = max(0, int((t - 0.1) / D.DT)); b = int((t + 0.1) / D.DT) + 1
    return float(s[a:b, c].max()) if b > a and a < len(s) else 0.0


def thong_ke(S: dict, goc: dict, app: dict) -> dict:
    """lang -> so lieu; cot ghep / xoa; TPR tai nguong FPR tren am (goc + app nguyen_ban*)."""
    r = {}
    for lang in ("vi", "en"):
        ids = [i for i in goc if goc[i][2] == lang]
        neg = [i for i in ids if "nguyen_ban" in i]
        for cls, c in COT.items():
            am = [S[(i, b)][:, c].max() for i in neg for b in ("goc", *app.get(i, {})) if S.get((i, b)) is not None]
            thr = float(np.quantile(am, 1 - FPR)) if am else 1.0
            ev = [(i, t) for i in ids if "nguyen_ban" not in i for t, k in D.joints(goc[i][1]) if k == cls]
            row = {"thr": thr, "n_am": len(am)}
            for b in ("goc", "vang"):
                v = [dinh(S[(i, b)], t, c) for i, t in ev if S.get((i, b)) is not None]
                row[b] = (float(np.mean(np.array(v) >= thr)) if v else float("nan"), len(v))
            pg, pa, dl = [], [], []                                    # cap goc <-> 3 app kho, cung nguon
            for i, t in ev:
                for b in KHO_APP:
                    if b in app.get(i, {}) and S.get((i, b)) is not None and S.get((i, "goc")) is not None:
                        g, a = dinh(S[(i, "goc")], t, c), dinh(S[(i, b)], t, c)
                        pg.append(g >= thr); pa.append(a >= thr)
                        lg = lambda p: np.log(max(p, 1e-4) / max(1 - p, 1e-4))     # noqa: E731
                        dl.append(lg(a) - lg(g))
            row["cap"] = (float(np.mean(pg)) if pg else float("nan"), float(np.mean(pa)) if pa else float("nan"), len(pg))
            row["dlogit"] = float(np.median(dl)) if dl else float("nan")
            r[(lang, cls)] = row
    return r


def xet(R: dict, B: dict) -> tuple[bool, list]:
    """luat cong (co dinh truoc khi chay): 3 o dich (vi ghep, vi xoa, en xoa) ti le app/goc tang TB >= +0,08, khong o nao lui > 0,05;
    TPR goc moi o >= ref - 1 SE; TPR vang moi ngon ngu (gop ghep + xoa) >= ref - 1 SE."""
    ly, ok = [], True
    rat = lambda x: x["cap"][1] / x["cap"][0] if x["cap"][0] > 0 else float("nan")   # noqa: E731
    d = [rat(R[k]) - rat(B[k]) for k in (("vi", 1), ("vi", 2), ("en", 2))]
    if not (np.nanmean(d) >= 0.08 and min(d) >= -0.05):
        ok = False; ly.append(f"ti le app/goc 3 o dich: Δ {', '.join(f'{x:+.3f}' for x in d)} (can TB ≥ +0,08, min ≥ −0,05)")
    for k in R:
        p, n = B[k]["goc"]
        se = np.sqrt(max(p * (1 - p), 1e-4) / max(n, 1))
        if R[k]["goc"][0] < p - se:
            ok = False; ly.append(f"TPR goc {k}: {R[k]['goc'][0]:.3f} < ref {p:.3f} − SE {se:.3f}")
    for lang in ("vi", "en"):
        ks = [k for k in R if k[0] == lang]
        n = sum(B[k]["vang"][1] for k in ks)
        pb = sum(B[k]["vang"][0] * B[k]["vang"][1] for k in ks) / max(n, 1)
        pr = sum(R[k]["vang"][0] * R[k]["vang"][1] for k in ks) / max(n, 1)
        se = np.sqrt(max(pb * (1 - pb), 1e-4) / max(n, 1))
        if pr < pb - se:
            ok = False; ly.append(f"TPR vang {lang}: {pr:.3f} < ref {pb:.3f} − SE {se:.3f}")
    return ok, ly


def bang(tag: str, R: dict) -> list:
    L = [f"| {tag} | thr | TPR goc (n) | TPR vang rir_bank (n) | cặp: goc → 3 app khó (n) | × app/goc | Δlogit trung vị |", "|---|---|---|---|---|---|---|"]
    for (lang, cls), x in R.items():
        g, a, n = x["cap"]
        L.append(f"| {lang} {'ghép' if cls == 1 else 'xoá'} | {x['thr']:.3f} | {x['goc'][0]:.3f} ({x['goc'][1]}) | {x['vang'][0]:.3f} ({x['vang'][1]}) | "
                 f"{g:.3f} → {a:.3f} ({n}) | {a / g if g else float('nan'):.2f} | {x['dlogit']:+.2f} |")
    return L


def main(ref: str, tag: str, limit: int, out: str) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    FTM.cap_gpu_memory()
    FTM.T.set_regions(2)
    goc, app = dev(limit)
    print(f"dev fold 0: {len(goc)} tep goc, {len(app)} co ban app, {sum(len(v) for v in app.values())} ban app", flush=True)
    B, R = thong_ke(cham(ref, goc, app), goc, app), thong_ke(cham(tag, goc, app), goc, app)
    ok, ly = xet(R, B)
    r = {k: 1 - R[k]["dlogit"] / B[k]["dlogit"] if B[k]["dlogit"] < 0 else float("nan") for k in R}
    L = [f"## Cổng fold 0 — {tag} vs {ref} (dev riêng, FPR {FPR:.0%} trên âm goc + app; không dùng p4_dieukien / p4_dieukien_kenh)", "",
         f"dev: {len(goc)} tệp goc fold 0 (nguồn ngoài 952 nguồn p4_dieukien), {sum(len(v) for v in app.values())} bản app_* có sẵn trong natvi / naten.", "",
         *bang(ref, B), "", *bang(tag, R), "",
         "r = 1 − Δlogit_tag / Δlogit_ref: " + ", ".join(f"{k[0]} {'ghép' if k[1] == 1 else 'xoá'} {v:+.2f}" for k, v in r.items()), "",
         f"**Cổng: {'ĐẠT' if ok else 'TRƯỢT'}**" + ("" if ok else " — " + "; ".join(ly))]
    print("\n".join(L), flush=True)
    if out:
        with open(out, "a", encoding="utf-8") as f:
            f.write("\n" + "\n".join(L) + "\n")
    return 0 if ok else 3


if __name__ == "__main__":
    import argparse
    a = argparse.ArgumentParser()
    a.add_argument("--ref", default="ft4v")
    a.add_argument("--tag", default="k04kenh")
    a.add_argument("--limit", type=int, default=0)
    a.add_argument("--out", default="")
    a = a.parse_args()
    sys.exit(main(a.ref, a.tag, a.limit, a.out))
