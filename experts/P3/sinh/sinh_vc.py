# -*- coding: utf-8 -*-
"""Sinh bo `p3vc` — CHUYEN GIONG AI (02_giong_*, op doi_giong_ai) ca tep va mot doan, vi + en (PHU_DU_LIEU muc 6: «chuyen giong AI tieng Anh
dang thieu»), bang mo hinh cong khai cua coqui-tts 0.27.5 tren GPU: FreeVC24, OpenVoice v2 (DA THAY), OpenVoice v1 (GIU KIN, meta.giu_kin).
KHONG dung knnvc (de danh cho tap khoa). Khong sua ma cua P5 (v6/tts_multi) — bo rieng cua P3; P5 co the gop vao vcmulti.

Chinh sach nhai giong (PHU_DU_LIEU muc 1.8): nguoi nguon A va nguoi dich B deu thuoc kho nghien cuu (vi: vox; en: voxp, edacc, ami; B khong
duoc la nguoi khong ro danh tinh `voxp:None`), KHONG
celeb / vss / vsasv; B khac A, CUNG fold va cung ngon ngu voi A (khong ro ri fold); giong tham chieu = mot ban ghi KHAC cua B; moi nguoi dich
<= 6 % so tep cua bo moi ngon ngu. meta.person = A (loi noi), edits[].target_person / ref_person / ref_file = B (kiem ro ri, lockbox).
Moi A: 1 tep ca tep (02_giong_toan_cuc) + 1 tep mot doan (02_giong_cuc_bo: ghep doan da chuyen giong vao ban goc, 1-2 doan, chuyen tiep
cung / vua / mem). Dieu kien sau khi sua: 30 % them on 15-25 dB. QC: do dai ra / vao (ti_le_do_dai), vc_ok = |1 - ti le| <= 0,03 va
khong cam lang.
Ra: data_labels/v6/p3vc/manifest.json + <kind>/<id>.wav.  CLI: python experts/P3/sinh/sinh_vc.py [--n-en 150] [--seed 2]   ·   selftest"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

import sinh_doi_chung_nen as G  # noqa: E402

SR = 16000
PREFIX = "v6p3vc"
ENGINES = {"freevc24": "voice_conversion_models/multilingual/vctk/freevc24",
           "openvoice_v2": "voice_conversion_models/multilingual/multi-dataset/openvoice_v2",
           "openvoice_v1": "voice_conversion_models/multilingual/multi-dataset/openvoice_v1"}
SEEN, HELD = ("freevc24", "openvoice_v2"), ("openvoice_v1",)
OK_SRC = {"vi": {"vox"}, "en": {"voxp", "edacc", "ami"}}


def plan_pairs(cands: dict, n_per_lang: dict, rng: np.random.Generator, cap_frac: float = 0.05, lap: dict | None = None,
               targets: dict | None = None) -> list:
    """cands {lang: [(id, path, meta, fold)]} -> [(A, B_ref, lang, lan)] voi B khac nguoi, cung fold. Moi A dung `lap[lang]` lan (nguoi dich
    khac nhau). Tran nhai giong: moi nguoi dich <= cap_frac x so tep THAT SINH (2 tep / cap) — lap lai toi khi on dinh (ham thuan)."""
    lap = lap or {}
    out = []
    for lg, lst in cands.items():
        a_list = list(lst)
        rng.shuffle(a_list)
        a_list = a_list[:n_per_lang.get(lg, len(a_list))]
        pairs = []
        used = Counter()
        n_plan = 2 * len(a_list) * lap.get(lg, 1)
        for k in range(lap.get(lg, 1)):
            for a in a_list:
                cap = max(1, int(cap_frac * n_plan))
                done = {b[2].get("person") for aa, b, _, _ in pairs if aa[0] == a[0]}
                pool = [b for b in (targets or {}).get(lg, lst) if b[3] == a[3] and b[2].get("person") != a[2].get("person")
                        and b[2].get("person") not in done
                        and not str(b[2].get("person")).endswith(":None")        # nguoi dich phai ro danh tinh (tham chieu = ban ghi khac CUNG nguoi)
                        and used[b[2].get("person")] + 2 <= cap]
                if pool:
                    b = pool[int(rng.integers(len(pool)))]
                    used[b[2].get("person")] += 2
                    pairs.append((a, b, lg, k))
        cap = max(1, int(cap_frac * 2 * len(pairs)))           # tran theo so tep that sinh: bo cap thua neu can
        cnt, keep = Counter(), []
        for a, b, l, k in pairs:
            if cnt[b[2].get("person")] + 2 <= cap:
                cnt[b[2].get("person")] += 2
                keep.append((a, b, l, k))
        out += keep
    return out


def resample16(y: np.ndarray, sr: int) -> np.ndarray:
    from scipy.signal import resample_poly
    g = np.gcd(int(sr), SR)
    return resample_poly(np.asarray(y, np.float64), SR // g, int(sr) // g).astype(np.float32)


def fit_len(y: np.ndarray, n: int) -> np.ndarray:
    return y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-en", type=int, default=150)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(BASE, "data_labels", "v6", "p3vc"))
    ap.add_argument("--ngon-ngu", nargs="+", default=["vi", "en"])
    ap.add_argument("--vi-dich", default="", help="vivos: nguoi dich tieng Viet lay tu kho VIVOS da giai nen o .tmp_v6/nguon/vivos")
    a = ap.parse_args()
    import torch
    import transformers.pytorch_utils as pu
    if not hasattr(pu, "isin_mps_friendly"):
        pu.isin_mps_friendly = torch.isin                        # vá luc chay: coqui-tts 0.27.5 goi ham da bo o transformers 5.x
    from TTS.api import TTS
    from v6.boundary import detect as D
    t0 = time.time()
    items = D.load_items()
    man = {}
    for s in ("natvi", "naten"):
        for e in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            man[e["id"]] = e
    cands = {"vi": [], "en": []}
    for i, it in items.items():
        lg = "en" if it["set"] == "v6naten" else "vi" if it["set"] == "v6natvi" else None
        m = it["meta"]
        if lg and it["cfg"] == "goc" and it["real"] and it["kind"].startswith("nguyen_ban") and i in man and str(m.get("source")) in OK_SRC[lg] \
                and i not in G.TRUNG_LAP:
            p = os.path.normpath(os.path.join(G.V4, man[i]["wav"]))
            if os.path.exists(p):
                cands[lg].append((i, p, {**m, "lang": lg}, it["fold"]))
    cands = {k: v for k, v in cands.items() if k in a.ngon_ngu}
    targets = {}
    if a.vi_dich == "vivos":
        import glob
        vb = []
        for w in sorted(glob.glob(os.path.join(BASE, ".tmp_v6", "nguon", "vivos", "**", "*.wav"), recursive=True)):
            spk = os.path.basename(os.path.dirname(w))
            m = {"person": f"vivos:{spk}", "speaker": f"vivos:{spk}", "source": "vivos", "lang": "vi"}
            vb.append((f"vivos_{os.path.basename(w)[:-4]}", w, m, D.person_fold(m)))
        targets["vi"] = vb
        print(f"nguoi dich VIVOS: {len({b[2]['person'] for b in vb})} nguoi, {len(vb)} cau", flush=True)
    rng = np.random.default_rng(a.seed)
    pairs = plan_pairs(cands, {"en": a.n_en}, rng, lap={"vi": 2}, targets=targets)
    print(f"ung vien vi {len(cands.get('vi', []))} / en {len(cands.get('en', []))} · {len(pairs)} cap · {time.time() - t0:.0f}s", flush=True)
    models = {k: TTS(v, progress_bar=False).to("cuda" if torch.cuda.is_available() else "cpu") for k, v in ENGINES.items()}
    out_sr = {k: int(getattr(getattr(m, "voice_converter", None), "output_sample_rate", 0) or (24000 if k == "freevc24" else 22050))
              for k, m in models.items()}
    recs, loi = [], []
    for n, (A, B, lg, lan) in enumerate(pairs):
        i, p, meta, fold = A
        r = np.random.default_rng(zlib.crc32(f"vc{a.seed}:{i}:{lan}".encode()))
        x = G.read_wav(p)
        e_db = G.frame_db(x)
        engs = [str(r.choice(HELD)) if r.random() < 0.2 else str(r.choice(SEEN)) for _ in range(2)]
        for sc, eng in zip(("ca_tep", "doan"), engs):
            try:
                y = resample16(models[eng].voice_conversion(source_wav=p, target_wav=B[1]), out_sr[eng])
                ratio = len(y) / len(x)
                y = fit_len(y, len(x))
                link = {"vc_engine": eng, "tool": f"coqui-tts 0.27.5 {eng}", "tool_group": eng, "op": "doi_giong_ai",
                        "target_person": B[2].get("person"), "ref_person": B[2].get("person"), "ref_file": B[0], "giu_kin": eng in HELD,
                        "ti_le_do_dai": round(ratio, 4), "vc_ok": bool(abs(1 - ratio) <= 0.03 and float(np.abs(y).max()) > 1e-3)}
                if sc == "ca_tep":
                    out, kind = y, "giong_toan_cuc"
                    es = [{"level2": "02_giong_toan_cuc", "kind": "global", **link}]
                    extra = {}
                else:
                    style = str(r.choice(["cung", "vua", "mem"], p=[0.3, 0.4, 0.3]))
                    fade = 5.0 if style == "cung" else float(r.uniform(20, 40)) if style == "vua" else float(r.uniform(60, 120))
                    segs = G.choose_segments(len(x) / SR, r, e_db, snap=style != "cung")
                    if not segs:
                        continue
                    out, kind = G.splice(x, y, segs, fade), "giong_cuc_bo"
                    es = [{"level2": "02_giong_cuc_bo", "kind": "segment", "start": s0, "end": s1, "fade_ms": round(fade, 1), **link} for s0, s1 in segs]
                    extra = {k: v for k, v in {"muc_che_giau": {"cung": "vung", "vua": None, "mem": "ky"}[style],
                                               "thu_thuat": [f"chuyen_tiep_{int(fade)}ms"] + ([] if style == "cung" else ["bien_o_khoang_lang"])}.items()
                             if v is not None}
                dk = {}
                if r.random() < 0.3:
                    snr = float(r.choice([15, 20, 25]))
                    out = G.add_noise(out, G.colored_noise(len(out), float(r.choice([0.0, 1.0, 2.0])), r), snr)
                    dk["snr_db"] = snr
                pk = float(np.abs(out).max())
                out = out * (0.95 / pk) if pk > 0.95 else out
                rid = f"{PREFIX}_{'t' if sc == 'ca_tep' else 'c'}{eng}{lan}{'v' if B[2].get('source') == 'vivos' else ''}_{i}"
                G.write_wav(os.path.join(a.out, kind, rid + ".wav"), out)
                extra.update({"tao_boi": "P3 sinh_vc v1", "target": {"person": B[2].get("person")}})
                recs.append(G.record(rid, kind, meta, i, i, es, [], dk, extra, bo="p3vc"))
            except Exception as ex:                                                   # noqa: BLE001
                loi.append(f"{i}/{sc}/{eng}: {ex!r}"[:200])
        if (n + 1) % 50 == 0:
            print(f"  {n + 1}/{len(pairs)} cap · {time.time() - t0:.0f}s", flush=True)
    mp = os.path.join(a.out, "manifest.json")
    if set(a.ngon_ngu) != {"vi", "en"} and os.path.exists(mp):           # chi sinh mot phan ngon ngu: gop vao manifest dang co
        cu = [q for q in json.load(open(mp, encoding="utf-8")) if q["meta"]["lang"] not in a.ngon_ngu]
        recs = cu + recs
    recs.sort(key=lambda q: q["id"])
    json.dump(recs, open(mp, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print(f"xong: {len(recs)} ban ghi, {len(loi)} loi {loi[:3]} · {time.time() - t0:.0f}s -> {a.out}", flush=True)


def selftest() -> None:
    rng = np.random.default_rng(0)
    c = {"en": [(f"a{k}", "p", {"person": f"voxp:{k % 40}"}, 0) for k in range(80)] + [("z", "p", {"person": "voxp:None"}, 0)]}
    pr = plan_pairs(c, {}, rng)
    assert pr and all(A[3] == B[3] and A[2]["person"] != B[2]["person"] for A, B, _, _ in pr)
    assert all(not str(B[2]["person"]).endswith(":None") for _, B, _, _ in pr)
    cnt = Counter(B[2]["person"] for _, B, _, _ in pr)
    assert max(cnt.values()) * 2 / (2 * len(pr)) <= 0.06, (max(cnt.values()), len(pr))
    y = resample16(np.zeros(24000, np.float32), 24000)
    assert len(y) == 16000 and len(fit_len(y, 100)) == 100
    print("sinh_vc selftest dat")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        selftest()
    else:
        main()
