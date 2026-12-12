# -*- coding: utf-8 -*-
"""GEM_C PP7 buoc 0 (BAO_GEM_C.md): ti so giu vet qua chuoi VoIP mo phong (Gemini simulate_voip_chain_numpy, nguyen ban) cua HE THONG HIEN TAI.
  sel                 (CPU, kho) mau OOF natvi (khong VSS) / naten cfg goc, khong host chi cham: moi ngon ngu N thay (ghep_thay*), N xoa (xoa_loi*), N that
                      (nguyen_ban*), chon theo md5(id) -> cache/n1211_gem_c/pp7/ds.json
  voip                (CPU) ban qua T_VoIP (rng hat md5(id), Opus-SILK 14 kbps) -> pp7/wav/<id>.wav; kiem tre (xcorr) so ban sach
  (p0 BO 11/12 23:40: FT-2 theo fold cua P0 da xoa 18/11 -> khong tai lap fuse1 P0 fold k cho ban VoIP; fuse1 = OOF fuse1 BAN SACH cho ca hai ban:
   chi phan P0 giu sach, moi thanh phan P4 (ft4 / ft2 / verify / z / TR3 / bg / H6 / LoRA / luoi) chay tren am VoIP -> ti so la CAN TREN cua he thong)
  cham --shard j --nshard m (GPU nhe + CPU) goi p4_ghep_xoa_v1 (snapshot goi/, bo = BO_HT = ban 1.2.0) score_file(fold nguoi noi) -> pp7/cot_<j>.pkl {id|c/v: (T, 2) f16}
  bao                 (CPU) tau = phan vi 98 % (hang 3 / 150) max-tep tren 3N tep that SACH cua chinh duong cham nay theo (ngon ngu, cot) (sua 11/12 23:55, truoc so:
                      OOF goi 30/11 khong co luoi -> lech thang do);
                      bat moc = max cot trong +-0,5 s >= tau; ti so = bat VoIP / bat sach; them tep that bi bao (sach / VoIP)"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import sys
import time

import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
CD = os.path.join(KHO, "experts", "P4", "cache", "n1211_gem_c", "pp7"); WAV = os.path.join(CD, "wav"); DS = os.path.join(CD, "ds.json")
N = int(os.environ.get("PP7_N", "50")); Q_TAU = 0.98; BO_HT = ("mep", "w6_1", "w4", "g6"); HW = 25; DT = 0.02
CMD = sys.argv[1]; ARG = dict(zip(sys.argv[2::2], sys.argv[3::2])); sys.argv = sys.argv[:1]
md5 = lambda s: int(hashlib.md5(s.encode()).hexdigest()[:8], 16)  # noqa: E731


def sel():
    sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1118", "b2"))
    from experts.P4 import common as C
    from v6.boundary import detect as D
    import b2
    items = C.items_nat(); cam = b2.host_cam(); out = []
    for lg, st in (("vi", "v6natvi"), ("en", "v6naten")):
        pool = {"thay": [], "xoa": [], "that": []}
        for i, it in items.items():
            m = it["meta"]
            if it["set"] != st or it.get("cfg") != "goc" or not it.get("wav") or m.get("giu_kin") or i in cam or str(m.get("source")) == "vss":
                continue
            g, x = C.joints2(m); k = it["kind"]
            nh = "thay" if k.startswith("ghep_thay") and g and not x else "xoa" if k.startswith("xoa_loi") and x and not g else "that" if it["real"] and k.startswith("nguyen_ban") else None
            if nh:
                pool[nh].append({"id": i, "wav": it["wav"], "lang": lg, "fold": int(D.person_fold(m)), "nhom": nh, "g": list(map(float, g)), "x": list(map(float, x))})
        for nh, v in pool.items():                                          # tep that: 3N ban sach (dat tau), N dau co them ban VoIP
            v = sorted(v, key=lambda r: md5(r["id"]))[:3 * N if nh == "that" else N]
            for k, r in enumerate(v):
                r["voip"] = k < N
            out += v; print(lg, nh, "->", len(v), flush=True)
    os.makedirs(CD, exist_ok=True); json.dump(out, open(DS, "w"), ensure_ascii=False, indent=0); print(len(out), "->", DS)


def voip():
    import soundfile as sf
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1211", "gem", "goc"))
    from step0_pp7_voip_app_invariance import simulate_voip_chain_numpy as V
    os.makedirs(WAV, exist_ok=True); R = [r for r in json.load(open(DS)) if r["voip"]]; lag = []; t0 = time.time()
    for k, r in enumerate(R):
        x, sr = sf.read(r["wav"], dtype="float32"); assert sr == 16000; x = x.mean(1) if x.ndim > 1 else x
        y = V(x, 16000, "opus_voip", 0.02, np.random.default_rng(md5(r["id"])))
        y = y[max(len(y) - len(x), 0):]                                     # Opus tra them 69 mau o DAU (tre 4,3 ms, do 11/12) -> cat dau cho thang hang
        y = np.pad(y, (0, max(0, len(x) - len(y))))[:len(x)].astype(np.float32)
        if k < 40:                                                          # tre: xcorr +-1000 mau tren 4 s giua tep
            a = len(x) // 2 - 32000; s = x[max(a, 0):a + 64000]; best = max(range(-1000, 1001, 4), key=lambda d: float(np.dot(s, np.roll(y, -d)[max(a, 0):a + 64000])))
            lag.append(best)
        p = os.path.join(WAV, r["id"] + ".wav"); sf.write(p + ".tmp.wav", np.clip(y, -1, 1), 16000, subtype="PCM_16"); os.replace(p + ".tmp.wav", p)
    print(f"voip: {len(R)} tep, {time.time() - t0:.0f}s; tre (mau, 40 tep dau): trung vi {np.median(lag)}, min {min(lag)}, max {max(lag)}", flush=True)


def keys(j, m):
    R = json.load(open(DS)); R = [r for k, r in enumerate(R) if k % m == j]
    return sorted([(r, v) for r in R for v in (("c", "v") if r["voip"] else ("c",))], key=lambda q: (q[0]["fold"], q[0]["id"], q[1]))


def wavp(r, v):
    return r["wav"] if v == "c" else os.path.join(WAV, r["id"] + ".wav")


def p0():
    sys.path.insert(0, os.path.join(KHO, "experts", "P4"))
    import trich_khung as TK
    j, m = int(ARG["--shard"]), int(ARG["--nshard"]); TK.GPU = True
    P, D = TK.nap_he_thong(2); out = {}; t0 = time.time(); fcur = None
    for r, v in keys(j, m):
        if r["fold"] != fcur:
            TK.doi_fold(P, r["fold"]); fcur = r["fold"]
        _, pb = TK.cham(P, TK.doc_wav(wavp(r, v))); out[f"{r['id']}|{v}"] = pb
    p = os.path.join(CD, f"f1_{j}.pkl"); pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p); print(f"p0 shard {j}: {len(out)}, {time.time() - t0:.0f}s -> {p}")


def cham():
    import importlib.util
    sp = importlib.util.spec_from_file_location("gem_goi_score", os.path.join(KHO, "experts", "P4", "n1211", "gem", "c", "goi", "score.py"))
    SC = importlib.util.module_from_spec(sp); sys.modules["gem_goi_score"] = SC; sp.loader.exec_module(SC)
    sys.path.insert(0, KHO)
    from experts.P4 import common as C
    j, m = int(ARG["--shard"]), int(ARG["--nshard"]); F1 = C.fuse1()
    p = os.path.join(CD, f"cot_{j}.pkl"); out = pickle.load(open(p, "rb")) if os.path.exists(p) else {}; t0 = time.time(); am = 0.0
    for n, (r, v) in enumerate(keys(j, m)):
        k = f"{r['id']}|{v}"
        if k in out:
            continue
        x = SC.S.doc_wav(wavp(r, v)); am += len(x) / 16000
        o = SC.score_file(x, {"fuse1": F1[r["id"]], "lang": r["lang"]}, fold=r["fold"], dev="cuda", bo=BO_HT)
        out[k] = np.stack([o["ghep"], o["xoa"]], 1).astype(np.float16)
        if n % 20 == 0:
            pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
            print(f"  {n}: {len(out)} xong, {am:.0f} s am, {time.time() - t0:.0f}s", flush=True)
    pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p); print(f"cham shard {j}: {len(out)} -> {p}, {time.time() - t0:.0f}s")


def bat(c, js, tau):
    c = np.asarray(c, np.float32); return [bool(c[max(int(t / DT) - HW, 0):int(t / DT) + HW + 1].max() >= tau) for t in js]


def bao():
    R = json.load(open(DS)); O = {}
    for q in range(int(ARG.get("--nshard", "2"))):
        O.update(pickle.load(open(os.path.join(CD, f"cot_{q}.pkl"), "rb")))
    sys.path.insert(0, KHO)
    from experts.P4 import common as C
    items = C.items_nat(); G = pickle.load(open(os.path.join(KHO, "experts", "P4", "p4_ghep_xoa_v1", "oof_p4_ghep_xoa_v1.pkl"), "rb")); TAU = {}
    for lg in ("vi", "en"):
        that = [r for r in R if r["lang"] == lg and r["nhom"] == "that" and f"{r['id']}|c" in O]
        for c in (0, 1):
            TAU[lg, c] = float(np.quantile([float(O[f"{r['id']}|c"][:, c].max()) for r in that], Q_TAU, method="higher"))
        print(lg, "tep that sach dat tau:", len(that), flush=True)
    L = ["| lg | loại | tệp | mốc | τ | bắt sạch | bắt VoIP | tỉ số |", "|---|---|---|---|---|---|---|---|"]; tong = {}
    for lg in ("vi", "en"):
        for nh, c, jk in (("thay", 0, "g"), ("xoa", 1, "x")):
            rr = [r for r in R if r["lang"] == lg and r["nhom"] == nh and f"{r['id']}|c" in O and f"{r['id']}|v" in O]
            bc = [b for r in rr for b in bat(O[f"{r['id']}|c"][:, c], r[jk], TAU[lg, c])]; bv = [b for r in rr for b in bat(O[f"{r['id']}|v"][:, c], r[jk], TAU[lg, c])]
            tong.setdefault(nh, [0, 0]); tong[nh][0] += sum(bc); tong[nh][1] += sum(bv)
            L.append(f"| {lg} | {nh} | {len(rr)} | {len(bc)} | {TAU[lg, c]:.3f} | {sum(bc)} ({np.mean(bc):.3f}) | {sum(bv)} ({np.mean(bv):.3f}) | {sum(bv) / max(sum(bc), 1):.3f} |")
    for nh, (a, b) in tong.items():
        L.append(f"| vi + en | {nh} | | | | {a} | {b} | **{b / max(a, 1):.3f}** |")
    L += ["", "| lg | tệp thật | báo sạch (ghép / xoá) | báo VoIP (ghép / xoá) |", "|---|---|---|---|"]
    for lg in ("vi", "en"):
        rr = [r for r in R if r["lang"] == lg and r["nhom"] == "that" and r["voip"] and f"{r['id']}|c" in O and f"{r['id']}|v" in O]
        f = lambda v, c: sum(float(O[f"{r['id']}|{v}"][:, c].max()) >= TAU[lg, c] for r in rr)  # noqa: E731
        L.append(f"| {lg} | {len(rr)} | {f('c', 0)} / {f('c', 1)} | {f('v', 0)} / {f('v', 1)} |")
    dd = []                                                                   # hieu chuan: max ban sach cua ta vs OOF goi cung tep
    for r in R:
        k = f"{r['id']}|c"
        if k in O and r["id"] in G:
            g = np.asarray(G[r["id"]], np.float32); o = O[k].astype(np.float32); dd.append([abs(float(o[:, c].max()) - float(g[:, c].max())) for c in (0, 1)])
    dd = np.array(dd); L += ["", f"Hiệu chuẩn bản sạch (score_file fold, BO {BO_HT}) vs OOF gói: |Δ max-tệp| trung vị ghép {np.median(dd[:, 0]):.3f} / xoá {np.median(dd[:, 1]):.3f}; p90 {np.percentile(dd[:, 0], 90):.3f} / {np.percentile(dd[:, 1], 90):.3f} ({len(dd)} tệp)"]
    s = "\n".join(L); print(s); open(os.path.join(CD, "bao.md"), "w", encoding="utf-8").write(s + "\n")


if __name__ == "__main__":
    {"sel": sel, "voip": voip, "p0": p0, "cham": cham, "bao": bao}[CMD]()
