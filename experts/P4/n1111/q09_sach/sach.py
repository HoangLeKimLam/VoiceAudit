# -*- coding: utf-8 -*-
"""q09_sach (Long duyet 12/11 «fix VLSP, FOSD»): dung bo CHAM SACH p4_that_ngoai_vlsp2 / _fosd2 — khong sua / xoa bo cu.
Tep giu lai: giong KHONG trung tep hoc cung nguon (p4_hoc_am_ngoai; p4_hoc_ft3 / p4_hoc_vangsau lay host / donor tu day — kiem trong `dung`)
o nguong tau_N cua q09 (phan vi cos cap khac nguoi CV vi o 1 - 0,01 / N_hoc). Thu tu uu tien: tep bo cu (thu tu manifest cu), roi phan kho
CHUA dung (VoiceAudit_dl/e4_ngoai/raw, xao Random(11)). <= 2 tep / cum giong: gom average-linkage ECAPA, cos >= tau1 (FAR 1 % CV);
neu < 120 tep thi lui ve tau01 (dat truoc). Dinh dang nhu e4_that_ngoai.dung (3-20 s, sr goc >= 16 kHz, 16 kHz mono, CC BY 4.0).
  emb  --src vlsp|fosd [--cap N]  : ECAPA (speechbrain/spkrec-ecapa-voxceleb, Apache-2.0) tren GPU cho phan kho chua dung + kiem GPU~CPU
  dung --src vlsp|fosd            : chon + ghi data_labels/v6/p4_that_ngoai_<src>2/ (manifest, README, nguyen_ban/*.wav) + bang chon
  selftest"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, ROOT)
from experts.P4.n1111.q09_dulieu_vi import nguoinoi as Q9  # noqa: E402  (chi dung ham, khong sua)

V6 = os.path.join(ROOT, "data_labels", "v6")
RAW = os.path.join(os.path.dirname(ROOT), "VoiceAudit_dl", "e4_ngoai", "raw")
Q9C = os.path.join(ROOT, "experts", "P4", "cache", "n1111_q09_dulieu_vi")
CD = os.path.join(ROOT, "experts", "P4", "cache", "n1111_q09_sach")
SRC = {"vlsp": ["vlsp_0.parquet", "vlsp_1.parquet", "vlsp_2.parquet"], "fosd": ["fosd_0.parquet", "fosd_1.parquet"]}
LIC = {"vlsp": ("CC-BY-4.0", "https://huggingface.co/datasets/doof-ferb/vlsp2020_vinai_100h", "wav"),
       "fosd": ("CC-BY-4.0", "https://huggingface.co/datasets/doof-ferb/fpt_fosd", "mp3")}
N, CAP_CUM, MIN_OK = 150, 2, 120


def da_dung() -> set:
    """moi khoa '<src>:<md5 12>' VLSP / FOSD da xuat hien trong bat ky manifest data_labels/v6 nao (bo thu muc '_')."""
    pat, out = re.compile(r"(vlsp|fosd)[:_]([0-9a-f]{12})"), set()
    for n in os.listdir(V6):
        f = os.path.join(V6, n, "manifest.json")
        if not n.startswith("_") and os.path.exists(f):
            out |= {m.group(1) + ":" + m.group(2) for m in pat.finditer(open(f, encoding="utf-8").read())}
    return out


def hang(src: str):
    """(file, row, bytes) moi dong cua kho nguon, xao Random(11) co dinh."""
    import pyarrow.parquet as pq
    rows = []
    for f in SRC[src]:
        p = pq.ParquetFile(os.path.join(RAW, f)); k = 0
        for b in p.iter_batches(batch_size=256, columns=["audio"]):
            for r in b.to_pylist():
                rows.append((f, k, r["audio"]["bytes"])); k += 1
    random.Random(11).shuffle(rows)
    return rows


def cat8(w: np.ndarray) -> np.ndarray:
    """cat <= 8 s giua tep nhu nguoinoi.doc (ham thuan)."""
    n = int(Q9.MAX_S * Q9.SR)
    if len(w) > n:
        a = (len(w) - n) // 2; w = w[a:a + n]
    return w


def mo_hinh(dev: str):
    import torch
    from huggingface_hub import hf_hub_download
    from speechbrain.lobes.features import Fbank
    from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
    from speechbrain.processing.features import InputNormalization
    m = ECAPA_TDNN(input_size=80, channels=[1024, 1024, 1024, 1024, 3072], kernel_sizes=[5, 3, 3, 3, 1],
                   dilations=[1, 2, 3, 4, 1], attention_channels=128, lin_neurons=192)
    m.load_state_dict(torch.load(hf_hub_download("speechbrain/spkrec-ecapa-voxceleb", "embedding_model.ckpt"), map_location="cpu"))
    m.eval().to(dev)
    fb, nm = Fbank(n_mels=80).to(dev), InputNormalization(norm_type="sentence", std_norm=False).to(dev)

    def f(w: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            x = torch.tensor(w, dtype=torch.float32, device=dev)[None]; ln = torch.ones(1, device=dev)
            e = m(nm(fb(x), ln), ln)[0, 0].cpu().numpy()
        return e / (np.linalg.norm(e) + 1e-9)
    return f


def emb(a) -> None:
    import torch
    from experts.P4.e4_that_ngoai import sr_goc, ve16k
    os.makedirs(CD, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    f = mo_hinh(dev); t0 = time.time()
    # kiem GPU ~ CPU: tep bo cu cung nguon da co embedding CPU trong cache q09
    Eg, Mg = Q9.lay([os.path.join(Q9C, f"emb_ngoai_{k}.npz") for k in range(5)])
    ko = [k for k, m in enumerate(Mg) if m["bo"] == f"p4_that_ngoai_{a.src}"]
    d = np.array([float(f(Q9.doc(Mg[k]["wav"])) @ Eg[k]) for k in ko])
    print(f"kiem GPU~CPU ({dev}) {len(ko)} tep bo cu: cos min {d.min():.5f} TB {d.mean():.5f}", flush=True)
    dung_ = da_dung(); rows = hang(a.src)
    E, K, FI, RI, SRS, DUR = [], [], [], [], [], []
    bo = {"trung": 0, "sr": 0, "dai": 0}
    for n, (fi, ri, b) in enumerate(rows):
        if len(E) >= a.cap:
            break
        k = hashlib.md5(b).hexdigest()[:12]
        if f"{a.src}:{k}" in dung_:
            bo["trung"] += 1; continue
        sr = sr_goc(b)
        if sr < 16000:
            bo["sr"] += 1; continue
        x = ve16k(b)
        if not 3.0 <= len(x) / 16000 <= 20.0:
            bo["dai"] += 1; continue
        E.append(f(cat8(x))); K.append(k); FI.append(fi); RI.append(ri); SRS.append(sr); DUR.append(len(x) / 16000)
        if len(E) % 500 == 0:
            print(f"  {len(E)} tep / {n + 1} dong, {time.time() - t0:.0f} s", flush=True)
    out = os.path.join(CD, f"emb_kho_{a.src}.npz")
    np.savez(out + ".tam.npz", E=np.array(E, np.float32), key=np.array(K), tep=np.array(FI), row=np.array(RI), sr=np.array(SRS), dur=np.array(DUR),
             kiem=d, n_dong=len(rows), bo=json.dumps(bo))
    os.replace(out + ".tam.npz", out)
    print(f"-> {out}: {len(E)} tep kho chua dung (bo {bo}; tong {len(rows)} dong), {time.time() - t0:.0f} s")


def gom(E: np.ndarray, tau: float) -> np.ndarray:
    """nhan cum average-linkage, cat o cos >= tau (ham thuan)."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist
    if len(E) < 2:
        return np.zeros(len(E), int)
    return fcluster(linkage(pdist(E, "cosine"), "average"), t=1 - tau, criterion="distance")


def chon(cum: np.ndarray, n: int = N, cap: int = CAP_CUM, ok=None) -> list:
    """chi so theo thu tu uu tien, <= cap tep / cum, toi da n; ok[k] False (tap khoa) -> bo qua, khong chiem cho (ham thuan)."""
    dem, out = {}, []
    for k, c in enumerate(cum):
        if len(out) >= n:
            break
        if (ok is None or ok[k]) and dem.get(c, 0) < cap:
            out.append(k); dem[c] = dem.get(c, 0) + 1
    return out


def dung(a) -> None:
    import soundfile as sf
    from experts.P4.e4_that_ngoai import ve16k
    from v6.data.lockbox import Guard
    src = a.src; ten = f"p4_that_ngoai_{src}2"; root = os.path.join(V6, ten)
    assert a.lai or not os.path.exists(os.path.join(root, "manifest.json")), f"{ten} da co — khong ghi de (--lai: chon lai, bo cu phai la tap con)"
    from v6.data.lockbox import Guard
    g = Guard(set_name=ten, allow_unknown_ids=True)
    Eg, Mg = Q9.lay([os.path.join(Q9C, f"emb_ngoai_{k}.npz") for k in range(5)])
    cv = np.array([m["source"] == "ngoai_cvvi" or m["person"].startswith("cvvi:") for m in Mg]) & np.array([not m["person"].endswith("common_voice_vi_") for m in Mg])
    hc = Q9.nguong(Eg, Mg, cv); T1, T01 = hc["t1"], hc["t01"]
    hoc = [k for k, m in enumerate(Mg) if m["bo"] == "p4_hoc_am_ngoai" and m["person"].startswith(src + ":")]
    TN = float(np.quantile(hc["khac"], 1 - 0.01 / len(hoc))); H = Eg[hoc]
    # bo hoc khac lay tu nguon nay phai nam trong p4_hoc_am_ngoai (host / donor)
    pat = re.compile(rf"{src}[:_]([0-9a-f]{{12}})")
    ha = {m["person"] for m in (Mg[k] for k in hoc)}
    ngoai = {}
    for n in sorted(os.listdir(V6)):
        fm = os.path.join(V6, n, "manifest.json")
        if n.startswith("_") or n.startswith("p4_that_ngoai_") or n == "p4_hoc_am_ngoai" or not os.path.exists(fm):
            continue
        ks = {f"{src}:{x}" for x in pat.findall(open(fm, encoding="utf-8").read())}
        if ks:
            ngoai[n] = (len(ks), len(ks - ha))
    assert all(v[1] == 0 for v in ngoai.values()), f"bo hoc co tep {src} ngoai p4_hoc_am_ngoai: {ngoai}"
    # ung vien: bo cu (thu tu manifest cu) roi kho chua dung (thu tu xao)
    cu = json.load(open(os.path.join(V6, f"p4_that_ngoai_{src}", "manifest.json"), encoding="utf-8"))
    idx = {m["id"]: k for k, m in enumerate(Mg)}
    kh = np.load(os.path.join(CD, f"emb_kho_{src}.npz"))
    U = [("cu", r["id"].split("_")[-1], Eg[idx[r["id"]]], r) for r in cu if r["id"] in idx]
    U += [("kho", str(k), e, (str(fi), int(ri), int(s), float(du))) for k, e, fi, ri, s, du in zip(kh["key"], kh["E"], kh["tep"], kh["row"], kh["sr"], kh["dur"])]
    Eu = np.array([u[2] for u in U]); mx = (Eu @ H.T).max(1); ok = mx < TN
    sach = [k for k in range(len(U)) if ok[k]]
    Es = Eu[sach]; tau, lab = T1, "tau1"
    # v2 (12/11 08:40): loc tap khoa TRUOC khi chon (v1 loc sau -> 123 / 126 tep); cum tinh tren moi tep sach nhu v1 -> chon v2 chua chon v1
    gok = [g.why({"id": f"p4tn2_{src}_{U[k][1]}", "meta": {"lang": "vi", "source": f"ngoai_{src}", "person": f"{src}:{U[k][1]}", "speaker": f"{src}:{U[k][1]}",
                                                         "license": LIC[src][0], "url": LIC[src][1], "codec_goc": LIC[src][2],
                                                         "level1": ["01_nguyen_ban"], "level2": [], "edits": []}}) is None for k in sach]   # luat scrape doc url
    pick = chon(gom(Es, T1), ok=gok)
    if len(pick) < MIN_OK:
        tau, lab = T01, "tau01"; pick = chon(gom(Es, T01), ok=gok)
    cum = gom(Es, tau)
    sel = [sach[k] for k in pick]
    # ghi
    os.makedirs(os.path.join(root, "nguyen_ban"), exist_ok=True)
    co_san = lambda k: os.path.exists(os.path.join(root, "nguyen_ban", f"p4tn2_{src}_{U[k][1]}.wav"))  # noqa: E731  (--lai: tep da ghi o v1)
    can = {(U[k][3][0], U[k][3][1]) for k in sel if U[k][0] == "kho" and not co_san(k)}
    byt = {}
    if can:
        import pyarrow.parquet as pq
        for fi in sorted({c[0] for c in can}):
            pf, r0 = pq.ParquetFile(os.path.join(RAW, fi)), 0                 # chi doc row group co dong can
            for gi in range(pf.num_row_groups):
                ng = pf.metadata.row_group(gi).num_rows
                if any(c[0] == fi and r0 <= c[1] < r0 + ng for c in can):
                    for j, r in enumerate(pf.read_row_group(gi, columns=["audio"]).to_pylist()):
                        if (fi, r0 + j) in can:
                            byt[(fi, r0 + j)] = r["audio"]["bytes"]
                r0 += ng
    lic, url, codec = LIC[src]
    recs, bo_g = [], 0
    for k in sel:
        nguon, key, e, x = U[k]; c = int(cum[sach.index(k)])
        rid = f"p4tn2_{src}_{key}"
        if co_san(k):
            w, sr_g = None, (x["meta"].get("sr_goc") if nguon == "cu" else x[2])
        elif nguon == "cu":
            w, _ = sf.read(os.path.normpath(os.path.join(V6, "..", "realistic_v4", x["wav"])), dtype="float32")
            sr_g = x["meta"].get("sr_goc")
        else:
            b = byt[(x[0], x[1])]; assert hashlib.md5(b).hexdigest()[:12] == key
            w = ve16k(b); sr_g = x[2]
        meta = {"lang": "vi", "source": f"ngoai_{src}", "person": f"{src}:{key}", "speaker": f"{src}:{key}", "license": lic, "url": url,
                "codec_goc": codec, "sr_goc": sr_g, "level1": ["01_nguyen_ban"], "level2": [], "edits": [],
                "nguon_q09s": nguon, "cum_giong": f"{src}2_c{c}", "cos_max_hoc": round(float(mx[k]), 4)}
        if g.why({"id": rid, "meta": meta}) is not None:
            bo_g += 1; continue
        if w is not None:
            sf.write(os.path.join(root, "nguyen_ban", rid + ".wav"), w, 16000, subtype="PCM_16")
        recs.append({"id": rid, "kind": "nguyen_ban", "cfg": "goc", "src": rid, "wav": f"../v6/{ten}/nguyen_ban/{rid}.wav", "meta": meta})
    mf = os.path.join(root, "manifest.json")
    if os.path.exists(mf):
        cu_ids = {r["id"] for r in json.load(open(mf, encoding="utf-8"))}; moi_ids = {r["id"] for r in recs}
        thua = sorted(cu_ids - moi_ids)
        print(f"--lai: v1 {len(cu_ids)} tep, v2 {len(moi_ids)} tep, v1 khong con trong v2: {len(thua)}", flush=True)
        if thua:
            import shutil
            dst = os.path.join(a.scratch, ten); os.makedirs(dst, exist_ok=True)
            for i in thua:
                shutil.move(os.path.join(root, "nguyen_ban", i + ".wav"), dst)
    json.dump(recs, open(mf, "w", encoding="utf-8"), ensure_ascii=False)
    ncu = sum(r["meta"]["nguon_q09s"] == "cu" for r in recs); ncum = len({r["meta"]["cum_giong"] for r in recs})
    sel_e = np.array([Eu[k] for k in sel]); S = sel_e @ sel_e.T; iu = np.triu_indices(len(sel), 1)
    so = {"tau1": T1, "tau01": T01, "tauN": TN, "N_hoc": len(hoc), "cu_n": sum(u[0] == "cu" for u in U), "cu_sach": int(sum(ok[k] for k in range(len(U)) if U[k][0] == "cu")),
          "kho_n": int(len(kh["key"])), "kho_sach": int(sum(ok[k] for k in range(len(U)) if U[k][0] == "kho")), "kho_dong": int(kh["n_dong"]), "kho_bo": json.loads(str(kh["bo"])),
          "kiem_gpu_cpu_min": float(kh["kiem"].min()), "gom": lab, "tau_gom": tau, "n_cum_sach": int(len(set(cum))), "chon": len(recs), "chon_cu": ncu, "chon_kho": len(recs) - ncu,
          "n_cum_chon": ncum, "bo_guard": bo_g, "bo_hoc_khac": ngoai,
          "chon_ge_tau01_hoc": int((mx[sel] >= T01).sum()), "chon_ge_tau1_hoc": int((mx[sel] >= T1).sum()),
          "cap_trong_bo_ge_tauN": int((S[iu] >= TN).sum()), "cap_trong_bo_ge_tau01": int((S[iu] >= T01).sum()), "n_cap": int(len(iu[0])),
          "max_cos_hoc_TB": float(mx[sel].mean())}
    json.dump(so, open(os.path.join(CD, f"chon_{src}.json"), "w"), ensure_ascii=False, indent=1)
    open(os.path.join(root, "README.md"), "w", encoding="utf-8").write(
        f"# {ten} — bo CHAM SACH (q09_sach, 12/11/2026): tep THAT ngoai de do vu oan (chi CHAM)\n\n"
        f"Nguon {url} ({lic}, codec goc {codec}). {len(recs)} tep 3-20 s ve 16 kHz mono ({ncu} tu p4_that_ngoai_{src}, {len(recs) - ncu} tu phan kho chua dung).\n"
        f"Giong KHONG trung tep hoc cung nguon (p4_hoc_am_ngoai {len(hoc)} tep; p4_hoc_ft3 / p4_hoc_vangsau lay tu day): max cos ECAPA < tau_N = {TN:.3f} "
        f"(phan vi cos cap khac nguoi CV vi o 1 - 0,01 / {len(hoc)}). <= {CAP_CUM} tep / cum giong (average-linkage, cos >= {tau:.3f} = {lab}); {ncum} cum.\n"
        f"Ma: `experts/P4/n1111/q09_sach/sach.py`. Bo cu `p4_that_ngoai_{src}` giu nguyen.\n")
    print(json.dumps(so, ensure_ascii=False, indent=1)); print(f"-> {root}: {len(recs)} tep")


def selftest() -> None:
    assert chon(np.array([1, 1, 1, 2, 3, 3, 3]), n=10, cap=2) == [0, 1, 3, 4, 5]
    assert chon(np.array([1, 2, 3]), n=2) == [0, 1]
    assert chon(np.array([1, 1, 1, 2]), n=10, cap=2, ok=[False, True, True, True]) == [1, 2, 3]
    rng = np.random.default_rng(0); a = rng.normal(size=192); b = rng.normal(size=192)
    E = np.array([a, a + 0.05 * rng.normal(size=192), b, b + 0.05 * rng.normal(size=192)]); E /= np.linalg.norm(E, axis=1, keepdims=True)
    c = gom(E, 0.6); assert c[0] == c[1] and c[2] == c[3] and c[0] != c[2], c
    assert len(cat8(np.zeros(20 * 16000))) == 8 * 16000 and len(cat8(np.zeros(16000 * 3))) == 3 * 16000
    print("q09_sach selftest dat")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["emb", "dung", "selftest"]); ap.add_argument("--src", choices=list(SRC)); ap.add_argument("--cap", type=int, default=5000)
    ap.add_argument("--lai", action="store_true", help="chon lai khi bo da co (v2); tep cu khong con trong bo -> chuyen ra --scratch")
    ap.add_argument("--scratch", default="/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/q09_sach")
    a = ap.parse_args()
    {"emb": emb, "dung": dung, "selftest": lambda a: selftest()}[a.cmd](a)
