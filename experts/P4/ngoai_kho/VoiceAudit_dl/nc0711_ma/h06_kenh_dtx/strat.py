"""(C) diem verify_v1 (fcombo) / fuse1 tai moi xoa theo kenh, tach moi o LANG vs trong LOI (nang luong tep goc). Chi doc."""
import json, os, pickle, collections
import numpy as np, soundfile as sf
BASE = "/data/work/longvnm/local/VoiceAudit_longvnm"; V4 = BASE + "/data_labels/realistic_v4"
kenh = json.load(open(BASE + "/data_labels/v6/p4_dieukien_kenh/manifest.json"))
TH = {"en0": 0.9148, "en1": 0.8398, "en2": 0.9106, "en3": 0.8633, "en4": 0.8292, "vi0": 0.7532, "vi1": 0.9532, "vi2": 0.9546, "vi3": 0.9534, "vi4": 0.9552}
src_meta = {}
for s in ("natvi", "naten"):
    for e in json.load(open(f"{BASE}/data_labels/v6/{s}/manifest.json")): src_meta[e["id"]] = e
V = pickle.load(open(BASE + "/experts/P4/oof/fcombo_p4_dieukien_kenh.pkl", "rb"))
Vg = pickle.load(open(BASE + "/.tmp_v6/cache/boundary_oof_gt_p4_fcombo.pkl", "rb"))
F = pickle.load(open(BASE + "/experts/P4/oof/fuse1_p4_dieukien_kenh.pkl", "rb"))
Fg = pickle.load(open(BASE + "/.tmp_v6/cache/boundary_oof_fuse1.pkl", "rb"))
recs = [r for r in kenh if r["kind"].startswith("xoa")]
srcs = sorted({r["src"] for r in recs})
recs += [{"id": s, "src": s, "meta": dict(src_meta[s]["meta"], cond={"gia_tri": "goc"})} for s in srcs]
im = {}
for s in srcs:
    y, _ = sf.read(os.path.normpath(os.path.join(V4, src_meta[s]["wav"])), dtype="float32")
    fr = y[: len(y) // 160 * 160].reshape(-1, 160); e = 10 * np.log10((fr ** 2).mean(1) + 1e-10)
    hi = np.percentile(e, 95)
    for x in src_meta[s]["meta"]["edits"]:
        if x.get("sub") == "cat_bo":
            k = int(x["joint"] * 100); im[(s, x["joint"])] = int(e[max(0, k - 2):k + 3].min() < hi - 30)
S = collections.defaultdict(lambda: [0, 0, []])
for r in recs:
    c = r["meta"]["cond"]["gia_tri"]; s = r["src"]; lang = r["meta"]["lang"]; fold = r["meta"]["fold"]
    v = (Vg if c == "goc" else V).get(r["id"]); f = (Fg if c == "goc" else F).get(r["id"])
    if v is None or f is None: continue
    v = np.asarray(v, np.float32); f = np.asarray(f, np.float32)
    for x in r["meta"]["edits"]:
        if x.get("sub") != "cat_bo": continue
        k = int(x["joint"] / 0.02); w = slice(max(0, k - 25), k + 26); w5 = slice(max(0, k - 5), k + 6)
        key = (lang, c, im[(s, x["joint"])]); S[key][0] += 1
        S[key][1] += int(v[w, 1].max() >= TH[f"{lang}{fold}"]); S[key][2].append(f[w5, 1].max())
print("| lang | kenh | moi o lang: n / % verify_v1 bat / p6 trung vi | moi trong loi: n / % bat / p6 trung vi |")
print("|---|---|---|---|")
for lang in ("vi", "en"):
    for c in ("goc", "amrwb_12", "app_whatsapp_telegram", "app_goi_ghi_lai", "app_volte_ghi_cuoc_goi", "app_zalo_tin_nhan"):
        cell = []
        for i in (1, 0):
            n, b, p = S[(lang, c, i)]
            cell.append(f"{n} / {b / max(n, 1):.0%} / {np.median(p) if p else float('nan'):.2f}")
        print(f"| {lang} | {c} | {cell[0]} | {cell[1]} |")
