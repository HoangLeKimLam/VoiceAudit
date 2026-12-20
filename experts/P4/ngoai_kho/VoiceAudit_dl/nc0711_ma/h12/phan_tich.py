import pickle, json, os, sys, collections
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = "/data/work/longvnm/local/VoiceAudit_longvnm"
OUT = os.path.dirname(os.path.abspath(__file__))
R = pickle.load(open(f"{OUT}/res.pkl", "rb"))
K = ["ltas", "ltas_hi", "ltas_z", "spk"]


def val(r, k):
    return r["scan"][0] if k == "scan" else (r["o"] or {}).get(k, np.nan)


def auc(p, n, k):
    a = np.array([val(r, k) for r in p]); b = np.array([val(r, k) for r in n])
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) < 5 or len(b) < 5: return np.nan, np.nan, np.nan
    y = np.r_[np.ones(len(a)), np.zeros(len(b))]
    t5, t1 = np.quantile(b, 0.95), np.quantile(b, 0.99)
    return roc_auc_score(y, np.r_[a, b]), (a > t5).mean(), (a > t1).mean()


def row(name, p, n, keys=K + ["scan"]):
    s = f"| {name} | {len(p)}/{len(n)} |"
    for k in keys:
        A, t5, t1 = auc(p, n, k)
        s += f" {A:.2f} ({t5*100:.0f} / {t1*100:.0f}) |"
    return s


G = collections.defaultdict(list)
for r in R: G[(r["g"], r["lang"], r["cond"])].append(r)
print("| nhóm | n dương / âm | " + " | ".join(K + ["scan"]) + " |")
for g in ("nat_khac", "nat_cung", "tb", "kn"):
    for lang in ("vi", "en"):
        print(row(f"{g} {lang}", G[(g, lang, "goc")], G[("neg", lang, "goc")]))

# theo do dai doan (nat_khac, gop 2 ngon ngu; am cung ngon ngu khong tach theo do dai vi doan gia da khop phan bo)
print("\n| nat_khac theo độ dài | n | ltas | spk |")
P = G[("nat_khac", "vi", "goc")] + G[("nat_khac", "en", "goc")]
Nn = G[("neg", "vi", "goc")] + G[("neg", "en", "goc")]
for lo, hi in ((0, 0.5), (0.5, 1.5), (1.5, 99)):
    p = [r for r in P if lo <= r["seg"][1] - r["seg"][0] < hi]
    n = [r for r in Nn if lo <= r["seg"][1] - r["seg"][0] < hi]
    print(f"| {lo}–{hi} s | {len(p)}/{len(n)} | " + " | ".join("%.2f" % auc(p, n, k)[0] for k in ("ltas", "spk")) + " |")

# muc che giau
print("\n| nat_khac theo mức | n | ltas | spk |")
for lv in ("", "_ky", "_vung"):
    p = [r for r in P if r["kind"] in (f"ghep_thay{lv}", f"ghep_chen{lv}")]
    print(f"| {lv or 'thuong'} | {len(p)} | " + " | ".join("%.2f" % auc(p, Nn, k)[0] for k in ("ltas", "spk")) + " |")

# dieu kien: AUC dk_khac vs dk_neg cung dieu kien (gop ngon ngu)
print("\n| điều kiện | n | ltas | ltas_hi | spk | scan |")
conds = sorted({r["cond"] for r in R if r["g"] == "dk_khac"})
for c in conds:
    p = [r for r in R if r["g"] == "dk_khac" and r["cond"] == c]; n = [r for r in R if r["g"] == "dk_neg" and r["cond"] == c]
    print(f"| {c} | {len(p)}/{len(n)} | " + " | ".join("%.2f" % auc(p, n, k)[0] for k in ("ltas", "ltas_hi", "spk", "scan")) + " |")
print(f"| (gốc: nat_khac 2 ngôn ngữ) | {len(P)}/{len(Nn)} | " + " | ".join("%.2f" % auc(P, Nn, k)[0] for k in ("ltas", "ltas_hi", "spk", "scan")) + " |")

# dinh vi quet mu: bien cua doan argmax cach bien that <= 0,5 s
print("\n| định vị quét mù (≥1 biên ≤ 0,5 s / cả 2 biên) |")
for g in ("nat_khac", "nat_cung", "tb", "kn"):
    p = [r for r in R if r["g"] == g and r["cond"] == "goc"]
    one = np.mean([min(abs(r["scan"][1] - r["seg"][0]), abs(r["scan"][2] - r["seg"][1])) <= 0.5 for r in p])
    two = np.mean([max(abs(r["scan"][1] - r["seg"][0]), abs(r["scan"][2] - r["seg"][1])) <= 0.5 for r in p])
    print(f"| {g} | {one*100:.0f} % / {two*100:.0f} % |")

# bu tru verify_v1 tren nat_khac: verify bat (diem cot ghep trong +-0,5 s quanh bien > nguong 99,5 % max tep that cung ngon ngu)
V = pickle.load(open(f"{ROOT}/experts/P4/verify_v1/oof_verify_v1.pkl", "rb"))
thr = {}
for s, lang in (("natvi", "vi"), ("naten", "en")):
    m = json.load(open(f"{ROOT}/data_labels/v6/{s}/manifest.json", encoding="utf-8"))
    mx = [float(np.max(V[e["id"]][:, 0])) for e in m if e["cfg"] == "goc" and e["kind"].startswith("nguyen_ban") and e["id"] in V]
    thr[lang] = np.quantile(mx, 0.995); print(f"\nnguong verify_v1 ghep {lang}: {thr[lang]:.3f} (n that {len(mx)})")
neg_lt = {lang: np.quantile([val(r, "ltas") for r in G[("neg", lang, "goc")]], 0.95) for lang in ("vi", "en")}
neg_sp = {lang: np.quantile([val(r, "spk") for r in G[("neg", lang, "goc")]], 0.95) for lang in ("vi", "en")}
for g in ("nat_khac", "nat_cung"):
    hit, miss = [], []
    for r in [r for r in R if r["g"] == g and r["cond"] == "goc" and r["id"] in V]:
        v = V[r["id"]][:, 0].astype(float)
        ks = [int(t / 0.02) for t in r["seg"]]
        ok = any(v[max(0, k - 25):k + 26].max() > thr[r["lang"]] for k in ks if k < len(v))
        (hit if ok else miss).append(r)
    f = lambda L, k, t: np.mean([val(r, k) > t[r["lang"]] for r in L]) if L else np.nan  # noqa: E731
    print(f"{g}: verify_v1 bat {len(hit)}/{len(hit)+len(miss)}; trong ca verify BO SOT: ltas>p95 {f(miss,'ltas',neg_lt)*100:.0f} %, spk>p95 {f(miss,'spk',neg_sp)*100:.0f} %; trong ca verify BAT: ltas {f(hit,'ltas',neg_lt)*100:.0f} %, spk {f(hit,'spk',neg_sp)*100:.0f} %")
