"""(F) verify_v1 cot xoa duoi kenh: thu hang con khong? nguong rieng kenh (cung FPR 5 % tep that) vs nguong goc. Diem cache, khong tinh lai."""
import json, pickle, numpy as np
from sklearn.metrics import roc_auc_score
BASE = "/data/work/longvnm/local/VoiceAudit_longvnm"
kenh = json.load(open(BASE + "/data_labels/v6/p4_dieukien_kenh/manifest.json"))
src_meta = {}
for s in ("natvi", "naten"):
    for e in json.load(open(f"{BASE}/data_labels/v6/{s}/manifest.json")): src_meta[e["id"]] = e
SC = {"verify_v1": (pickle.load(open(BASE + "/experts/P4/oof/fcombo_p4_dieukien_kenh.pkl", "rb")), pickle.load(open(BASE + "/.tmp_v6/cache/boundary_oof_gt_p4_fcombo.pkl", "rb"))),
      "fuse1": (pickle.load(open(BASE + "/experts/P4/oof/fuse1_p4_dieukien_kenh.pkl", "rb")), pickle.load(open(BASE + "/.tmp_v6/cache/boundary_oof_fuse1.pkl", "rb")))}
recs = [r for r in kenh if r["kind"].startswith(("xoa", "nguyen_ban"))]
recs += [{"id": s, "kind": src_meta[s]["kind"], "meta": dict(src_meta[s]["meta"], cond={"gia_tri": "goc"})} for s in {r["src"] for r in recs}]
CS = ["goc", "amrwb_12", "app_whatsapp_telegram", "app_goi_ghi_lai", "app_volte_ghi_cuoc_goi", "app_zalo_tin_nhan"]
for nm, (V, Vg) in SC.items():
    print(f"\n#### {nm} cot xoa — duong = max +-0,5 s quanh moi; am = max tep that (cung kenh)\n")
    print("| lang | kenh | AUC | nguong goc (FPR 5 % goc): FPR / TPR | nguong rieng kenh FPR 5 %: TPR | trung vi max tep that |\n|---|---|---|---|---|---|")
    for lang in ("vi", "en"):
        D = {}
        for c in CS:
            neg, pos = [], []
            for r in recs:
                if r["meta"]["cond"]["gia_tri"] != c or r["meta"]["lang"] != lang: continue
                v = (Vg if c == "goc" else V).get(r["id"])
                if v is None: continue
                v = np.asarray(v, np.float32)[:, 1]
                if r["kind"].startswith("nguyen_ban"): neg.append(v.max())
                else:
                    for x in r["meta"]["edits"]:
                        if x.get("sub") == "cat_bo":
                            k = int(x["joint"] / 0.02); pos.append(v[max(0, k - 25):k + 26].max())
            D[c] = (np.array(neg), np.array(pos))
        th0 = np.quantile(D["goc"][0], 0.95)
        for c in CS:
            neg, pos = D[c]; thc = np.quantile(neg, 0.95)
            auc = roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos])
            print(f"| {lang} | {c} (n {len(neg)}/{len(pos)}) | {auc:.2f} | {np.mean(neg >= th0):.0%} / {np.mean(pos >= th0):.0%} | {np.mean(pos >= thc):.0%} | {np.median(neg):.2f} |")
