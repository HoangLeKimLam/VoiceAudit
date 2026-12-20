import pickle, collections, os
import numpy as np
from sklearn.metrics import roc_auc_score
D = os.path.dirname(os.path.abspath(__file__))
R = pickle.load(open(D + "/rows.pkl", "rb"))
VS = ["goc", "ns1", "ns2_agc", "aac32", "amrwb_12", "amrwb_dtx", "app_whatsapp_telegram", "app_volte_ghi_cuoc_goi", "app_goi_ghi_lai", "app_zalo_tin_nhan"]
MK = ["gai HF 3,4-7k", "flux", "buoc san"]
def auc(lab, s): return roc_auc_score(lab, s) if len(set(lab)) == 2 else float("nan")
for sub, cond in (("tat ca", lambda r: True), ("chi o lang", lambda r: r[2] == 1), ("chi trong loi", lambda r: r[2] == 0)):
    print(f"\n### AUC moi xoa vs cho ngung tu nhien tren tep that ({sub})\n")
    print("| bien the | " + " | ".join(f"{l} {m}" for l in ("vi", "en") for m in MK) + " |"); print("|---" * 7 + "|")
    for v in VS:
        cells = []
        for l in ("vi", "en"):
            rr = [r for r in R if r[3] == v and r[0] == l and cond(r)]
            lab = [r[1] for r in rr]
            for j in range(3): cells.append(f"{auc(lab, [r[4 + j] for r in rr]):.2f}")
        n1 = sum(r[1] for r in R if r[3] == v and cond(r)); n0 = sum(1 - r[1] for r in R if r[3] == v and cond(r))
        print(f"| {v} (n {n1}/{n0}) | " + " | ".join(cells) + " |")
print("\n### AMR-WB 12,65 DTX bat (bitstream)\n")
print("| | n | co khung speech trong +-20 ms | nam trong vung DTX (> 50 % khung +-200 ms la SID/NO_DATA) |\n|---|---|---|---|")
for l in ("vi", "en"):
    for lab, nm in ((1, "moi xoa"), (0, "cho ngung that")):
        for i, s in ((1, "o lang"), (0, "trong loi")):
            rr = [r for r in R if r[3] == "goc" and r[0] == l and r[1] == lab and r[2] == i]
            if rr: print(f"| {l} {nm} {s} | {len(rr)} | {np.mean([r[7] for r in rr]):.0%} | {np.mean([r[8] for r in rr]):.0%} |")
