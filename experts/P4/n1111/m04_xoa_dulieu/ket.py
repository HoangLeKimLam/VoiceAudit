# -*- coding: utf-8 -*-
"""m04_xoa_dulieu CONG 2 (dat truoc, m04_xoa_dulieu.md §8, do o thuoc chinh thuc 0,5 %/kenh + dai 0,2-2 %), doc bang bao_3_dong da chay trong cham.sh.
  python ket.py --seed 0|1 --out experts/P4/dem/N1111_M04_XOA_DULIEU.md
seed 0 (quyet dinh chay seed 1): Δ7b vi (b) @0,5 > 0, TB dai Δ7b vi >= +0,01, Δ vu oan vi (b) <= +1, Δ7a vi >= -0,01  -> exit 0 / 3.
seed 1 (NHAN, can ca 2 seed, so dung seed nen vft4v / vft4vs1): TB Δ7b vi @0,5 >= +0,03 va > 0 ca 2 seed; TB dai Δ7b vi >= +0,02;
  TB Δ7b en >= 0; TB Δ7a vi >= -0,01; vu oan vi (b) +<= 1 va en tho 0/53 moi seed; catlang B + xoakhop xoa Δ bat TB >= -2 diem -> exit 0 / 3."""
import argparse, json, os, pickle, re, sys, time
_D = os.path.dirname(os.path.abspath(__file__))
KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(_D))))
sys.path.insert(0, KHO)
import numpy as np

CDIR = f"{KHO}/experts/P4/cache/n1111_m04_xoa_dulieu"
QS = ("0.002", "0.003", "0.005", "0.0075", "0.01", "0.02")
ARM = {0: ("m04_xoa_dulieu_vab", "vft4v"), 1: ("m04_xoa_dulieu_vabs1", "vft4vs1")}


def doc(arm: str, q: str) -> dict:
    L = open(f"{CDIR}/bao_{arm}_{q}.txt", encoding="utf-8").read().splitlines()
    b = next(l for l in L if l.startswith("| (b) ")); b1 = next(l for l in L if l.startswith("| (b1)"))
    nb = [float(x) for x in re.findall(r"\| (\d\.\d+) ", b + " ")]; n1 = [float(x) for x in re.findall(r"\| (\d\.\d+) ", b1 + " ")]
    return {"vi7a": nb[-2], "vi7b": nb[-1], "vu_vi": int(re.search(r"\| (\d+)/\d+ =", b).group(1)),
            "en7a": n1[-2], "en7b": n1[-1], "tho_en": int(re.search(r"thô (\d+)/", b1).group(1))}


def bat_bo(arm: str) -> dict:
    """% bat moi xoa catlang B, xoakhop (vi + en), nguong 0,5 % (vi bo VSS) tu oof natvi / naten cua arm."""
    from experts.P4 import common as C
    from experts.P4 import do_dieu_kien as DK
    from v6.natural import req_check as RC
    items = C.items_nat(); nat = pickle.load(open(f"{KHO}/experts/P4/oof/{arm}.pkl", "rb"))
    real = {i: (it["meta"]["lang"], it["fold"]) for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and it["real"]
            and not (it["meta"]["lang"] == "vi" and str(it["meta"].get("source")) == "vss")}
    th = DK.nguong(nat, real, 0.005); out = {}
    for bo in ("p4_catlang_B", "p4_xoakhop_mophong"):
        sc = pickle.load(open(f"{KHO}/experts/P4/oof/{arm}_{bo}.pkl", "rb")); v = []
        for r in json.load(open(f"{KHO}/data_labels/v6/{bo}/manifest.json", encoding="utf-8")):
            m = r["meta"]
            if r["id"] not in sc or m.get("lockbox"):
                continue
            rows = C.D.decode_file(np.asarray(sc[r["id"]], np.float32), th[(m["lang"], C.D.person_fold(m))], len(sc[r["id"]]) * C.DT)
            rx = [x for x in rows if RC.row_type(x) == "xoa" and RC.is_segment(x)]
            v += [any(RC.seg_match(e, x, "xoa") for x in rx) for e in m.get("edits", []) if e.get("sub") == "cat_bo"]
        out[bo] = 100 * float(np.mean(v)) if v else float("nan")
    return out


ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int); ap.add_argument("--out"); a = ap.parse_args()
new, base = ARM[a.seed]
R = {arm: {q: doc(arm, q) for q in QS} for arm in (new, base)}
B = {arm: bat_bo(arm) for arm in (new, base)}
d = lambda k, q="0.005": R[new][q][k] - R[base][q][k]
band = float(np.mean([d("vi7b", q) for q in QS])); band_en = float(np.mean([d("en7b", q) for q in QS]))
S = {"d7b_vi": d("vi7b"), "d7a_vi": d("vi7a"), "d7b_en": d("en7b"), "dvu_vi": d("vu_vi"), "tho_en": R[new]["0.005"]["tho_en"], "band_vi": band, "band_en": band_en,
     "dbo": float(np.mean([B[new][b] - B[base][b] for b in B[new]]))}
json.dump(S, open(f"{CDIR}/ket_s{a.seed}.json", "w"))
L = [f"## Cổng 2 — seed {a.seed}: {new} vs {base} (đúng seed nền) — {time.strftime('%d/%m %H:%M')}, job tự ghi", "",
     "| f03 | vi (b) 7a new / nền | vi (b) 7b new / nền | Δ7b vi | vu oan vi (b) new / nền | en (b1) 7a new / nền | en 7b new / nền | Δ7b en | en thô |",
     "|---|---|---|---|---|---|---|---|---|"]
for q in QS:
    n, b = R[new][q], R[base][q]
    L.append(f"| {float(q):.2%} | {n['vi7a']:.3f} / {b['vi7a']:.3f} | {n['vi7b']:.3f} / {b['vi7b']:.3f} | {n['vi7b'] - b['vi7b']:+.3f} | {n['vu_vi']} / {b['vu_vi']} | "
             f"{n['en7a']:.3f} / {b['en7a']:.3f} | {n['en7b']:.3f} / {b['en7b']:.3f} | {n['en7b'] - b['en7b']:+.3f} | {n['tho_en']} / 53 |")
L += ["", f"TB dải 0,2–2 %: Δ7b vi {band:+.3f}, Δ7b en {band_en:+.3f}. Bắt xoá @0,5 % (vi bỏ VSS) new / nền: "
      + ", ".join(f"{bo} {B[new][bo]:.0f} / {B[base][bo]:.0f} %" for bo in B[new]), ""]
if a.seed == 0:
    c = {"Δ7b vi @0,5 > 0": S["d7b_vi"] > 0, "TB dải Δ7b vi ≥ +0,01": band >= 0.01, "Δ vu oan vi (b) ≤ +1": S["dvu_vi"] <= 1, "Δ7a vi ≥ −0,01": S["d7a_vi"] >= -0.01}
    dat = all(c.values()); kl = "ĐẠT → xếp seed 1 (5 fold + chấm)" if dat else "TRƯỢT → dừng"
else:
    S0 = json.load(open(f"{CDIR}/ket_s0.json")); SS = (S0, S)
    tb = lambda k: float(np.mean([s[k] for s in SS]))
    c = {"TB Δ7b vi @0,5 ≥ +0,03": tb("d7b_vi") >= 0.03, "Δ7b vi > 0 cả 2 seed": all(s["d7b_vi"] > 0 for s in SS), "TB dải Δ7b vi ≥ +0,02": tb("band_vi") >= 0.02,
         "TB Δ7b en ≥ 0": tb("d7b_en") >= 0, "TB Δ7a vi ≥ −0,01": tb("d7a_vi") >= -0.01, "vu oan vi +≤1 mỗi seed": all(s["dvu_vi"] <= 1 for s in SS),
         "en thô 0/53 mỗi seed": all(s["tho_en"] == 0 for s in SS), "catlang B + xoakhop Δ bắt TB ≥ −2": tb("dbo") >= -2}
    dat = all(c.values()); kl = "NHẬN (2 seed)" if dat else "KHÔNG NHẬN"
L += [f"- {k}: {'đạt' if v else 'TRƯỢT'}" for k, v in c.items()] + [f"- **CỔNG 2 seed {a.seed}: {kl}**", ""]
txt = "\n".join(L); print(txt)
open(a.out, "a", encoding="utf-8").write(txt + "\n")
sys.exit(0 if dat else 3)
