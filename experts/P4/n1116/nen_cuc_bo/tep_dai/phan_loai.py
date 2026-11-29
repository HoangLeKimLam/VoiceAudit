# -*- coding: utf-8 -*-
"""nen_cuc_bo/tep_dai buoc 2: PHAN LOAI VAT LY cac gai gia cot xoa tren tep THAT dai (mac dinh p4_dd_tepdai_vi — du lieu cao HOP LE, khong phai tap chi cham).
Moi dinh cot xoa (ban FTBE, thieu diem day ft -> TR3) cao >= 0,5 (tach nhom >= tau bo VSS cua fold / 0,5..tau) + moc NGAU NHIEN trong loi cung tep (nen so sanh):
  - phan ra: nen verify (cot 3), z a2z / x1x / x1g / ft (hang so H6 fold, nhu ft.ftbe);
  - AST AudioSet (MIT/ast-finetuned-audioset-10-10-0.4593, BSD-3, CPU) tren +-1 s: xac suat nhom nhac / cuoi-vo tay / tieng dot ngot / loi;
  - ECAPA (speechbrain spkrec-ecapa-voxceleb, Apache-2.0, CPU): cos [-1,6; -0,1] vs [+0,1; +1,6] s (doi nguoi noi);
  - nang luong: dB trai / phai 0,5 s, RMS nho nhat +-0,15 s (ngat), do doc pho trai / phai.
Nguyen nhan (luat co dinh, thu tu uu tien): nhac > cuoi_vo_tay > doi_nguoi_noi > dot_ngot > ngat_lang > lien_mach (cat trong loi, khong dau hieu nao).
  python experts/P4/n1116/nen_cuc_bo/tep_dai/phan_loai.py --bo p4_dd_tepdai_vi --md lanes/... [--ngau 3]
-> cache/n1118_nen_cuc_bo/phan_loai_<bo>.pkl (bang dinh + dac trung) + md"""
from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
for p in (KHO, os.path.join(KHO, "experts", "P4", "n1116", "thuc_te"), os.path.join(KHO, "experts", "P4", "n1116", "nen_cuc_bo"),
          os.path.join(KHO, "experts", "P4", "cao_1113", "cao_vi_dai", "_pkg")):
    sys.path.insert(0, p)
import bao_kv as B  # noqa: E402
import tt  # noqa: E402
from tt import S  # noqa: E402
from experts.P4 import common as C  # noqa: E402

CD = os.path.join(C.P4, "cache", "n1118_nen_cuc_bo")
SR = 16000
NHOM = {"nhac": ("Music", "Musical instrument", "Singing", "Song", "Jingle", "Theme music", "Background music", "Electronic music", "Pop music"),
        "cuoi_vo_tay": ("Laughter", "Giggle", "Chuckle, chortle", "Applause", "Clapping", "Cheering", "Crowd"),
        "dot_ngot": ("Cough", "Throat clearing", "Sneeze", "Breathing", "Gasp", "Click", "Tap", "Knock", "Thump, thud", "Clatter", "Bang", "Slam",
                     "Mouse click", "Typing", "Computer keyboard", "Microphone", "Squeak", "Inside, small room"),
        "loi": ("Speech", "Male speech, man speaking", "Female speech, woman speaking", "Conversation", "Narration, monologue")}
NGUYEN = ("nhac", "cuoi_vo_tay", "doi_nguoi_noi", "dot_ngot", "ngat_lang", "lien_mach")


def db(x: np.ndarray) -> float:
    return float(10 * np.log10((x.astype(np.float64) ** 2).mean() + 1e-10))


def doc(x: np.ndarray) -> float:
    """do doc pho (dB / kHz, hoi quy tuyen tinh tren pho log 0,1-7 kHz) cua doan (ham thuan)."""
    if len(x) < 512:
        return np.nan
    f = np.fft.rfftfreq(len(x), 1 / SR); P = 10 * np.log10(np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2 + 1e-10)
    m = (f >= 100) & (f <= 7000)
    return float(np.polyfit(f[m] / 1000, P[m], 1)[0])


def dac_trung(x: np.ndarray, t: float, ecapa) -> dict:
    s = lambda a, b: x[max(0, int((t + a) * SR)):max(0, int((t + b) * SR))]  # noqa: E731
    L, R = s(-0.5, -0.02), s(0.02, 0.5)
    w = s(-0.15, 0.15); fr = [db(w[k:k + 320]) for k in range(0, max(1, len(w) - 320), 160)] or [db(w)]
    sl, sr_ = s(-1.6, -0.1), s(0.1, 1.6)
    cos = float(ecapa(sl) @ ecapa(sr_)) if len(sl) > SR // 2 and len(sr_) > SR // 2 else np.nan
    return {"dB_trai": db(L), "dB_phai": db(R), "dB_min": float(min(fr)), "doc_trai": doc(L), "doc_phai": doc(R), "cos_nn": cos,
            "dB_ctx": db(s(-1.5, 1.5))}


def ast_nhom(clips: list) -> np.ndarray:
    import torch
    from transformers import ASTFeatureExtractor, ASTForAudioClassification
    import glob; nm = glob.glob(os.path.join("/data/work/longvnm/local/VoiceAudit_dl/.cache/hf/hub", "models--MIT--ast-finetuned-audioset-10-10-0.4593", "snapshots", "*"))[0]; fe = ASTFeatureExtractor.from_pretrained(nm); m = ASTForAudioClassification.from_pretrained(nm).eval()
    lab = m.config.label2id; idx = {g: [lab[k] for k in v if k in lab] for g, v in NHOM.items()}
    out = np.zeros((len(clips), len(NHOM)), np.float32); top = []
    with torch.no_grad():
        for s in range(0, len(clips), 16):
            p = torch.sigmoid(m(**fe(clips[s:s + 16], sampling_rate=SR, return_tensors="pt")).logits).numpy()
            for k, row in enumerate(p):
                out[s + k] = [row[v].max() if v else 0 for v in idx.values()]
                top.append([m.config.id2label[j] for j in np.argsort(-row)[:3]])
    return out, top


def nguyen_nhan(r: dict, cos_thap: float) -> str:
    if r["nhac"] >= 0.3:
        return "nhac"
    if r["cuoi_vo_tay"] >= 0.2:
        return "cuoi_vo_tay"
    if not np.isnan(r["cos_nn"]) and r["cos_nn"] < cos_thap:
        return "doi_nguoi_noi"
    if r["dot_ngot"] >= 0.2:
        return "dot_ngot"
    if r["dB_min"] < r["dB_ctx"] - 20:
        return "ngat_lang"
    return "lien_mach"


def main() -> None:
    import json
    ap = argparse.ArgumentParser(); ap.add_argument("--bo", default="p4_dd_tepdai_vi"); ap.add_argument("--md", required=True)
    ap.add_argument("--ngau", type=int, default=3); ap.add_argument("--san", type=float, default=0.5); ap.add_argument("--lim", type=int, default=0); a = ap.parse_args()
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1111", "q09_sach")); import sach
    tb, R = tt.tep_bo(a.bo), tt.gop_bo(a.bo); ban = "FTBE" if B.bo_diem("FTBE", a.bo) else "TR3"; P = B.bo_diem(ban, a.bo)
    th, _ = B.muc_nat("FTBE" if ban == "FTBE" else "TR3")
    FTd = pickle.load(open(os.path.join(B.FT.FD, f"day_ft{B.FT.TAG}_{a.bo}.pkl"), "rb")) if ban == "FTBE" else {}
    H = json.load(open(B.FT.HSF)); M6 = {int(f): v for f, v in json.load(open(os.path.join(S.WD, "hang_so.json")))["h6"].items()}
    ecapa = sach.mo_hinh("cpu"); rng = np.random.default_rng(0); rows, clips = [], []
    for i in [i for i in sorted(P) if tb[i][3].startswith("nguyen") and str(tb[i][1].get("lang", ""))[:2] == "vi"][: a.lim or None]:
        f = tb[i][2]; c = np.asarray(P[i], np.float32)[:, 1]; v = np.asarray(R[i]["P"], np.float32)[:, 3]; h = R[i]["h6"]; x = S.doc_wav(tb[i][0])
        ftd = np.asarray(FTd[i], np.float32) if i in FTd else None; tau = th[("vi", f)][1]
        Dm = {int(t): k for k, t in enumerate(h["D"])} if h is not None else {}
        pk = C.peaks(c, k=10 ** 6, floor=a.san)
        loi = np.where(v < 0.02)[0]; loi = loi[(loi > 100) & (loi < len(c) - 100)]
        ng = rng.choice(loi, min(a.ngau, len(loi)), replace=False) if len(loi) else []
        for t, nhom in [(int(t), "vuot_tau" if c[t] >= tau else "0,5_tau") for t in pk] + [(int(t), "ngau_nhien") for t in ng]:
            k = next((Dm[t + e] for e in (0, 1, -1, 2, -2) if t + e in Dm), None); z = [np.nan] * 4
            if k is not None:
                cc = M6[f]; z = [float(S.zs([h["a2z"][k]], cc["a2z"])[0]), float(S.zs([h["x1x"][k]], cc["x1x"])[0]), float(S.zs([h["x1g"][k]], cc["x1g"])[0]),
                                 float(S.zs([ftd[min(t, len(ftd) - 1)]], H["vi"][str(f)])[0]) if ftd is not None else np.nan]
            tt_ = (t + 0.5) * C.DT; r = {"id": i, "t": tt_, "fold": f, "nhom": nhom, "diem": float(c[t]), "tau": tau, "nen_v": float(v[t]),
                                         "z_a2z": z[0], "z_x1x": z[1], "z_x1g": z[2], "z_ft": z[3], **dac_trung(x, tt_, ecapa)}
            rows.append(r); seg = x[max(0, int((tt_ - 1) * SR)):int((tt_ + 1) * SR)]; clips.append(np.pad(seg, (0, max(0, 2 * SR - len(seg)))))
        print(f"  {i}: {len(pk)} dinh >= {a.san}", flush=True)
    G, top = ast_nhom(clips)
    for r, g, tp in zip(rows, G, top):
        r.update(dict(zip(NHOM, map(float, g)))); r["ast_top3"] = tp
    cos_ng = np.array([r["cos_nn"] for r in rows if r["nhom"] == "ngau_nhien" and not np.isnan(r["cos_nn"])])
    cos_thap = float(np.percentile(cos_ng, 5)) if len(cos_ng) else 0.5            # doi nguoi noi = cos duoi p5 cua moc ngau nhien trong loi
    for r in rows:
        r["nguyen"] = nguyen_nhan(r, cos_thap)
    os.makedirs(CD, exist_ok=True); pickle.dump(rows, open(os.path.join(CD, f"phan_loai_{a.bo}.pkl"), "wb"))
    L = [f"# Phân loại vật lý gai giả cột xoá — {a.bo} (tệp thật, bản {ban})", "",
         f"Ngưỡng đổi người nói: cos ECAPA < {cos_thap:.3f} (p5 của mốc ngẫu nhiên trong lời). Nhóm AST: max xác suất lớp trong nhóm trên ±1 s.", "",
         "| nhóm đỉnh | n | " + " | ".join(NGUYEN) + " |", "|---" * (len(NGUYEN) + 2) + "|"]
    for g in ("vuot_tau", "0,5_tau", "ngau_nhien"):
        rr = [r for r in rows if r["nhom"] == g]
        if rr:
            L.append(f"| {g} | {len(rr)} | " + " | ".join(f"{sum(r['nguyen'] == n for r in rr)} ({sum(r['nguyen'] == n for r in rr) / len(rr):.0%})" for n in NGUYEN) + " |")
    K = ("diem", "nen_v", "z_a2z", "z_x1x", "z_x1g", "z_ft", "cos_nn", "dB_trai", "dB_phai", "dB_min", "dB_ctx", "doc_trai", "doc_phai", "nhac", "cuoi_vo_tay", "dot_ngot", "loi")
    L += ["", "Trung vị đặc trưng theo nhóm đỉnh × nguyên nhân:", "", "| nhóm | nguyên nhân | n | " + " | ".join(K) + " |", "|---" * (len(K) + 3) + "|"]
    for g in ("vuot_tau", "0,5_tau", "ngau_nhien"):
        for n in NGUYEN + ("tat_ca",):
            rr = [r for r in rows if r["nhom"] == g and (n == "tat_ca" or r["nguyen"] == n)]
            if rr:
                L.append(f"| {g} | {n} | {len(rr)} | " + " | ".join(f"{np.nanmedian([r[k] for r in rr]):.2f}" for k in K) + " |")
    L += ["", "Đỉnh vượt τ (từng đỉnh):", "", "| id | t s | điểm | nền v | z x1x | z ft | cos | dB min / ctx | AST top-3 | nguyên nhân |", "|---" * 10 + "|"]
    L += [f"| {r['id'][-24:]} | {r['t']:.1f} | {r['diem']:.3f} | {r['nen_v']:.2f} | {r['z_x1x']:.1f} | {r['z_ft']:.1f} | {r['cos_nn']:.2f} | "
          f"{r['dB_min']:.0f} / {r['dB_ctx']:.0f} | {', '.join(r['ast_top3'])} | {r['nguyen']} |" for r in sorted(rows, key=lambda r: -r["diem"]) if r["nhom"] == "vuot_tau"]
    open(a.md, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L[:12])); print("->", a.md)


if __name__ == "__main__":
    main()
