# -*- coding: utf-8 -*-
"""P5 · E6: kenh khung giong may tren dac trung XLS-R LOP 4 DAY DU 1024 chieu (Gustking, trich lai tren Kaggle k_l4,
data_labels/realistic_v4/xlsr_l4full_p5/<id>.npy float16 (T, 1024)). 26/11: toan kho natvi / naten / v4 (am thanh bo sung tu P0) + cac bo P5 (ttsmulti, VIVOS / LibriSpeech that, cap song sinh, xu ly sau sinh). Ban tap con 9014 tep: train_v1_tapcon.py.
Ly do (25/11): phep do cap song sinh — lop 4 day du AUC vi 0,963 / en 0,955 vs dac trung dang dung (L12 PCA64) 0,860 / 0,897;
PCA128 lam mat tin hieu (0,914) -> giu du chieu, bo HGB, dung MLP nho (torch, CPU).
Mau: duong = khung giong may (bo khung lang cua bo moi); am = ngau nhien NEG_KEEP + MOI khung trong vung sua KHONG phai may
(+-0,1 s: doi giong 02, ghep that 03, cap song sinh...). Cong cu de danh (heldout) chi cham. 5 fold theo nguoi (detect.person_fold).
  OMP_NUM_THREADS=4 nice -n 15 taskset -c 0-3 .venv/bin/python experts/P5/e6_l4/train.py
Ra: oof_e6{TAG}.pkl {id: (T, 1) float16 xac suat tho, chua lam muot}."""
from __future__ import annotations

import json
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
import numpy as np  # noqa: E402
import torch  # noqa: E402

from v6.boundary import detect as D  # noqa: E402
from v6.data import lockbox as LB  # noqa: E402
from v6.data.kiem_bo import dung_de_hoc  # noqa: E402

import importlib.util as _iu  # noqa: E402
_sp = _iu.spec_from_file_location("e1_train", os.path.join(os.path.dirname(HERE), "e1_sach", "train.py"))
_e1 = _iu.module_from_spec(_sp); _sp.loader.exec_module(_e1)
frame_labels = _e1.frame_labels

FRS = [os.path.join(D.V4, d) for d in os.environ.get("P5_E6_FR", "xlsr_l4full_p5").split(",")]   # 01/12: nhieu loi -> noi dac trung
FR = FRS[0]   # 30/11: adf300_l12 = AntiDeepfake MMS-300M lop 12
NEW_SETS = ("ttsmulti_vi", "ttsmulti_en", "p5_vivos_that", "p5_ghep_that_doi", "p5_libri_that", "p5_xu_ly", "p5tts2_vi", "p5tts2_en", "p5tts3_vi", "p5tts3_en")
# 30/11: bo p5_ami_hop khoi hoc (E6 / E7 + AMI: bat natvi tut, khong loi ro) -> chi dung kiem bao nham tep dai
TTS = "03_chen_giong_may"
NEG_KEEP = float(os.environ.get("P5_E6_NEG", "0.12"))
EPOCHS = int(os.environ.get("P5_E6_EP", "4"))
TAG = os.environ.get("P5_TAG", "")
EVAL_ONLY = set(filter(None, os.environ.get("P5_E6_CHI_CHAM", "").split(",")))   # bo moi chi cham (vd p5tts2_vi: do cong cu moi nhu chua thay)
SEED = 0
W_KHO = float(os.environ.get("P5_E6_W_KHO", "1"))   # 01/12: trong so loss khung AM KHO = that nhung DA SUA (vung sua khong phai may +-0,1 s; tep 02 toan cuc)
# 05/12 THUOC MOI (quyet dinh 22): P5_E6_BO_NGUON=vss -> tep co meta.source thuoc tap nay (that + sua) KHONG hoc, chi cham (nhu F9.BO_NGUON)
BO_NGUON = set(filter(None, os.environ.get("P5_E6_BO_NGUON", "").split(",")))
# 05/12: o doi giong AI (02_giong_toan_cuc) la dieu kien bat kenh -> giu ty le khung am nay cao hon NEG_KEEP (mac dinh = NEG_KEEP = nhu cu)
VC_KEEP = float(os.environ.get("P5_E6_VC_KEEP", str(NEG_KEEP)))
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
DEV = "cuda" if torch.cuda.is_available() else "cpu"           # 27/11: hoc tren GPU neu co (.venv_gpu)


def silent(wav: str, T: int) -> np.ndarray:
    import soundfile as sf
    y, sr = sf.read(wav, dtype="float32")
    y = y.mean(1) if y.ndim > 1 else y
    hop, win = int(0.02 * sr), int(0.025 * sr)
    r = np.array([np.sqrt(np.mean(y[i * hop:i * hop + win] ** 2) + 1e-12) for i in range(T)])
    return 20 * np.log10(r / (np.percentile(r, 95) + 1e-12)) < -30.0


NGU_CANH = tuple(int(k) for k in filter(None, os.environ.get("P5_E6_NGU_CANH", "").split(",")))   # 01/12: vd 25,75 = noi them TB truot 0,5 s / 1,5 s


def _mav2(z: np.ndarray, k: int) -> np.ndarray:
    if len(z) < k:
        return np.repeat(z.mean(0, keepdims=True), len(z), 0)
    c = np.cumsum(np.pad(z, ((k // 2, k - 1 - k // 2), (0, 0)), mode="edge"), 0)
    return (c[k - 1:] - np.vstack([np.zeros((1, z.shape[1]), np.float32), c[:-k]]))[: len(z)] / k


def _nap(i: str) -> np.ndarray:
    zs = [np.load(os.path.join(d, i + ".npy")).astype(np.float32) for d in FRS]
    T = min(len(z) for z in zs)
    return np.concatenate([z[:T] for z in zs], 1) if len(zs) > 1 else zs[0]


def load_z(i: str) -> np.ndarray:
    z = _nap(i)
    z -= z.mean(0, keepdims=True)                                   # tru trung binh theo tep (khu kenh / nguoi)
    z5 = _mav2(z, 5) if len(z) >= 5 else z                          # trung binh truot 5 khung (100 ms)
    return np.concatenate([z5] + [_mav2(z, k) for k in NGU_CANH], 1) if NGU_CANH else z5


# 30/11: P5_E6_GIU_HO=<ho> (family trong engines.json, vd f5 / xtts / zipvoice / vits / kokoro / cosyvoice / spark_bicodec /
# qwen3_codec12hz): moi tep co giong may cua ho do -> CHI CHAM (danh gia giu lai tung ho, khong dung cong cu de danh)
GIU_HO = set(filter(None, os.environ.get("P5_E6_GIU_HO", "").split(",")))   # 01/12: nhieu ho, vd kokoro,xtts
# 07/12: P5_E6_BO_CONG_CU=<edits.engine,...> -> muc cua cong cu / bo giai ma nay KHONG hoc, chi cham (tach rieng tung codec cua p5_codec_doan)
BO_CC = set(filter(None, os.environ.get("P5_E6_BO_CONG_CU", "").split(",")))
# 07/12: P5_E6_BO_ID=<tep van ban, moi dong mot id> -> BO HAN cac muc nay (khong hoc, khong cham); vd loc p5_tts_truot theo cong QA
# (du_lieu/tts_truot_bo_chat_luong.txt = truot g3_quality / g_dur; du_lieu/tts_truot_bo_vi.txt = muc tieng Viet)
BO_ID = set(open(os.environ["P5_E6_BO_ID"], encoding="utf-8").read().split()) if os.environ.get("P5_E6_BO_ID") else set()


def _ho_cua() -> dict:
    E = json.load(open(os.path.join(BASE, "v6", "tts_multi", "engines.json"), encoding="utf-8"))
    return {k.lower(): v.get("family") for k, v in E.items() if isinstance(v, dict) and not k.startswith("_")}


HO = _ho_cua()


def thuoc_ho(m: dict) -> bool:
    return bool(GIU_HO) and any(HO.get(str(n).lower()) in GIU_HO for n in LB.engines_of(m))


def items() -> dict:
    out = {}
    for i, v in D.load_items().items():          # kho chung: natvi / naten / v4 (26/11: du am thanh tu P0 -> du dac trung lop 4)
        if all(os.path.exists(os.path.join(d, i + ".npy")) for d in FRS):
            fo = v["fold"]
            # 01/12 RO RI: v4 (nguoi VIVOS, meta khong co 'person') lay fold kho chung, KHAC fold 'vivos:<spk>' cua cac bo P5
            # (54 / 65 nguoi lech) -> cung nguoi vua hoc vua cham. Sua: fold theo nguoi. P5_E6_V4_FOLD_CU=1 = tai lap ban cu.
            sp = str(v["meta"].get("speaker") or "")
            if v["set"] == "v4" and sp.startswith("VIVOS") and not os.environ.get("P5_E6_V4_FOLD_CU"):
                fo = D.person_fold({"person": "vivos:" + sp})
            out[i] = {"set": v["set"], "meta": v["meta"], "fold": fo,
                      "train": not thuoc_ho(v["meta"]) and str(v["meta"].get("source")) not in BO_NGUON, "wav": None,
                      "lang": "en" if v["set"] == "v6naten" else "vi"}
    held = LB.heldout_engines()
    for s in NEW_SETS + tuple(filter(None, os.environ.get("P5_E6_THEM_BO", "").split(","))):   # 30/11: vd p5_nhoe (tang cuong)
        for e in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            m = e["meta"]
            if e["id"] in BO_ID or not all(os.path.exists(os.path.join(d, e["id"] + ".npy")) for d in FRS):
                continue
            tr = dung_de_hoc(e) and str(m.get("source")) not in BO_NGUON and not LB.heldout_role(m) and not (set(LB.engines_of(m)) & held) and s not in EVAL_ONLY and not thuoc_ho(m) \
                and not ({str(x.get("engine")) for x in m.get("edits", [])} & BO_CC)
            out[e["id"]] = {"set": s, "meta": m, "fold": D.person_fold(m), "train": tr,
                            "wav": os.path.normpath(os.path.join(D.V4, e["wav"])), "lang": m.get("lang", "vi")}
    # 01/12 RO RI: nguoi trung giua cac kho (x-vector, phan_tich/trung_nguoi.py) -> P5_E6_GOP_NGUOI=<json {ma_nguoi: fold}>
    # dua moi tep cua ma do ve fold cua ban sao trong natvi (natvi giu nguyen fold de cung thuoc voi ghep_thu)
    gp = os.environ.get("P5_E6_GOP_NGUOI")
    if gp:
        G = json.load(open(gp)); n = 0
        for i, v in out.items():
            sp = str(v["meta"].get("speaker") or "")
            p = "vivos:" + sp if v["set"] == "v4" and sp.startswith("VIVOS") else v["meta"].get("person")
            if p in G and v["fold"] != G[p]:
                v["fold"] = int(G[p]); n += 1
        print(f"gop nguoi trung: doi fold {n} tep", flush=True)
    return out


def main() -> None:
    t0 = time.time()
    it = items()
    rng = np.random.default_rng(SEED)
    ntr = sum(v["train"] for v in it.values())
    print(f"{len(it)} tep · hoc {ntr} · chi cham {len(it) - ntr}", flush=True)
    Xs, Ys, Fs, Ws = [], [], [], []
    for n, (i, v) in enumerate(sorted(it.items())):
        if not v["train"]:
            continue
        z = load_z(i)
        y = frame_labels(v["meta"], len(z))
        tt = (np.arange(len(y)) + 0.5) * D.DT
        keep = (y > 0) | (rng.random(len(y)) < NEG_KEEP)
        kho = np.zeros(len(y), bool)
        for e in v["meta"].get("edits", []):
            if e.get("level2") != TTS and e.get("start") is not None and e.get("end") is not None:
                vung = (tt >= e["start"] - 0.1) & (tt <= e["end"] + 0.1) & (y == 0)
                keep |= vung; kho |= vung
            elif e.get("level2") != TTS and str(e.get("level2", "")).startswith("02"):
                kho |= (y == 0)                                     # 02 toan cuc (doi giong / nen ca tep)
                if e.get("level2") == "02_giong_toan_cuc" and VC_KEEP > NEG_KEEP:
                    keep |= (y == 0) & (rng.random(len(y)) < VC_KEEP)   # 05/12: giu nhieu khung doi giong ca tep hon
        if v["wav"] and y.any():
            keep &= ~(silent(v["wav"], len(z)) & (y > 0))
        Xs.append(z[keep].astype(np.float16)); Ys.append(y[keep]); Fs.append(np.full(int(keep.sum()), v["fold"], np.int8))
        Ws.append(np.where(kho[keep], W_KHO, 1.0).astype(np.float32))
        if (n + 1) % 2000 == 0:
            print(f"  nap {n + 1}/{len(it)} {time.time() - t0:.0f}s", flush=True)
    X, Y, F, WT = np.vstack(Xs), np.concatenate(Ys).astype(np.float32), np.concatenate(Fs), np.concatenate(Ws)
    del Xs
    print(f"khung hoc {len(Y)} (duong {int(Y.sum())}, am kho {int((WT != 1).sum())} x{W_KHO}) {time.time() - t0:.0f}s", flush=True)
    oof = {}
    for f in range(5):
        torch.manual_seed(SEED + f)
        tr = np.where(F != f)[0]
        s1 = np.zeros(X.shape[1], np.float64); s2 = np.zeros(X.shape[1], np.float64)
        for b in range(0, len(tr), 200000):                         # 01/12: tinh theo khuc (X lon khi noi ngu canh)
            xx = X[tr[b:b + 200000]].astype(np.float32); s1 += xx.sum(0); s2 += (xx.astype(np.float64) ** 2).sum(0)
        mu = (s1 / len(tr)).astype(np.float32); sd = (np.sqrt(np.maximum(s2 / len(tr) - (s1 / len(tr)) ** 2, 0)) + 1e-4).astype(np.float32)
        pw = float((Y[tr] == 0).sum() / max(1, (Y[tr] == 1).sum()) / 4)
        net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 256), torch.nn.GELU(), torch.nn.Dropout(0.2), torch.nn.Linear(256, 1)).to(DEV)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=DEV), reduction="none")
        mu_t, sd_t = torch.from_numpy(mu).to(DEV), torch.from_numpy(sd).to(DEV)
        for ep in range(EPOCHS):
            net.train(); perm = np.random.default_rng(SEED + 10 * f + ep).permutation(tr); tot = 0.0
            for b in range(0, len(perm), 2048):
                j = np.sort(perm[b:b + 2048])
                xb = (torch.from_numpy(X[j]).to(DEV).float() - mu_t) / sd_t
                wb = torch.from_numpy(WT[j]).to(DEV)
                loss = (lossf(net(xb)[:, 0], torch.from_numpy(Y[j]).to(DEV)) * wb).sum() / wb.sum()
                opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss) * len(j)
            print(f"  fold {f + 1} ep {ep + 1} loss {tot / len(perm):.4f} {time.time() - t0:.0f}s", flush=True)
        net.eval()
        if os.environ.get("P5_E6_LUU"):                              # 01/12: luu trong so moi fold (suy luan = TB 5 fold, dau vao qua load_z)
            os.makedirs(os.path.join(HERE, "weights"), exist_ok=True)
            torch.save({"net": {k: v.cpu() for k, v in net.state_dict().items()}, "mu": mu, "sd": sd, "fold": f,
                        "cfg": {"FR": [os.path.basename(p) for p in FRS], "NGU_CANH": NGU_CANH, "W_KHO": W_KHO, "EPOCHS": EPOCHS,
                                "BO_NGUON": sorted(BO_NGUON), "VC_KEEP": VC_KEEP, "GIU_HO": sorted(GIU_HO),
                                "SEED": SEED, "kien_truc": "Linear(D,256)-GELU-Dropout(0.2)-Linear(256,1); sigmoid"}},
                       os.path.join(HERE, "weights", f"e6{TAG}_f{f}.pt"))
        with torch.inference_mode():
            for i in (i for i, v in it.items() if v["fold"] == f):
                p = torch.sigmoid(net((torch.from_numpy(load_z(i)).to(DEV) - mu_t) / sd_t))[:, 0].cpu().numpy()
                oof[i] = p[:, None].astype(np.float16)
    pickle.dump(oof, open(os.path.join(HERE, f"oof_e6{TAG}.pkl"), "wb"))
    json.dump({i: {k: v[k] for k in ("set", "fold", "train", "lang")} for i, v in it.items()},
              open(os.path.join(HERE, f"items_e6{TAG}.json"), "w"))
    print(f"xong {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
