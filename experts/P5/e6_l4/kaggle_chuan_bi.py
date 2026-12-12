# -*- coding: utf-8 -*-
"""P5 · 06/12: GOM du lieu hoc E6T de HOC TREN KAGGLE (GPU may chu ban / phai hoi; Kaggle 2 x T4 15 GB giu du dac trung trong VRAM).
Dung DUNG items() / nhan() cua train.py + train_tcn.py (cung bien moi truong P5_E6_*) -> nhan, trong so, fold y het luot hoc tai may.
  cu  <ra>            : moi tep DA CO dac trung (FRS = xlsr_l4full_p5, xlsr_l12pca_p5, wbase_l6_p5 -> 1024 + 64 + 512 = 1600 chieu, fp16):
                        <ra>/blob_<k>.bin (float16 tho, <= BLOB_FR khung moi tep), means.npy (TB theo tep, fp32), nhan.npz (y u8, w f16, kho u8
                        noi theo thu tu index), index.json [{id, set, fold, train, lang, blob, off, T}], dataset-metadata.json
  moi <ra> <bo1,bo2>  : bo MOI chua co dac trung (kernel tu trich tu am thanh): <ra>/wav/<id>.flac, index_moi.json (T = so khung wav2vec tinh
                        tu do dai), nhan_moi.npz
  P5_E6_FR=xlsr_l4full_p5,xlsr_l12pca_p5,wbase_l6_p5 P5_E6_THEM_BO=p5_voc_doan,p5_sua02,p5_sua02b P5_E6_BO_NGUON=vss P5_E6_VC_KEEP=0.5 \
  P5_E6_W_KHO=4 P5_E6_GIU_HO=kokoro .venv/bin/python experts/P5/e6_l4/kaggle_chuan_bi.py cu ../kaggle/feat_stage"""
from __future__ import annotations

import importlib.util as iu
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sp = iu.spec_from_file_location("e6t", os.path.join(HERE, "train_tcn.py")); T = iu.module_from_spec(sp); sp.loader.exec_module(T)
E6 = T.E6
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

BLOB_FR = int(os.environ.get("BLOB_FR", "1800000"))          # ~5,8 GB / tep o 1600 chieu fp16


def cu(ra: str) -> None:
    t0 = time.time(); os.makedirs(ra, exist_ok=True)
    it = E6.items(); ids = sorted(it)[::int(os.environ.get("KG_BUOC", "1"))]      # KG_BUOC > 1: goi thu nho (chay thu kernel tai may)
    print(len(ids), "tep · hoc", sum(v["train"] for v in it.values()), flush=True)
    idx, Y, W, K, M = [], [], [], [], []
    k, n_in, fh = 0, 0, open(os.path.join(ra, "blob_0.bin"), "wb")
    for n, i in enumerate(ids):
        v = it[i]; z = E6._nap(i); Tn = len(z)
        if v["train"]:
            y, w, _, kho = T.nhan(i, v, Tn)
        else:
            y = np.zeros(Tn, np.float32); w = np.zeros(Tn, np.float32); kho = np.zeros(Tn, bool)
        if n_in and n_in + Tn > BLOB_FR:
            fh.close(); k += 1; n_in = 0; fh = open(os.path.join(ra, f"blob_{k}.bin"), "wb")
        fh.write(np.ascontiguousarray(z, np.float16).tobytes())
        M.append(z.mean(0).astype(np.float32))
        idx.append({"id": i, "set": v["set"], "fold": int(v["fold"]), "train": bool(v["train"]), "lang": v["lang"], "blob": k, "off": n_in, "T": Tn})
        n_in += Tn
        Y.append(y.astype(np.uint8)); W.append(w.astype(np.float16)); K.append(kho.astype(np.uint8))
        if (n + 1) % 2000 == 0:
            print(f"  {n + 1}/{len(ids)} blob {k} {time.time() - t0:.0f}s", flush=True)
    fh.close()
    np.save(os.path.join(ra, "means.npy"), np.stack(M))
    np.savez(os.path.join(ra, "nhan.npz"), y=np.concatenate(Y), w=np.concatenate(W), kho=np.concatenate(K))
    cfg = {"FR": [os.path.basename(p) for p in E6.FRS], "dim": int(M[0].shape[0]), "W_KHO": E6.W_KHO, "NEG_KEEP": E6.NEG_KEEP, "VC_KEEP": E6.VC_KEEP,
           "BO_NGUON": sorted(E6.BO_NGUON), "GIU_HO": sorted(E6.GIU_HO), "THEM_BO": os.environ.get("P5_E6_THEM_BO", "")}
    json.dump({"cfg": cfg, "items": idx}, open(os.path.join(ra, "index.json"), "w"))
    json.dump({"title": "va-p5-feat", "id": os.environ.get("KG_ID", "phantiendun/va-p5-feat"), "licenses": [{"name": "other"}]},
              open(os.path.join(ra, "dataset-metadata.json"), "w"))
    print(f"XONG cu: {len(idx)} tep · {sum(x['T'] for x in idx)} khung · {k + 1} blob · {time.time() - t0:.0f}s", flush=True)


def moi(ra: str, bos: list[str]) -> None:
    t0 = time.time(); os.makedirs(os.path.join(ra, "wav"), exist_ok=True)
    held = E6.LB.heldout_engines(); buoc = int(os.environ.get("KG_BUOC", "1"))
    idx, Y, W, K = [], [], [], []
    for s in bos:
        n_s = 0
        for e in json.load(open(os.path.join(E6.BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8"))[::buoc]:
            m = e["meta"]
            tr = E6.dung_de_hoc(e) and str(m.get("source")) not in E6.BO_NGUON and not E6.LB.heldout_role(m) and not (set(E6.LB.engines_of(m)) & held) \
                and s not in E6.EVAL_ONLY and not E6.thuoc_ho(m)
            wav = os.path.normpath(os.path.join(E6.D.V4, e["wav"])); inf = sf.info(wav)
            assert inf.samplerate == 16000, (e["id"], inf.samplerate)
            Tn = (inf.frames - 400) // 320 + 1                # so khung wav2vec (ca tep mot luot) - kernel cat lai theo dac trung that
            if Tn < 5:
                continue
            v = {"set": s, "meta": m, "fold": E6.D.person_fold(m), "train": tr, "wav": wav, "lang": m.get("lang", "vi")}
            y, w, _, kho = T.nhan(e["id"], v, Tn) if tr else (np.zeros(Tn), np.zeros(Tn), None, np.zeros(Tn, bool))
            f = os.path.splitext(wav)[1].lstrip(".")
            shutil.copy(wav, os.path.join(ra, "wav", f"{e['id']}.{f}"))          # chep NGUYEN tep goc (kernel doc y nhu may)
            idx.append({"id": e["id"], "set": s, "fold": int(v["fold"]), "train": bool(tr), "lang": v["lang"], "T": Tn, "f": f})
            Y.append(np.asarray(y).astype(np.uint8)); W.append(np.asarray(w).astype(np.float16)); K.append(np.asarray(kho).astype(np.uint8)); n_s += 1
        print(s, n_s, "tep · hoc", sum(x["train"] for x in idx if x["set"] == s), f"{time.time() - t0:.0f}s", flush=True)
    # 'kiem': vai tep DA CO dac trung (trong goi cu) -> kernel trich lai va in sai so (kiem cach trich tren Kaggle = tai may)
    kiem = []
    for e in json.load(open(os.path.join(E6.BASE, "data_labels", "v6", os.environ.get("KG_KIEM", "p5_voc_doan"), "manifest.json"), encoding="utf-8"))[:: 500][:5]:
        wav = os.path.normpath(os.path.join(E6.D.V4, e["wav"])); f = os.path.splitext(wav)[1].lstrip(".")
        shutil.copy(wav, os.path.join(ra, "wav", f"{e['id']}.{f}")); kiem.append({"id": e["id"], "f": f})
    np.savez(os.path.join(ra, "nhan_moi.npz"), y=np.concatenate(Y), w=np.concatenate(W), kho=np.concatenate(K))
    json.dump({"items": idx, "kiem": kiem}, open(os.path.join(ra, "index_moi.json"), "w"))
    json.dump({"title": "va-p5-moi", "id": os.environ.get("KG_ID", "phantiendun/va-p5-moi"), "licenses": [{"name": "other"}]},
              open(os.path.join(ra, "dataset-metadata.json"), "w"))
    print(f"XONG moi: {len(idx)} tep · hoc {sum(x['train'] for x in idx)} · duong {int(sum(y.sum() for y in Y))} khung · kiem {len(kiem)}", flush=True)


def am(ra: str, cu_dir: str, e7_wav: str, bos: list[str]) -> None:
    """06/12 toi: duong tai len 44,7 GB dac trung qua cham (2-3 MB/s) -> kernel TU TRICH tu am thanh. Am thanh 28 838 tep da co san tren
    Kaggle (dataset va-p5-e7, = e7_wav tai may). Goi nay (~1 GB): index.json + nhan.npz (tu luot 'cu'), means_sub.npy (TB tep, moi 8 chieu lay 1:
    kernel doi chieu MOI tep), kiem.npz (dac trung day du 16 tep: doi chieu chat), _pca64.npz, wav/ = am thanh cac tep cu CHUA co tren Kaggle
    + bo moi (goi moi())."""
    t0 = time.time(); os.makedirs(os.path.join(ra, "wav"), exist_ok=True)
    I = json.load(open(os.path.join(cu_dir, "index.json"))); R = I["items"]
    # 06/12 don dia: e7_wav co the la TEP danh sach id (kaggle/e7_stage/wav_ids.txt) - am thanh da o Kaggle (va-p5-e7), ban sao tai may da xoa
    co = set(open(e7_wav).read().split()) if os.path.isfile(e7_wav) else {os.path.splitext(f)[0] for f in os.listdir(e7_wav)}
    it = E6.items()
    # duong dan am thanh goc cua moi tep (nhu trich_whisper.py)
    wav = {i: v["wav"] for i, v in it.items() if v["wav"]}
    V6 = os.path.join(E6.BASE, "data_labels", "v6")
    for s in ("natvi", "naten", "amilong", "cover", "cover2", "benign", "chain", "ttsvi", "ttsen", "aug"):
        mp = os.path.join(V6, s, "manifest.json")
        if os.path.exists(mp):
            for e in json.load(open(mp, encoding="utf-8")):
                if e["id"] in it and e["id"] not in wav:
                    wav[e["id"]] = os.path.normpath(os.path.join(E6.D.V4, e["wav"]))
    for i, v in it.items():
        if i not in wav and v["set"] == "v4":
            wav[i] = os.path.join(E6.D.V4, v["meta"].get("kind") or i.rsplit("_", 1)[0], i + ".wav")
    # 1) am thanh da o Kaggle co DUNG la am thanh hien tai khong (lay mau 1 / 60)
    lech = []
    for r in ([] if os.path.isfile(e7_wav) else [r for r in R if r["id"] in co][::60]):
        a, _ = sf.read(os.path.join(e7_wav, r["id"] + ".flac"), dtype="float32", always_2d=True)
        b, _ = sf.read(wav[r["id"]], dtype="float32", always_2d=True)
        if a.shape != b.shape or float(np.abs(a - b).max()) > 1.0 / 32768 + 1e-7:
            lech.append((r["id"], r["set"], a.shape, b.shape))
    print(f"am thanh Kaggle (e7) vs hien tai: lech {len(lech)} / {len([r for r in R if r['id'] in co][::60])} {lech[:5]}", flush=True)
    # 2) tep cu chua co tren Kaggle -> wav/ (PCM16 wav -> flac khong mat; con lai chep nguyen)
    n = 0; f_cu = {}
    for r in R:
        if r["id"] in co:
            continue
        src = wav[r["id"]]; inf = sf.info(src); ext = os.path.splitext(src)[1].lstrip(".")
        if ext == "wav" and inf.subtype == "PCM_16":
            y, sr = sf.read(src, dtype="int16", always_2d=True); sf.write(os.path.join(ra, "wav", r["id"] + ".flac"), y, sr, subtype="PCM_16"); ext = "flac"
        else:
            shutil.copy(src, os.path.join(ra, "wav", f"{r['id']}.{ext}"))
        f_cu[r["id"]] = ext; n += 1
    print(f"tep cu them am thanh: {n} · {time.time() - t0:.0f}s", flush=True)
    # 3) nhan / chi muc / doi chieu
    for f in ("nhan.npz", "_pca64.npz"):
        shutil.copy(os.path.join(cu_dir, f), os.path.join(ra, f))
    M = np.load(os.path.join(cu_dir, "means.npy")); np.save(os.path.join(ra, "means_sub.npy"), M[:, ::8].astype(np.float32))
    json.dump({"cfg": I["cfg"], "items": [{k: r[k] for k in ("id", "set", "fold", "train", "lang", "T")} for r in R]}, open(os.path.join(ra, "index.json"), "w"))
    theo_bo = {}
    for r in R:
        theo_bo.setdefault(r["set"], []).append(r["id"])
    kiem = [x for ids in theo_bo.values() for x in (ids[len(ids) // 3], ids[2 * len(ids) // 3])][:40]
    np.savez(os.path.join(ra, "kiem.npz"), **{i: E6._nap(i).astype(np.float16) for i in kiem})
    print(f"kiem.npz {len(kiem)} tep · {time.time() - t0:.0f}s", flush=True)
    moi(ra, bos)
    json.dump({"title": "va-p5-tcn-in", "id": os.environ.get("KG_ID", "phantiendun/va-p5-tcn-in"), "licenses": [{"name": "other"}]},
              open(os.path.join(ra, "dataset-metadata.json"), "w"))
    print(f"XONG am {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "cu":
        cu(sys.argv[2])
    elif sys.argv[1] == "am":                                   # am <ra> <thu muc luot cu> <e7_stage/wav> <bo moi,...>
        am(sys.argv[2], sys.argv[3], sys.argv[4], list(filter(None, sys.argv[5].split(","))))
    else:
        moi(sys.argv[2], sys.argv[3].split(","))
