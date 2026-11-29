# -*- coding: utf-8 -*-
"""P4 - E4 cua lanes/P4/NGHIEN_CUU_0711.md §5: vu oan cua verify_v1 tren TEP THAT NGOAI (chua tung hoc, khong VSS), moi nguon mot bo
de do_tep_dai tach theo nguon. Chi CHAM, khong dat nguong (nguong = ngansach3 cua natvi / naten, dong (a) va (b) --khong-vss).
Nguon (giay phep hop chinh sach nhom; VIVOS NC-SA KHONG dung vi chinh sach «NC -> hoi truoc»):
  p4_that_ngoai_cvvi : Common Voice 17 vi test (CC0, mp3 48 kHz, doc cau)          -- fsicoli/common_voice_17_0
  p4_that_ngoai_fosd : FPT Open Speech Data (CC BY 4.0, mp3)                         -- doof-ferb/fpt_fosd
  p4_that_ngoai_vlsp : VLSP2020 VinAI 100h (CC BY 4.0, wav 16 kHz)                    -- doof-ferb/vlsp2020_vinai_100h
  p4_that_ngoai_cven : Common Voice 17 en test (CC0, mp3)                             -- fsicoli/common_voice_17_0
E6 (--hoc): tap HOC am cung p4_hoc_am_ngoai tu CAC PHAN KHAC cua cung kho (CV vi train + other, CV en dev, FOSD phan 1, VLSP phan 1-2) ->
  roi han 600 tep cham cua E4 (CV test, FOSD / VLSP phan 0). Chi hoc lam AM (tep that), khong cham.
Tep 3-20 s, tan so goc >= 16 kHz (bo moi nguon 8 kHz), <= 2 tep / nguoi noi (CV: client_id; FOSD / VLSP khong co ma nguoi noi -> moi tep mot nguoi).
  python -m experts.P4.e4_that_ngoai dung [--n 150]   (du lieu tai san o VoiceAudit_dl/e4_ngoai/raw)
  python -m experts.P4.e4_that_ngoai selftest"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import random
import subprocess
import sys
import tarfile
import tempfile

import numpy as np
import soundfile as sf

from experts.P4 import common as C

RAW = os.path.join(os.path.dirname(C.BASE), "VoiceAudit_dl", "e4_ngoai", "raw")
FFD = os.path.join(os.path.dirname(C.BASE), "VoiceAudit_dl", "ffmpeg_static", "ffmpeg-7.0.2-amd64-static")
BO = {"cvvi": ("vi", "CC0-1.0", "https://huggingface.co/datasets/fsicoli/common_voice_17_0", "mp3"),
      "fosd": ("vi", "CC-BY-4.0", "https://huggingface.co/datasets/doof-ferb/fpt_fosd", "mp3"),
      "vlsp": ("vi", "CC-BY-4.0", "https://huggingface.co/datasets/doof-ferb/vlsp2020_vinai_100h", "wav"),
      "cven": ("en", "CC0-1.0", "https://huggingface.co/datasets/fsicoli/common_voice_17_0", "mp3")}


def sr_goc(b: bytes) -> int:
    """tan so lay mau goc cua tep (ffprobe tren bytes)."""
    r = subprocess.run([os.path.join(FFD, "ffprobe"), "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate",
                        "-of", "csv=p=0", "-i", "pipe:0"], input=b, capture_output=True)
    try:
        return int(r.stdout.decode().strip().split("\n")[0])
    except ValueError:
        return 0


def ve16k(b: bytes) -> np.ndarray:
    r = subprocess.run([os.path.join(FFD, "ffmpeg"), "-v", "error", "-i", "pipe:0", "-ar", "16000", "-ac", "1", "-f", "s16le", "pipe:1"],
                       input=b, capture_output=True, check=True)
    return np.frombuffer(r.stdout, np.int16).astype(np.float32) / 32768


# E6: (nguon, ngon ngu, giay phep, url, codec, [(tsv, tar)] hoac [parquet], so tep)
HOC = {"cvvi_hoc": ("cvvi", "vi", [("cv_vi_train.tsv", "cv_vi_train_0.tar"), ("cv_vi_other.tsv", "cv_vi_other_0.tar")], 700),
       "fosd_hoc": ("fosd", "vi", ["fosd_1.parquet"], 600),
       "vlsp_hoc": ("vlsp", "vi", ["vlsp_1.parquet", "vlsp_2.parquet"], 700),
       "cven_hoc": ("cven", "en", [("cv_en_dev.tsv", "cv_en_dev_0.tar")], 700)}


def nguon(bo: str, tep: list | None = None):
    """sinh (khoa, nguoi, bytes) theo thu tu ngau nhien co dinh. tep: danh sach (tsv, tar) cho CV hoac parquet (mac dinh = bo cham E4)."""
    if bo in ("cvvi", "cven"):
        lg = bo[2:]
        for tsv, tar in tep or [(f"cv_{lg}_test.tsv", f"cv_{lg}_test_0.tar")]:
            yield from _cv(lg, tsv, tar)
        return
    import pyarrow.parquet as pq
    rows = []
    for f in tep or [f"{bo}_0.parquet"]:
        p = pq.ParquetFile(os.path.join(RAW, f))
        rows += [r for b in p.iter_batches(batch_size=256, columns=["audio"]) for r in b.to_pylist()]
    random.Random(7).shuffle(rows)
    for r in rows:
        k = hashlib.md5(r["audio"]["bytes"]).hexdigest()[:12]
        yield f"{bo}_{k}", f"{bo}:{k}", r["audio"]["bytes"]


def _cv(lg: str, tsv: str, tar: str):
    if True:
        who = {r["path"]: r["client_id"] for r in csv.DictReader(open(os.path.join(RAW, tsv), encoding="utf-8"), delimiter="\t")}
        with tarfile.open(os.path.join(RAW, tar)) as t:
            ms = [m for m in t.getmembers() if m.isfile() and m.name.endswith(".mp3")]
            random.Random(7).shuffle(ms)
            for m in ms:
                f = os.path.basename(m.name)
                yield f[:-4], f"cv{lg}:{who.get(f, f)[:16]}", t.extractfile(m).read()


def dung(n: int) -> None:
    from v6.data.lockbox import Guard
    for bo, (lang, lic, url, codec) in BO.items():
        ten = f"p4_that_ngoai_{bo}"
        root = os.path.join(C.BASE, "data_labels", "v6", ten)
        if os.path.exists(os.path.join(root, "manifest.json")):
            print(ten, "da co, bo qua"); continue
        os.makedirs(os.path.join(root, "nguyen_ban"), exist_ok=True)
        g = Guard(set_name=ten, allow_unknown_ids=True)
        recs, dem, bo_sr, bo_dai = [], {}, 0, 0
        for k, who, b in nguon(bo):
            if len(recs) >= n:
                break
            if dem.get(who, 0) >= 2:
                continue
            sr = sr_goc(b)
            if sr < 16000:
                bo_sr += 1; continue
            x = ve16k(b)
            if not 3.0 <= len(x) / 16000 <= 20.0:
                bo_dai += 1; continue
            rid = f"p4tn_{bo}_{k}"
            meta = {"lang": lang, "source": f"ngoai_{bo}", "person": who, "speaker": who, "license": lic, "url": url, "codec_goc": codec, "sr_goc": sr,
                    "level1": ["01_nguyen_ban"], "level2": [], "edits": []}
            if g.why({"id": rid, "meta": meta}) is not None:
                continue
            sf.write(os.path.join(root, "nguyen_ban", rid + ".wav"), x, 16000, subtype="PCM_16")
            recs.append({"id": rid, "kind": "nguyen_ban", "cfg": "goc", "src": rid, "wav": f"../v6/{ten}/nguyen_ban/{rid}.wav", "meta": meta})
            dem[who] = dem.get(who, 0) + 1
        json.dump(recs, open(os.path.join(root, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False)
        open(os.path.join(root, "README.md"), "w", encoding="utf-8").write(
            f"# {ten} — E4: tep THAT ngoai de do vu oan (chi CHAM)\n\nNguon {url} ({lic}, codec goc {codec}). {len(recs)} tep 3-20 s ve 16 kHz mono, "
            f"<= 2 tep / nguoi noi; bo {bo_sr} tep tan so < 16 kHz, {bo_dai} tep ngoai 3-20 s. Ma: `experts/P4/e4_that_ngoai.py`.\n")
        print(f"{ten}: {len(recs)} tep ({len(dem)} nguoi), bo sr<16k {bo_sr}, bo do dai {bo_dai}")


def dung_hoc() -> None:
    """E6: mot bo p4_hoc_am_ngoai gop moi nguon HOC (chi am); bo moi id / nguoi noi da co trong 4 bo cham E4."""
    from v6.data.lockbox import Guard
    ten = "p4_hoc_am_ngoai"
    root = os.path.join(C.BASE, "data_labels", "v6", ten)
    if os.path.exists(os.path.join(root, "manifest.json")):
        print(ten, "da co"); return
    cham = [r for b in BO for r in json.load(open(os.path.join(C.BASE, "data_labels", "v6", f"p4_that_ngoai_{b}", "manifest.json"), encoding="utf-8"))]
    bo_id, bo_nguoi = {r["id"] for r in cham}, {r["meta"]["person"] for r in cham}
    os.makedirs(os.path.join(root, "nguyen_ban"), exist_ok=True)
    g = Guard(set_name=ten, allow_unknown_ids=True)
    recs, ghi = [], []
    for key, (bo, lang, tep, n) in HOC.items():
        lic, url, codec = BO[bo][1:]
        dem, k0, bo_sr, bo_dai, bo_trung = {}, len(recs), 0, 0, 0
        for k, who, b in nguon(bo, tep):
            if len(recs) - k0 >= n:
                break
            rid = f"p4ha_{bo}_{k}"
            if rid.replace("p4ha_", "p4tn_") in bo_id or who in bo_nguoi:
                bo_trung += 1; continue
            if dem.get(who, 0) >= 3:
                continue
            sr = sr_goc(b)
            if sr < 16000:
                bo_sr += 1; continue
            x = ve16k(b)
            if not 3.0 <= len(x) / 16000 <= 20.0:
                bo_dai += 1; continue
            meta = {"lang": lang, "source": f"ngoai_{bo}", "person": who, "speaker": who, "license": lic, "url": url, "codec_goc": codec, "sr_goc": sr,
                    "level1": ["01_nguyen_ban"], "level2": [], "edits": [], "vai_tro": "hoc_am"}
            if g.why({"id": rid, "meta": meta}) is not None:
                continue
            sf.write(os.path.join(root, "nguyen_ban", rid + ".wav"), x, 16000, subtype="PCM_16")
            recs.append({"id": rid, "kind": "nguyen_ban", "cfg": "goc", "src": rid, "wav": f"../v6/{ten}/nguyen_ban/{rid}.wav", "meta": meta})
            dem[who] = dem.get(who, 0) + 1
        ghi.append(f"{key}: {len(recs) - k0} tep ({len(dem)} nguoi), bo sr<16k {bo_sr}, bo do dai {bo_dai}, bo trung bo cham {bo_trung}")
        print(ghi[-1], flush=True)
    json.dump(recs, open(os.path.join(root, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False)
    open(os.path.join(root, "README.md"), "w", encoding="utf-8").write(
        f"# {ten} — E6: tap HOC am cung tu tep that ngoai (chi hoc lam am)\n\n" + "\n".join(f"- {l}" for l in ghi) +
        "\n\nRoi han 4 bo cham p4_that_ngoai_* (khac phan kho, bo trung id / nguoi noi). Ma: `experts/P4/e4_that_ngoai.py dung --hoc`.\n")


# E4b (--hoi-thoai): bo CHAM vu oan tren HOI THOAI that (tu 5 agent tim du lieu 08/11, lanes/P4/nghien_cuu_0711/du_lieu_ngoai/)
HT = {"datahive": ("vi", "CC-BY-4.0", "https://huggingface.co/datasets/datahiveai/vietnamese-conversations-sample", "mp3 (goi app)"),
      "yodas2": ("vi", "CC-BY-3.0", "https://huggingface.co/datasets/espnet/yodas2 (vi000 shard 1)", "pcm 24 kHz (YouTube, DA BIEN TAP)"),
      "icsi": ("en", "CC-BY-4.0", "https://groups.inf.ed.ac.uk/ami/ICSIsignals/NXT/ (Bdb001, Bed002, Bmr005 interaction)", "pcm 16 kHz (hop that)")}
CAM = ["chúa", "phật", "kinh thánh", "thánh lễ", "giáo xứ", "giáo hội", "chùa", "nhà thờ", "cầu nguyện", "linh mục", "mục sư", "hòa thượng", "thượng tọa",
       "a di đà", "allah", "tin mừng", "giảng đạo", "lời sự sống", "phúc âm", "các bé", "bé yêu", "mầm non", "học sinh", "mẫu giáo", "thiếu nhi",
       "azota", "tài xỉu", "casino", "nhà cái", "cá cược"]


def cua_so(x: np.ndarray, rng: random.Random, n: int, L: float = 12.0) -> list:
    """<= n cua so L giay khong chong, >= 50 % khung la loi (tren nguong lang tuong doi), bo 1 s dau / cuoi."""
    from experts.P4.e2_sua_thuoc import db10, nguong_lang
    e = db10(x); thr = nguong_lang(e)
    dur = len(x) / 16000
    cand = list(np.arange(1.0, dur - L - 1.0, L))
    rng.shuffle(cand)
    out = []
    for a in cand:
        if len(out) >= n:
            break
        if np.mean(e[int(a * 100):int((a + L) * 100)] >= thr) >= 0.5:
            out.append(float(a))
    return sorted(out)


def dung_hoi_thoai() -> None:
    from v6.data.lockbox import Guard
    rng = random.Random(9)
    src = {}
    for i in range(1, 9):                                              # datahive: tach 2 kenh
        f = os.path.join(RAW, "datahive", f"vi_00000{i}.mp3")
        r = subprocess.run([os.path.join(FFD, "ffmpeg"), "-v", "error", "-i", f, "-ar", "16000", "-ac", "2", "-f", "s16le", "pipe:1"], capture_output=True, check=True)
        z = np.frombuffer(r.stdout, np.int16).astype(np.float32).reshape(-1, 2) / 32768
        for c in (0, 1):
            src.setdefault("datahive", []).append((f"dh{i}c{c}", f"datahive:vi_00000{i}:kenh{c}", z[:, c].copy(), 10))
    for m in ("Bdb001", "Bed002", "Bmr005"):
        x = sf.read(os.path.join(RAW, "icsi", f"{m}.wav"), dtype="float32")[0]
        src.setdefault("icsi", []).append((m, f"icsi:{m}", x if x.ndim == 1 else x.mean(1), 50))
    txt = {d["audio_id"]: " ".join(d["text"].values()).lower() for d in json.load(open(os.path.join(RAW, "yodas2", "00000001.json"), encoding="utf-8"))}
    ok = {a for a, t in txt.items() if not any(k in t for k in CAM) and sum(ch in "ăâđêôơưạảãáàặẳẵắằậẩẫấầẹẻẽéèệểễếềịỉĩíìọỏõóòộổỗốồợởỡớờụủũúùựửữứừỵỷỹýỳ" for ch in t) > 0.03 * max(len(t), 1)}
    bo_cam = len(txt) - len(ok)
    with tarfile.open(os.path.join(RAW, "yodas2", "00000001.tar.gz")) as t:
        ms = [m for m in t.getmembers() if m.name.endswith(".wav") and os.path.basename(m.name)[:-4] in ok]
        random.Random(9).shuffle(ms)
        for m in ms[:150]:
            x, sr = sf.read(io.BytesIO(t.extractfile(m).read()), dtype="float32")
            x = x.mean(1) if x.ndim > 1 else x
            from scipy.signal import resample_poly
            x = resample_poly(x, 16000, sr).astype(np.float32) if sr != 16000 else x
            a = os.path.basename(m.name)[:-4]
            src.setdefault("yodas2", []).append((a, f"yodas2:{a}", x, 5))
    for bo, lst in src.items():
        lang, lic, url, codec = HT[bo]
        ten = f"p4_that_ngoai_{bo}"
        root = os.path.join(C.BASE, "data_labels", "v6", ten)
        if os.path.exists(os.path.join(root, "manifest.json")):
            print(ten, "da co"); continue
        os.makedirs(os.path.join(root, "nguyen_ban"), exist_ok=True)
        g = Guard(set_name=ten, allow_unknown_ids=True)
        recs = []
        for k, who, x, n in lst:
            for a in cua_so(x, rng, n):
                rid = f"p4tn_{bo}_{k}_{int(a * 100):06d}"
                meta = {"lang": lang, "source": f"ngoai_{bo}", "person": who, "speaker": who, "license": lic, "url": url, "codec_goc": codec,
                        "level1": ["01_nguyen_ban"], "level2": [], "edits": [], "cua_so_s": round(a, 2)}
                if g.why({"id": rid, "meta": meta}) is not None:
                    continue
                y = x[int(a * 16000):int((a + 12.0) * 16000)]
                sf.write(os.path.join(root, "nguyen_ban", rid + ".wav"), y, 16000, subtype="PCM_16")
                recs.append({"id": rid, "kind": "nguyen_ban", "cfg": "goc", "src": rid, "wav": f"../v6/{ten}/nguyen_ban/{rid}.wav", "meta": meta})
        json.dump(recs, open(os.path.join(root, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False)
        open(os.path.join(root, "README.md"), "w", encoding="utf-8").write(
            f"# {ten} — E4b: hoi thoai that ngoai de do vu oan (chi CHAM)\n\n{url} ({lic}; {codec}). {len(recs)} cua so 12 s, >= 50 % la loi, tu {len({r['meta']['person'] for r in recs})} ban ghi."
            + (f" Loc {bo_cam} video co tu khoa ton giao / tre em / truong hoc / co bac hoac khong phai tieng Viet theo transcript (khong loc duoc giong TTS)." if bo == "yodas2" else "") + "\n")
        print(f"{ten}: {len(recs)} cua so, {len({r['meta']['person'] for r in recs})} ban ghi")


def dung_mien(n: int = 700) -> None:
    """(09/11, E6b) tap HOC am cung DUNG MIEN p4_hoc_am_mien: vu oan en cua verify_v1 don vao EDACC (hoi thoai goi video, dong GHEP) va
    VoxPopuli (doan cat tu dong, dong XOA) -> lay tep that cua CHINH hai kho do o phan KHAC bo cham (EDACC validation 2 shard, VoxPopuli en
    validation 6 shard + VoxPopuli en train shard 0), bo moi nguoi noi da co trong naten; <= 10 tep / nguoi, 3-20 s. Chi hoc lam AM."""
    import pyarrow.parquet as pq
    from v6.data.lockbox import Guard
    ten = "p4_hoc_am_mien"
    root = os.path.join(C.BASE, "data_labels", "v6", ten)
    nat = {r["meta"]["person"] for r in json.load(open(os.path.join(C.BASE, "data_labels", "v6", "naten", "manifest.json"), encoding="utf-8"))}
    os.makedirs(os.path.join(root, "nguyen_ban"), exist_ok=True)
    g = Guard(set_name=ten, allow_unknown_ids=True)
    NG = {"edacc": ([f"edacc/validation-0000{i}.parquet" for i in range(6)], "speaker", "theo danh muc nhom lanes/DU_LIEU.md (EdAcc)",
                    "https://huggingface.co/datasets/edinburghcstr/edacc (validation)", "hoi thoai goi video"),
          "voxp": (["voxp/en_validation.parquet", "voxp/en_train_00.parquet"], "speaker_id", "CC0-1.0", "https://huggingface.co/datasets/facebook/voxpopuli (en validation)", "phien nghi vien, cat tu dong")}
    recs, ghi = [], []
    for bo, (fs, cot, lic, url, kieu) in NG.items():
        rows = [r for f in fs for b in pq.ParquetFile(os.path.join(RAW, f)).iter_batches(batch_size=128, columns=[cot, "audio"]) for r in b.to_pylist()]
        random.Random(11).shuffle(rows)
        dem, k0, bo_trung, bo_dai = {}, len(recs), 0, 0
        for r in rows:
            if len(recs) - k0 >= n:
                break
            who = f"{bo}:{r[cot]}"
            if who in nat:
                bo_trung += 1; continue
            if dem.get(who, 0) >= 10:
                continue
            b = r["audio"]["bytes"]
            x = ve16k(b)
            if not 3.0 <= len(x) / 16000 <= 20.0:
                bo_dai += 1; continue
            k = hashlib.md5(b).hexdigest()[:12]
            rid = f"p4hm_{bo}_{k}"
            meta = {"lang": "en", "source": f"ngoai_{bo}_dev", "person": who, "speaker": who, "license": lic, "url": url, "kieu_nguon": kieu, "sr_goc": sr_goc(b),
                    "level1": ["01_nguyen_ban"], "level2": [], "edits": [], "vai_tro": "hoc_am"}
            if g.why({"id": rid, "meta": meta}) is not None:
                continue
            sf.write(os.path.join(root, "nguyen_ban", rid + ".wav"), x, 16000, subtype="PCM_16")
            recs.append({"id": rid, "kind": "nguyen_ban", "cfg": "goc", "src": rid, "wav": f"../v6/{ten}/nguyen_ban/{rid}.wav", "meta": meta})
            dem[who] = dem.get(who, 0) + 1
        ghi.append(f"{bo}: {len(recs) - k0} tep ({len(dem)} nguoi), bo nguoi trung naten {bo_trung}, bo do dai {bo_dai}")
        print(ghi[-1], flush=True)
    json.dump(recs, open(os.path.join(root, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False)
    open(os.path.join(root, "README.md"), "w", encoding="utf-8").write(
        f"# {ten} — E6b: am cung DUNG MIEN (chi hoc lam am)\n\n" + "\n".join(f"- {l}" for l in ghi) +
        "\n\nVu oan en cua verify_v1 don vao EDACC / VoxPopuli (CONTEXT #58); day la phan validation, nguoi noi khong co trong naten. Ma: `experts/P4/e4_that_ngoai.py dung --mien`.\n")


def selftest() -> None:
    x = (0.1 * np.sin(2 * np.pi * 440 * np.arange(48000 * 4) / 48000)).astype(np.float32)
    with tempfile.TemporaryDirectory() as d:
        a, b = os.path.join(d, "a.wav"), os.path.join(d, "b.mp3")
        sf.write(a, x, 48000)
        subprocess.run([os.path.join(FFD, "ffmpeg"), "-v", "error", "-y", "-i", a, b], check=True)
        raw = open(b, "rb").read()
    assert sr_goc(raw) == 48000
    y = ve16k(raw)
    assert abs(len(y) / 16000 - 4.0) < 0.1, len(y)
    print("e4_that_ngoai selftest dat")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("buoc", choices=["dung", "selftest"])
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--hoc", action="store_true", help="E6: dung tap hoc am p4_hoc_am_ngoai")
    ap.add_argument("--hoi-thoai", dest="hoi_thoai", action="store_true", help="E4b: bo cham hoi thoai (datahive, yodas2, icsi)")
    ap.add_argument("--mien", action="store_true", help="E6b: tap hoc am dung mien p4_hoc_am_mien (EDACC / VoxPopuli validation)")
    a = ap.parse_args()
    (dung_mien() if a.mien else dung_hoi_thoai() if a.hoi_thoai else dung_hoc() if a.hoc else dung(a.n)) if a.buoc == "dung" else selftest()
