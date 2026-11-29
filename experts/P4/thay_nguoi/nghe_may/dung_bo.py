# -*- coding: utf-8 -*-
"""nghe_may (15/11): dung cua so am thanh cho audio-LLM. CPU, khong GPU.
  .venv/bin/python -X utf8 -B experts/P4/thay_nguoi/nghe_may/dung_bo.py
-> experts/P4/cache/thay_nguoi_nghe_may/{cua_so/<id>.wav, muc.jsonl}
Moi muc: {id, wav, bo, q[], nhan{...}, ...}. bo:
  S  hieu chinh moi noi / nghia: cua so +-3 s quanh cho sua natvi/naten goc (nhan 1) vs nguyen_ban (0)
  D  moi noi trong TEP DAI cao ve (cung mien ap dung): cua so quanh cho sua (1) vs cua so cach moi cho sua >= 10 s cung tep (0)
  M  nhac nen: nguyen_ban + nhac MUSAN o SMR 26/20/14 dB (1) vs sach / + on MUSAN-noise SNR 10-20 dB (0)
  K  so nguoi noi: 1 nguoi (cua so 8 s) vs noi 2 nguoi khac nhau cung kho (A ~4 s + khe 0,25 s + B ~4 s)
  T  giong may: natvi may_* (viXTTS) + TTS chung (MMS vie/eng, Kokoro en; sinh_tts.py) (1) vs nguyen_ban (0)
  A  ap dung: danh sach nghe, Luan Sach, app_zoom (+ nguon doi chung cung bo)
Loai khoi hieu chinh: meta.lockbox, tam_loai, ngoai_pham_vi; chinh_sach chi giu cho may_* (do, khong hoc, khong chia)."""
import glob
import zlib
import json
import os
import random
import sys

import numpy as np
import soundfile as sf

BASE = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, BASE)
import v6.common as C  # noqa: E402

OUT = os.path.join(BASE, "experts/P4/cache/thay_nguoi_nghe_may")
CS = os.path.join(OUT, "cua_so")
DL = "/data/work/longvnm/local/VoiceAudit_dl/models_ngoai/nghe_may"
SR = 16000
Q_ALL = ["splice", "sense", "music", "spk", "tts"]
rng = random.Random(1115)


def man(ds):
    return json.load(open(os.path.join(BASE, "data_labels/v6", ds, "manifest.json"), encoding="utf-8"))


def sach(r, cho_chinh_sach=False):
    m = r["meta"]
    return r.get("cfg") == "goc" and not (m.get("lockbox") or m.get("tam_loai") or m.get("ngoai_pham_vi")
                                          or (m.get("chinh_sach") and not cho_chinh_sach)) and os.path.exists(C.abs_wav(r["wav"]))


def doc(path, t0=0.0, t1=None):
    info = sf.info(path)
    a = int(max(0, t0) * info.samplerate)
    b = None if t1 is None else int(min(t1, info.duration) * info.samplerate)
    y, sr = sf.read(path, start=a, stop=b, dtype="float32", always_2d=True)
    y = y.mean(1)
    if sr != SR:
        import scipy.signal as ss
        y = ss.resample_poly(y, SR, sr).astype("float32")
    return y


def dai(path):
    return sf.info(path).duration


def cua(path, c, w=6.0):
    """cua so dai w quanh c, dich vao trong tep; tep ngan hon w -> ca tep."""
    d = dai(path)
    t0 = min(max(0.0, c - w / 2), max(0.0, d - w))
    return t0, min(d, t0 + w)


ITEMS = []


def ghi(uid, y, bo, q, nhan, **kw):
    p = os.path.join(CS, uid + ".wav")
    pk = float(np.abs(y).max()) if len(y) else 0.0
    sf.write(p, (y / pk * 0.95 if pk > 0.99 else y).astype("float32"), SR, subtype="PCM_16")
    ITEMS.append({"id": uid, "wav": p, "bo": bo, "q": q, "nhan": nhan, **kw})


def chon(recs, n, per_person=3):
    rng.shuffle(recs)
    out, cnt = [], {}
    for r in recs:
        p = r["meta"].get("person")
        if cnt.get(p, 0) < per_person:
            out.append(r)
            cnt[p] = cnt.get(p, 0) + 1
        if len(out) >= n:
            break
    return out


def diem_sua(e):
    return e["joint"] if e.get("op") == "xoa_loi" and e.get("joint") is not None else e["start"]


def rms(y):
    return float(np.sqrt(np.mean(y.astype("float64") ** 2)) + 1e-9)


# ---------------------------------------------------------------- hieu chinh tren natvi / naten
def bo_S_M_K_T():
    musan = sorted(glob.glob(os.path.join(DL, "musan/musan/music/**/*.wav"), recursive=True))
    noise = sorted(glob.glob(os.path.join(BASE, "data/musan_noise/noise/**/*.wav"), recursive=True))
    print("MUSAN music", len(musan), "noise", len(noise))
    for ds, lang in (("natvi", "vi"), ("naten", "en")):
        m = man(ds)
        nb = [r for r in m if r["kind"] in ("nguyen_ban", "nguyen_ban_vsasv") and sach(r) and r["meta"]["source"] != "vss"]   # vss = podcast: co the nhieu nguoi / nhac -> khong lam am tinh
        rng.shuffle(nb)
        used = set()

        def lay_nb(n, min_dur=0.0):
            out = []
            for r in nb:
                if r["id"] in used:
                    continue
                if min_dur and dai(C.abs_wav(r["wav"])) < min_dur:
                    continue
                used.add(r["id"])
                out.append(r)
                if len(out) >= n:
                    break
            return out

        # S: moi noi / nghia
        nhom = {"thuong": ("ghep_thay", "ghep_chen", "xoa_loi"), "ky": ("ghep_thay_ky", "ghep_chen_ky", "xoa_loi_ky"),
                "vung": ("ghep_thay_vung", "ghep_chen_vung", "xoa_loi_vung")}
        so = {"thuong": 40, "ky": 14, "vung": 14}
        npos = 0
        for muc, kinds in nhom.items():
            for k in kinds:
                for r in chon([r for r in m if r["kind"] == k and sach(r) and r["meta"]["source"] != "vss"], so[muc]):
                    e = r["meta"]["edits"][0]
                    p = C.abs_wav(r["wav"])
                    t0, t1 = cua(p, diem_sua(e))
                    ghi(f"S_{r['id']}", doc(p, t0, t1), "S", ["splice", "sense"], {"sua": 1},
                        lang=lang, kind=k, muc=muc, person=r["meta"]["person"], nguon=r["id"])
                    npos += 1
        for r in lay_nb(npos):
            p = C.abs_wav(r["wav"])
            t0, t1 = cua(p, rng.uniform(0, dai(p)))
            ghi(f"S_{r['id']}", doc(p, t0, t1), "S", ["splice", "sense"], {"sua": 0},
                lang=lang, kind="nguyen_ban", person=r["meta"]["person"], nguon=r["id"])

        used.clear()   # moi bo (cau hoi) rut lai tu dau: trong mot bo khong trung tep, giua cac bo duoc trung
        # M: nhac nen (MUSAN music), am tinh co ca on khong phai nhac
        conds = ["sach"] * 40 + ["on"] * 40 + ["nhac26"] * 27 + ["nhac20"] * 27 + ["nhac14"] * 27
        for r, cnd in zip(lay_nb(len(conds)), conds):
            p = C.abs_wav(r["wav"])
            t0, t1 = cua(p, rng.uniform(0, dai(p)))
            y = doc(p, t0, t1)
            info = {}
            if cnd != "sach":
                src = rng.choice(noise if cnd == "on" else musan)
                d = dai(src)
                a = rng.uniform(0, max(0.0, d - len(y) / SR))
                z = doc(src, a, a + len(y) / SR + 0.1)
                z = np.resize(z, len(y)) if len(z) else np.zeros_like(y)
                db = rng.uniform(10, 20) if cnd == "on" else float(cnd[4:])
                y = y + z * (rms(y) / rms(z)) * 10 ** (-db / 20)
                info = {"nguon_nen": os.path.basename(src), "db": round(db, 1)}
            ghi(f"M_{cnd}_{r['id']}", y, "M", ["music"], {"nhac": int(cnd.startswith("nhac"))},
                lang=lang, dk=cnd, person=r["meta"]["person"], nguon=r["id"], **info)

        used.clear()
        # K: so nguoi noi
        for r in lay_nb(100, min_dur=5.0):
            p = C.abs_wav(r["wav"])
            t0, t1 = cua(p, rng.uniform(0, dai(p)), 8.0)
            ghi(f"K1_{r['id']}", doc(p, t0, t1), "K", ["spk"], {"so_nguoi": 1},
                lang=lang, person=r["meta"]["person"], nguon=r["id"])
        pool = lay_nb(260, min_dur=4.0)
        by_src = {}
        for r in pool:
            by_src.setdefault(r["meta"]["source"], []).append(r)
        n2 = 0
        for src, rs in by_src.items():
            for i in range(0, len(rs) - 1, 2):
                a, b = rs[i], rs[i + 1]
                if a["meta"]["person"] == b["meta"]["person"] or n2 >= 100:
                    continue
                ya = doc(C.abs_wav(a["wav"]), 0.3, 0.3 + rng.uniform(3.5, 4.5))
                yb = doc(C.abs_wav(b["wav"]), 0.3, 0.3 + rng.uniform(3.5, 4.5))
                yb = yb * rms(ya) / rms(yb)
                gap = np.random.default_rng(n2).normal(0, rms(ya) * 0.01, int(0.25 * SR)).astype("float32")
                ghi(f"K2_{a['id']}__{b['id']}", np.concatenate([ya, gap, yb]), "K", ["spk"], {"so_nguoi": 2},
                    lang=lang, person=a["meta"]["person"] + "|" + b["meta"]["person"], nguon=a["id"] + "|" + b["id"], kho=src)
                n2 += 1

        used.clear()
        # T: giong may
        npos = 0
        for r in [r for r in m if r["kind"].startswith("may_") and sach(r, cho_chinh_sach=True)]:
            e = r["meta"]["edits"][0]
            p = C.abs_wav(r["wav"])
            c = dai(p) / 2 if r["kind"] == "may_ca_file" else (e["start"] + e["end"]) / 2
            t0, t1 = cua(p, c)
            ghi(f"T_{r['id']}", doc(p, t0, t1), "T", ["tts"], {"may": 1}, lang=lang, kieu=r["kind"] + ":viXTTS",
                person=r["meta"]["person"], nguon=r["id"])
            npos += 1
        for p in sorted(glob.glob(os.path.join(OUT, "tts_chung", lang, "*.wav"))):
            t0, t1 = cua(p, dai(p) / 2)
            ghi(f"T_{os.path.basename(p)[:-4]}", doc(p, t0, t1), "T", ["tts"], {"may": 1}, lang=lang,
                kieu="ca_file:" + os.path.basename(p).split("_")[0], person="tts", nguon=p)
            npos += 1
        for r in lay_nb(max(npos, 120)):
            p = C.abs_wav(r["wav"])
            t0, t1 = cua(p, rng.uniform(0, dai(p)))
            ghi(f"T_{r['id']}", doc(p, t0, t1), "T", ["tts"], {"may": 0}, lang=lang, kieu="nguyen_ban",
                person=r["meta"]["person"], nguon=r["id"])


# ---------------------------------------------------------------- tep dai: cua so ngau nhien xa cho sua
def cua_xa(p, edits, n, w=6.0, min_xa=10.0, seed=0):
    d = dai(p)
    pts = [diem_sua(e) for e in edits] + [e.get("end", e["start"]) for e in edits]
    r = random.Random(seed)
    out = []
    for _ in range(200):
        if len(out) >= n or d < w:
            break
        c = r.uniform(w / 2, d - w / 2)
        if all(abs(c - x) >= min_xa for x in pts) and all(abs(c - x) >= w for x in out):
            out.append(c)
    return out


def bo_D():
    for ds, lang in (("p4_cao_vi_dai", "vi"), ("p4_cao_en_dai", "en")):
        recs = [r for r in man(ds) if r["kind"] != "nguyen_ban" and sach(r)]
        for r in chon(recs, 100, per_person=1):
            p = C.abs_wav(r["wav"])
            e = rng.choice(r["meta"]["edits"])
            t0, t1 = cua(p, diem_sua(e))
            ghi(f"D1_{r['id']}", doc(p, t0, t1), "D", ["splice", "sense"], {"sua": 1}, lang=lang, kind=r["kind"],
                person=r["meta"]["person"], nguon=r["id"], t=round(t0, 2))
            for c in cua_xa(p, r["meta"]["edits"], 1, seed=zlib.crc32(r["id"].encode()) % 9999):
                t0, t1 = cua(p, c)
                ghi(f"D0_{r['id']}", doc(p, t0, t1), "D", ["splice", "sense"], {"sua": 0}, lang=lang, kind=r["kind"],
                    person=r["meta"]["person"], nguon=r["id"], t=round(t0, 2))


# ---------------------------------------------------------------- ap dung
def ds_nghe():
    """(bo, id) cua moi danh sach nghe tay."""
    out = []
    for f in ("nghe_tay.tsv", "nghe_tay_lo2b.tsv"):
        for l in open(os.path.join(BASE, "data_labels/v6/p4_cao_vi_dai", f), encoding="utf-8").read().splitlines()[1:]:
            out.append(("p4_cao_vi_dai", l.split("\t")[0], "vi_dai:" + f))
    for f, ds in (("nghe_ds.txt", "p4_cao_en_dai"), ("nghe_ds_d5.txt", "p4_cao_en_dai_d5")):
        for l in open(os.path.join(BASE, "data/scrape/cao_en_dai/meta", f), encoding="utf-8"):
            if l.strip():
                out.append((ds, l.strip(), "en_dai:" + f))
    for l in open(os.path.join(BASE, "data/scrape/cao_vi_hoithoai/meta/ds_nghe24.txt"), encoding="utf-8"):
        if l.strip():
            i = l.strip()
            out.append(("p4_cao_vi_hoithoai_ngoaile" if i.startswith("p4cvhn_") else "p4_cao_vi_hoithoai", i, "vi_hoithoai:ds_nghe24.txt"))
    # them 15/11 theo dieu phoi: sinh_o (100), p4_suatay_mp (24), hoi thoai DiariZen (2 x 24)
    for l in open(os.path.join(BASE, "experts/P4/thay_nguoi/sinh_o/danh_sach_nghe.tsv"), encoding="utf-8").read().splitlines()[1:]:
        x = l.split("\t")
        out.append((x[0], x[1], "sinh_o:danh_sach_nghe.tsv"))
    for l in open(os.path.join(BASE, "data_labels/v6/p4_suatay_mp/nghe_may.tsv"), encoding="utf-8").read().splitlines()[1:]:
        out.append(("p4_suatay_mp", l.split("\t")[0], "suatay_mp:nghe_may.tsv"))
    for ds in ("p4_cao_vi_hoithoai_dz", "p4_cao_vi_hoithoai_ngoaile_dz"):
        for l in open(os.path.join(BASE, f"experts/P4/n1115/dz_hoithoai/dem_o_{ds}.md"), encoding="utf-8"):
            x = [c.strip() for c in l.split("|")]
            if len(x) > 3 and x[1].isdigit():
                out.append((ds, x[2], f"dz:dem_o_{ds}.md"))
    return out


def so0(p, min_ms=5):
    """tam cac chuoi so 0 tuyet doi >= min_ms (giay)."""
    y = doc(p)
    z = np.concatenate([[0], (y == 0).astype(np.int8), [0]])
    dz = np.diff(z)
    a, b = np.where(dz == 1)[0], np.where(dz == -1)[0]
    k = (b - a) >= min_ms * SR / 1000
    return [((x + y_) / 2 / SR) for x, y_ in zip(a[k], b[k])]


def ap_dung_tep(ds, r, nhom, n_ngau, w_sua=True, q=None, zero=0):
    p = C.abs_wav(r["wav"])
    q = q or Q_ALL
    base = {"lang": r["meta"].get("lang"), "ds": ds, "rid": r["id"], "kind": r["kind"], "person": r["meta"].get("person"),
            "host_file": r["meta"].get("host_file"), "nhom": nhom}
    edits = [e for e in (r["meta"].get("edits") or []) if "start" in e]   # bo edit toan cuc (khu on ca tep ...)
    if w_sua:
        for j, e in enumerate(edits):
            t0, t1 = cua(p, diem_sua(e))
            ghi(f"A_{r['id']}_s{j}", doc(p, t0, t1), "A", q, {"sua": 1}, t=round(t0, 2), loai_cs="sua", **base)
    for j, c in enumerate(cua_xa(p, edits, n_ngau, seed=zlib.crc32(r["id"].encode()) % 9999)):
        t0, t1 = cua(p, c)
        ghi(f"A_{r['id']}_n{j}", doc(p, t0, t1), "A", q, {"sua": 0}, t=round(t0, 2), loai_cs="ngau_nhien", **base)
    if zero:
        zs = [c for c in so0(p) if all(abs(c - diem_sua(e)) > 10 for e in edits)]
        for j, c in enumerate(random.Random(7).sample(zs, min(zero, len(zs)))):
            t0, t1 = cua(p, c)
            ghi(f"A_{r['id']}_z{j}", doc(p, t0, t1), "A", ["splice"], {"sua": 0}, t=round(t0, 2), loai_cs="so0", **base)


def bo_A():
    mans = {}
    seen = set()
    for ds, rid, nhom in ds_nghe():
        mans.setdefault(ds, {r["id"]: r for r in man(ds)})
        r = mans[ds].get(rid)
        if r is None:
            print("KHONG THAY", ds, rid)
            continue
        if rid in seen:
            continue
        seen.add(rid)
        ap_dung_tep(ds, r, nhom, 3 if r["kind"] != "nguyen_ban" else 5)
    # Luan Sach: 2 nguon x 12 cua so + moi cho sua cua 8 ban ghi; doi chung: 40 nguon vi_dai khac x 4 cua so
    vd = list(man("p4_cao_vi_dai"))
    LS = "yt:UCqaZQy8Eh5vhgMkj9KZRaew"
    for r in vd:
        if r["meta"]["person"] == LS and r["id"] not in seen:
            ap_dung_tep("p4_cao_vi_dai", r, "luan_sach", 12 if r["kind"] == "nguyen_ban" else 0, q=["tts", "music", "spk"])
    khac = [r for r in vd if r["kind"] == "nguyen_ban" and r["meta"]["person"] != LS]
    for r in chon(khac, 40, per_person=1):
        ap_dung_tep("p4_cao_vi_dai", r, "doi_chung_vi_dai", 4, w_sua=False, q=["tts", "music", "spk"])
    # app_zoom: moi nguon (tep that) 6 cua so ngau nhien + 4 cua so quanh chuoi so 0; doi chung: 45 nguon en_dai (khong zoom)
    d5 = man("p4_cao_en_dai_d5")
    for r in d5:
        if r["kind"] == "nguyen_ban" and r["meta"].get("kenh") == "app_zoom" and r["id"] not in seen:
            ap_dung_tep("p4_cao_en_dai_d5", r, "app_zoom", 6, w_sua=False, q=["music", "spk", "tts", "splice"], zero=4)
    ed = [r for r in man("p4_cao_en_dai") if r["kind"] == "nguyen_ban" and sach(r)]
    for r in chon(ed, 45, per_person=1):
        ap_dung_tep("p4_cao_en_dai", r, "doi_chung_en_dai", 6, w_sua=False, q=["music", "spk", "tts", "splice"], zero=4)


if __name__ == "__main__":
    os.makedirs(CS, exist_ok=True)
    bo_S_M_K_T()
    bo_D()
    bo_A()
    with open(os.path.join(OUT, "muc.jsonl"), "w", encoding="utf-8") as f:
        for it in ITEMS:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    import collections
    print(len(ITEMS), "muc;", collections.Counter((it["bo"], it.get("lang")) for it in ITEMS))
    print("so cau hoi:", sum(len(it["q"]) for it in ITEMS))
