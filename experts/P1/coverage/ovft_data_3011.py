# -*- coding: utf-8 -*-
"""Hàng 20, bước 1-3 (NHAT_KY 2.70, Huấn duyệt dựng 30/11): dữ liệu tinh chỉnh seg-3.0 chỉ cho dòng «nói chồng».
Nguồn: p1_tunhien_v2 (YouTube CC BY, lời tự nhiên, nhãn «01 có khả năng»). Fold theo kênh: zlib.crc32(base) % 5.
  fold 0-1 → train · fold 2 → dev · fold 3-4 → bộ test mới p1_noichong_v3 (mở MỘT lần, do Claude).
Trộn như bo_sung_hang.py / bo_chon_2911.py: hai kênh khác nhau, cùng ngôn ngữ, RMS −23 dBFS mỗi nguồn, B lệch để tỉ lệ chồng
= |A∧B| / |A∨B| trên mặt nạ `k1.speech_mask` của từng nguồn gần đích nhất. Nhãn người nói (RTTM) = chính các mặt nạ đó.
Cùng giới = cùng phía ngưỡng F0 trung vị GEN_HZ (đo pyin như p1_noichong_v2), cặp liền nhau theo F0 (ΔF0 nhỏ). Không có nhãn giới tính thật.
Kênh đã dùng ở p1_noichong_v2 / p1_k1bosung_v1 bị loại (k1bosung = FLEURS + MUSAN, không có kênh YouTube).

  .venv/Scripts/python.exe experts/P1/coverage/ovft_data_3011.py selftest | f0 | train | dev | test | readme
(train / dev ghi vào D:/VoiceAudit/data/p1_train/noichong_ft_v1/; test ghi data_labels/v6/p1_noichong_v3)
"""
from __future__ import annotations

import collections
import datetime
import json
import math
import os
import random
import sys
import zlib

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "build_cond")]
import bo_chon_2911 as C  # noqa: E402  (meta_goc, f0_trung_vi, giua, doc)
import bo_sung_hang as B  # noqa: E402  (mat_na, ti_le_chong, tim_lech, tron, Ghi, ent)
import dung_bo as D  # noqa: E402

ROOT = D.ROOT
SR, HOP = 16000, 320
SRC_BO = os.path.join(ROOT, "data_labels", "v6", "p1_tunhien_v2")
OUT_TR = os.path.join(ROOT, "data", "p1_train", "noichong_ft_v1")
BO_TEST, PRE_TEST = "p1_noichong_v3", "p1nc3"
OUT_TEST = os.path.join(ROOT, "data_labels", "v6", BO_TEST)
GEN_HZ = 165.0                      # ngưỡng F0 trung vị nam / nữ (proxy, không phải nhãn giới tính)
NC_S = 12.0
MUC_TEST = (0, 5, 8, 12, 20, 40)
MIN_LOI_S, TOL_PP = 4.0, 0.025       # lọc nguồn / cặp (chốt TRƯỚC khi chạy mô hình nào): nguồn ≥ 4 s lời; mọi mức đo trong ±2,5 điểm % so với đích
N_TRAIN, SEED = 2000, 3011
P_SAME = 0.7
LOG = os.path.join(ROOT, ".tmp_v6", "results", "q3011_ovft.log")
TEN_SRC, ID_TR, SALT = "p1_tunhien_v2", "nft", "v3"   # tên bộ nguồn / tiền tố id train-dev / muối chọn tệp (ovft_data_1212 đổi; mặc định = bản 30/11)


def log(msg: str) -> None:
    line = f"{datetime.datetime.now():%F %T} [data] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


# ----------------------------------------------------------------------------- hàm thuần
def fold_cua(base: str) -> int:
    return zlib.crc32(base.encode()) % 5


def phan_fold(f: int) -> str:
    return "train" if f < 2 else "dev" if f == 2 else "test"


def gioi(f0: float) -> str:
    return "nam" if f0 < GEN_HZ else "nu"


def cap_cung_gioi(f0: dict, offset: int = 0) -> list[tuple[str, str]]:
    """Trong từng phía ngưỡng, xếp tăng theo F0, ghép (2k + offset, 2k + 1 + offset): ΔF0 nhỏ; mỗi kênh ≤ một lần mỗi offset."""
    out = []
    for g in ("nam", "nu"):
        s = sorted((k for k in f0 if gioi(f0[k]) == g), key=lambda k: (f0[k], k))[offset:]
        out += [(s[2 * k], s[2 * k + 1]) for k in range(len(s) // 2)]
    return out


def khoang(mask: np.ndarray, t0: float = 0.0) -> list[list[float]]:
    """Mặt nạ 20 ms → [[bắt đầu, kết thúc]] giây (dịch t0)."""
    m = np.concatenate([[0], mask.astype(np.int8), [0]])
    d = np.flatnonzero(np.diff(m))
    return [[round(t0 + a * HOP / SR, 3), round(t0 + b * HOP / SR, 3)] for a, b in zip(d[::2], d[1::2])]


def rttm(rid: str, segs: dict) -> list[str]:
    return [f"SPEAKER {rid} 1 {a:.3f} {b - a:.3f} <NA> <NA> {s} <NA> <NA>" for s, v in segs.items() for a, b in v]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5 / d
    return max(0.0, c - h), min(1.0, c + h)


# ----------------------------------------------------------------------------- nguồn
def kenh_nguon() -> dict:
    """kênh → {lang, fold, files[{file, dur_s}], person, recording, url, license}. Loại kênh đã dùng ở p1_noichong_v2."""
    cs = json.load(open(os.path.join(SRC_BO, "cases.json"), encoding="utf-8"))
    mm = {m["id"]: m for m in json.load(open(os.path.join(SRC_BO, "manifest.json"), encoding="utf-8"))}
    dung = {g["channel_id"] for g in json.load(open(os.path.join(ROOT, "data_labels", "v6", "p1_noichong_v2", "goc.json"), encoding="utf-8"))}
    for m in json.load(open(os.path.join(ROOT, "data_labels", "v6", "p1_k1bosung_v1", "manifest.json"), encoding="utf-8")):
        if m["meta"].get("channel_id"):
            dung.add(m["meta"]["channel_id"])
    out = {}
    for c in cs:
        meta = mm[os.path.basename(c["file"])[:-4]]["meta"]
        ch = meta["channel_id"]
        if ch in dung:
            continue
        assert c["base"] == f"yt:{ch}", (c["base"], ch)
        e = out.setdefault(ch, {"lang": meta["lang"], "fold": fold_cua(c["base"]), "person": meta["person"], "files": []})
        e["files"].append({"file": c["file"], "dur_s": round(sf.info(os.path.join(SRC_BO, c["file"])).duration, 2), "recording": meta["recording"],
                           "url": meta["url"], "license": meta["license"]})
    for e in out.values():
        e["files"].sort(key=lambda f: f["file"])
    return out


def cung_cap(e: dict, ch: str) -> list[dict]:
    """Các tệp ứng viên cho đoạn giữa NC_S giây, tất định: ưu tiên tệp ≥ NC_S giây, xoay vòng theo crc32."""
    ok = [f for f in e["files"] if f["dur_s"] >= NC_S] or sorted(e["files"], key=lambda f: -f["dur_s"])
    k = zlib.crc32((ch + SALT).encode()) % len(ok)
    return ok[k:] + ok[:k]


def f0_mot(args) -> tuple:
    """F0 trung vị đoạn giữa của tệp ứng viên đầu tiên đo được; trả (kênh, F0, tệp) hoặc (kênh, None, None) nếu mọi tệp quá ít khung hữu thanh."""
    ch, files = args
    for f in files:
        try:
            return ch, C.f0_trung_vi(C.giua(C.doc(os.path.join(SRC_BO, f["file"])))), f["file"]
        except ValueError:
            continue
    return ch, None, None


def f0_bang(nguon: dict) -> dict:
    p = os.path.join(OUT_TR, "f0_kenh.json")
    if os.path.exists(p):
        return json.load(open(p, encoding="utf-8"))
    from multiprocessing import Pool
    todo = [(ch, cung_cap(e, ch)) for ch, e in sorted(nguon.items())]
    with Pool(4) as pool:
        res = pool.map(f0_mot, todo, chunksize=4)
    out = {ch: {"f0_hz": round(v, 1), "tep_f0": f, "lang": nguon[ch]["lang"], "fold": nguon[ch]["fold"]} for ch, v, f in res if v is not None}
    log(f"F0: {len(out)}/{len(res)} kênh đo được; không đo được (bỏ khỏi mọi tập): {[ch for ch, v, f in res if v is None]}")
    os.makedirs(OUT_TR, exist_ok=True)
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return out


def tep(nguon: dict, f0: dict, ch: str) -> dict:
    """Tệp nguồn của kênh cho dev / test = đúng tệp đã đo F0."""
    return next(f for f in nguon[ch]["files"] if f["file"] == f0[ch]["tep_f0"])


def doc_nguon(f: dict, bat_dau: float | None = None, mau: int | None = None) -> tuple[np.ndarray, float]:
    """Đoạn NC_S giây từ tệp nguồn; bat_dau None = đoạn giữa (như p1_noichong_v2). Trả (x, giây bắt đầu)."""
    x = C.doc(os.path.join(SRC_BO, f["file"]))
    n = int(NC_S * SR)
    a = mau if mau is not None else max(0, (len(x) - n) // 2) if bat_dau is None else int(bat_dau * SR)
    return x[a: a + n], a / SR


# ----------------------------------------------------------------------------- trộn
def tron_mot(xa: np.ndarray, xb: np.ndarray, dich: float) -> dict:
    a, b = D.normalize(xa)[0], D.normalize(xb)[0]
    ma, mb = B.mat_na(a), B.mat_na(b)
    lech, do = B.tim_lech(ma, mb, dich)
    y, lvl = D.normalize(B.tron(a, b, lech))
    return {"y": y, "lech": lech, "do": do, "ma": ma, "mb": mb, "muc_rms": lvl,
            "segs": {"A": khoang(ma), "B": khoang(mb, lech * HOP / SR)}}


def ghi_mix(split: str, rid: str, r: dict) -> str:
    p = os.path.join(OUT_TR, split, rid + ".wav")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    sf.write(p, r["y"].astype(np.float32), SR, subtype="PCM_16")
    return p


def dong_manifest(split, rid, p, r, A, Bb, fa, fb, f0, dich, loai, sa, sb):
    return {"id": rid, "file": os.path.relpath(p, OUT_TR).replace("\\", "/"), "split": split, "lang": A["lang"], "kenh_a": fa, "kenh_b": fb,
            "loai_cap": loai, "f0_a_hz": f0[fa]["f0_hz"], "f0_b_hz": f0[fb]["f0_hz"], "dich_pct": round(100 * dich, 1),
            "noi_chong_pct_do": round(100 * r["do"], 2), "lech_b_s": round(r["lech"] * HOP / SR, 2), "do_dai_s": round(len(r["y"]) / SR, 2),
            "muc_rms_dbfs": round(r["muc_rms"], 2), "nguon_a": sa, "nguon_b": sb, "sha256": D.sha256(p), "segs": r["segs"]}


def nguon_ghi(f: dict, bd: float) -> dict:
    return {"file": f["file"], "bat_dau_s": round(bd, 2), "bat_dau_mau": int(round(bd * SR)), "sha256": D.sha256(os.path.join(SRC_BO, f["file"]))}


def dung_train(nguon: dict, f0: dict) -> None:
    rng = random.Random(SEED)
    ch_tr = {l: sorted(ch for ch, e in nguon.items() if e["lang"] == l and phan_fold(e["fold"]) == "train") for l in ("vi", "en")}
    r2 = random.Random(SEED + 1)

    def co_loi(ch: str) -> bool:                                             # kênh có cửa sổ 12 s với ≥ 3 s lời (VAD năng lượng)? Không thì bỏ khỏi train
        fl = [f for f in nguon[ch]["files"] if f["dur_s"] >= 6]
        return bool(fl) and any(loi_s(doc_nguon(f, r2.uniform(0, max(0.0, f["dur_s"] - NC_S)))[0]) >= 3.0 for f in (r2.choice(fl) for _ in range(20)))
    bo = {l: [ch for ch in v if not co_loi(ch)] for l, v in ch_tr.items()}
    ch_tr = {l: [ch for ch in v if ch not in bo[l]] for l, v in ch_tr.items()}
    log(f"train: kênh {{vi: {len(ch_tr['vi'])}, en: {len(ch_tr['en'])}}} (bỏ vì không có cửa sổ ≥ 3 s lời: {bo}), đích {N_TRAIN} hỗn hợp")
    man, rt = [], []
    for i in range(N_TRAIN):
        lang = "vi" if i % 10 < 6 else "en"                                    # ~ tỉ lệ số kênh train (vi 22 / en 13)
        same = rng.random() < P_SAME
        pool = ch_tr[lang]
        for _ in range(100):
            fa = rng.choice(pool)
            g = gioi(f0[fa]["f0_hz"])
            cand = [c for c in pool if c != fa and (gioi(f0[c]["f0_hz"]) == g) == same]
            if cand:
                break
        else:
            raise RuntimeError(f"không ghép được cặp {lang} same={same}")
        if same:                                                             # ưu tiên ΔF0 nhỏ: chọn ngẫu nhiên trong 3 kênh gần F0 nhất
            cand = sorted(cand, key=lambda c: abs(f0[c]["f0_hz"] - f0[fa]["f0_hz"]))[:3]
        fb = rng.choice(cand)
        dich = 0.0 if rng.random() < 0.1 else rng.uniform(0.01, 0.5)
        xs, ss = [], []
        for ch in (fa, fb):
            fl = [f for f in nguon[ch]["files"] if f["dur_s"] >= 6]
            for _ in range(20):                                              # cửa sổ có ≥ 3 s lời (VAD năng lượng), để đích chồng đạt được
                f = rng.choices(fl, weights=[x["dur_s"] for x in fl])[0]
                x, bd = doc_nguon(f, rng.uniform(0, max(0.0, f["dur_s"] - NC_S)))
                if loi_s(x) >= 3.0:                                  # (nếu 20 lần đều thiếu: giữ cửa sổ cuối; nhãn vẫn là số đo thật)
                    break
            xs.append(x)
            ss.append(nguon_ghi(f, bd))
        r = tron_mot(xs[0], xs[1], dich)
        rid = f"{ID_TR}_tr_{lang}_{i:05d}"
        p = ghi_mix("train", rid, r)
        man.append(dong_manifest("train", rid, p, r, nguon[fa], nguon[fb], fa, fb, f0, dich, "cung_gioi" if same else "khac_gioi", ss[0], ss[1]))
        rt += rttm(rid, r["segs"])
        if (i + 1) % 250 == 0:
            log(f"train {i + 1}/{N_TRAIN}")
    luu(man, rt, "train")


def luu(man: list, rt: list, split: str) -> None:
    json.dump(man, open(os.path.join(OUT_TR, f"manifest_{split}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    open(os.path.join(OUT_TR, f"{split}.rttm"), "w", encoding="utf-8").write("\n".join(rt) + "\n")
    log(f"{split}: {len(man)} hỗn hợp; đo chồng trung vị {np.median([m['noi_chong_pct_do'] for m in man]):.1f} %")


def loi_s(x: np.ndarray) -> float:
    return float(B.mat_na(D.normalize(x)[0]).sum()) * HOP / SR


def cap_cho(nguon: dict, f0: dict, phan: str) -> dict:
    """lang → cặp cùng giới (dev: offset 0 và 1) sau 2 bộ lọc chốt trước khi chạy mô hình nào:
    nguồn có ≥ MIN_LOI_S giây lời (VAD năng lượng); cặp đạt MỌI mức trong ±TOL_PP so với đích. Ghi số bị loại vào log."""
    out = {}
    for lang in ("vi", "en"):
        sub = {ch: f0[ch]["f0_hz"] for ch, e in nguon.items() if e["lang"] == lang and phan_fold(e["fold"]) == phan}
        dat = {ch: v for ch, v in sub.items() if loi_s(doc_nguon(tep(nguon, f0, ch))[0]) >= MIN_LOI_S}
        cps = cap_cung_gioi(dat, 0) + (cap_cung_gioi(dat, 1) if phan == "dev" else [])
        giu = []
        for fa, fb in cps:
            a, b = (D.normalize(doc_nguon(tep(nguon, f0, ch))[0])[0] for ch in (fa, fb))
            ma, mb = B.mat_na(a), B.mat_na(b)
            if all(abs(B.tim_lech(ma, mb, m / 100)[1] - m / 100) <= TOL_PP for m in MUC_TEST):
                giu.append((fa, fb))
        log(f"{phan} {lang}: {len(sub)} kênh → {len(dat)} có ≥ {MIN_LOI_S:g} s lời → {len(cps)} cặp cùng giới → {len(giu)} cặp đạt mọi mức ±{100 * TOL_PP:g} điểm %")
        out[lang] = giu
    return out


def dung_dev(nguon: dict, f0: dict) -> None:
    man, rt = [], []
    n = 0
    for lang, cps in cap_cho(nguon, f0, "dev").items():
        for fa, fb in cps:
            xs, ss = [], []
            for ch in (fa, fb):
                f = tep(nguon, f0, ch)
                x, bd = doc_nguon(f)
                xs.append(x)
                ss.append(nguon_ghi(f, bd))
            for muc in MUC_TEST:
                r = tron_mot(xs[0], xs[1], muc / 100)
                rid = f"{ID_TR}_dv_{lang}_{n:05d}"
                p = ghi_mix("dev", rid, r)
                m = dong_manifest("dev", rid, p, r, nguon[fa], nguon[fb], fa, fb, f0, muc / 100, "cung_gioi", ss[0], ss[1])
                m["ca"] = f"noichong.{muc}pct"
                m["mong_doi"] = "accept" if r["do"] <= 0.10 else "canh_bao"
                man.append(m)
                rt += rttm(rid, r["segs"])
                n += 1
    luu(man, rt, "dev")


def dung_test(nguon: dict, f0: dict) -> None:
    if os.path.exists(OUT_TEST):
        raise SystemExit(f"Đã có {OUT_TEST}; không ghi đè")
    B.BO, B.PRE, B.OUT = BO_TEST, PRE_TEST, OUT_TEST
    cps = cap_cho(nguon, f0, "test")
    os.makedirs(os.path.join(OUT_TEST, "_nguon"))
    g, gb, goc = B.Ghi(), {}, []
    for lang, cp in cps.items():
        for ch in sorted({c for p in cp for c in p}):
            f = tep(nguon, f0, ch)
            x, bd = doc_nguon(f)
            w = os.path.join(OUT_TEST, "_nguon", f"{PRE_TEST}{lang}_{len(gb):02d}.wav")
            sf.write(w, x, SR, subtype="FLOAT")
            e = nguon[ch]
            gb[ch] = {"id": os.path.basename(w)[:-4], "wav": w, "source": "yt", "person": e["person"], "license": f["license"], "lang": lang,
                      "channel_id": ch, "recording": f["recording"], "url": f["url"], "wav_goc": os.path.join(SRC_BO, f["file"]),
                      "sha_goc": D.sha256(os.path.join(SRC_BO, f["file"])), "bat_dau_s": round(bd, 2)}
            goc.append({**gb[ch], "f0_trung_vi_hz": f0[ch]["f0_hz"], "fold": e["fold"]})
    for lang, cp in cps.items():
        for fa, fb in cp:
            A, Bb = gb[fa], gb[fb]
            a, b = D.normalize(D.load(A["wav"]))[0], D.normalize(D.load(Bb["wav"]))[0]
            ma, mb = B.mat_na(a), B.mat_na(b)
            for muc in MUC_TEST:
                lech, do = B.tim_lech(ma, mb, muc / 100)
                md = "accept" if do <= 0.10 else "canh_bao"
                g.them("noichong", f"noichong.{muc}pct", lang, B.tron(a, b, lech), A, md, False,
                       [B.ent(A["wav"], A["license"], TEN_SRC), B.ent(Bb["wav"], Bb["license"], TEN_SRC)],
                       {"dich_pct": muc, "lech_b_s": round(lech * HOP / SR, 2), "muc_rms_tung_nguon_dbfs": D.LEVEL_DBFS, "nguoi_b": Bb["person"],
                        "nhom_f0": "cung_gioi", "f0_a_hz": f0[fa]["f0_hz"], "f0_b_hz": f0[fb]["f0_hz"],
                        "delta_f0_hz": round(abs(f0[fa]["f0_hz"] - f0[fb]["f0_hz"]), 1), "doan_giua_s": NC_S,
                        "goc_a": [D.rel(A["wav_goc"]), A["sha_goc"]], "goc_b": [D.rel(Bb["wav_goc"]), Bb["sha_goc"]]},
                       {"noi_chong_pct_do": round(100 * do, 2), "loi_a_s": round(float(ma.sum()) * HOP / SR, 2),
                        "loi_b_s": round(float(mb.sum()) * HOP / SR, 2)})
    for m, c, p in zip(g.man, g.cases, g.prov):                             # nguồn thật (lockbox: yt:<channel_id>), cờ ngoài phạm vi
        A = gb[next(k for k, v in gb.items() if v["id"] == m["src"])]
        m["meta"] = {**m["meta"], **{k: v for k, v in C.meta_goc(A, "nói chồng").items() if k not in ("level1", "level2", "edits")}}
        c["noi_chong_pct_do"] = p["do_lai"]["noi_chong_pct_do"]
    assert len({m["id"] for m in g.man}) == len(g.man)
    C.ghi_json(os.path.join(OUT_TEST, "manifest.json"), g.man)
    C.ghi_json(os.path.join(OUT_TEST, "cases.json"), g.cases)
    C.ghi_json(os.path.join(OUT_TEST, "goc.json"), goc)
    with open(os.path.join(OUT_TEST, "provenance.jsonl"), "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in g.prov)
    log(f"test: {len(g.man)} tệp → {D.rel(OUT_TEST)}")
    log(str(collections.Counter((c["ca"], c["mong_doi"]) for c in g.cases)))


# ----------------------------------------------------------------------------- thẻ bộ
def thong_ke_test() -> tuple[list, dict]:
    cs = json.load(open(os.path.join(OUT_TEST, "cases.json"), encoding="utf-8"))
    mn = {m["id"]: m for m in json.load(open(os.path.join(OUT_TEST, "manifest.json"), encoding="utf-8"))}
    prov = {json.loads(x)["id"]: json.loads(x) for x in open(os.path.join(OUT_TEST, "provenance.jsonl"), encoding="utf-8")}
    cell = collections.defaultdict(lambda: {"n": 0, "vi": 0, "en": 0, "nguoi": set(), "do": []})
    for c in cs:
        rid = os.path.basename(c["file"])[:-4]
        m, p = mn[rid]["meta"], prov[rid]
        t = cell[(c["ca"], c["mong_doi"])]
        t["n"] += 1
        t[m["lang"]] += 1
        t["nguoi"] |= {m["person"], p["tham_so"]["nguoi_b"]}
        t["do"].append(p["do_lai"]["noi_chong_pct_do"])
    return cs, cell


def the_bo_test() -> None:
    cs, cell = thong_ke_test()
    ng = len({x for t in cell.values() for x in t["nguoi"]})
    L = [f"# Thẻ bộ `{BO_TEST}`", "",
         "- **Là gì:** bộ TEST mới cho hàng Nói chồng ≤ 10 % (hướng hàng 20, NHAT_KY 2.70): hai kênh YouTube khác nhau, cùng ngôn ngữ, **cặp cùng giới** "
         "(cùng phía ngưỡng F0 trung vị 165 Hz, ΔF0 nhỏ). **Chưa mở: chỉ chấm một lần**, sau khi Huấn duyệt cách chọn trên dev.",
         f"- **Ngày dựng:** {datetime.date.today().isoformat()} · **Ai làm:** Huấn (P1) duyệt dựng 30/11; mã `experts/P1/coverage/ovft_data_3011.py` do Claude Code viết.",
         f"- **Cách làm:** `ovft_data_3011.py test` (seed {SEED}). Nguồn: `p1_tunhien_v2`, kênh fold 3-4 (`zlib.crc32(base) % 5`, base = `yt:<channel_id>`), "
         "bỏ kênh đã dùng ở `p1_noichong_v2` / `p1_k1bosung_v1` (0 kênh trùng). Mỗi kênh một đoạn giữa 12 s (`_nguon/`; chọn tệp ≥ 12 s tất định theo crc32). "
         "Hai nguồn cùng RMS −23 dBFS, trộn như `bo_sung_hang.py` (`tim_lech`): B lệch sao cho tỉ lệ chồng đo trên mặt nạ nguồn gần đích nhất. "
         "Cùng một cặp xuất hiện ở cả 6 mức. **Lọc chốt trước khi chạy mô hình nào** (bản 1 nằm ở `data_labels/v6/_quarantine/p1_noichong_v3_ban1_3011`, lý do ở `LY_DO.jsonl`): "
         f"mỗi nguồn ≥ {MIN_LOI_S:g} s lời theo VAD năng lượng; giữ cặp chỉ khi MỌI mức đo trong ±{100 * TOL_PP:g} điểm % so với đích (bản 1: 9/186 tệp ở ô 12 / 20 / 40 % "
         "đo ≤ 10 % vì một nguồn gần như không có lời theo VAD).",
         "- **Nguồn + giấy phép:** YouTube Creative Commons Attribution, kênh không chuyên (thẻ `p1_tunhien_v2`). Từng tệp: `provenance.jsonl`.",
         "- **Nguồn nhãn:** tỉ lệ chồng = |A∧B| / |A∨B| là **số đo** trên mặt nạ `k1.speech_mask` (VAD năng lượng, khác phương pháp với pyannote) của từng nguồn "
         "trước khi trộn; ghi ở `provenance.jsonl: do_lai.noi_chong_pct_do` và ở `cases.json: noi_chong_pct_do`. "
         "`mong_doi` = accept khi đo ≤ 10 %, cảnh báo «nói chồng» khi đo > 10 %; không có ca biên (`ca_bien` = false). "
         "Phép đo độc lập (luật P1 §3.6) là dựng lại từ tệp nguồn: `ovft_data_3011.py kiem`.",
         "- **Cờ:** mọi bản ghi `ngoai_pham_vi` (chỉ thử K1, không học / chấm hệ thống).",
         "- **Hạn chế:** lời tự nhiên nhưng hai người không thật sự hội thoại (trộn nhân tạo); nền hai bản ghi cộng lại; mỗi nguồn là đoạn giữa 12 s; "
         "giới tính là proxy F0 (không có nhãn thật); VAD năng lượng có thể tính tiếng thở / nền là lời; chưa nghe tay. "
         "Nhãn kênh khác nhau không bảo đảm khác người thật (một người có thể có hai kênh).",
         f"- **Số tệp:** {len(cs)} · **số kênh (người nói):** {ng}", "",
         "| ca | đáp án | số tệp | vi | en | số người nói | đo chồng min / trung vị / max (%) |", "|---|---|---|---|---|---|---|"]
    for (ca, md), t in sorted(cell.items(), key=lambda kv: int(kv[0][0].split(".")[1][:-3])):
        v = np.array(t["do"])
        L.append(f"| {ca} | {md} | {t['n']} | {t['vi']} | {t['en']} | {len(t['nguoi'])} | {v.min():.1f} / {np.median(v):.1f} / {v.max():.1f} |")
    L += ["", "- **Đã kiểm:** *(điền sau)*"]
    open(os.path.join(OUT_TEST, "README.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")


def the_bo_train(man_tr: list, man_dv: list, nguon: dict, f0: dict) -> None:
    def dem(man):
        c = collections.Counter((m["lang"], m["loai_cap"]) for m in man)
        kenh = {l: len({k for m in man for k in (m["kenh_a"], m["kenh_b"]) if m["lang"] == l}) for l in ("vi", "en")}
        return c, kenh
    ct, kt = dem(man_tr)
    cd, kd = dem(man_dv)
    lech = {"vi": 0, "en": 0}
    L = ["# Thẻ bộ `noichong_ft_v1` (dữ liệu tinh chỉnh seg-3.0 cho dòng nói chồng)", "",
         "- **Là gì:** hỗn hợp hai người nói để tinh chỉnh pyannote segmentation-3.0 CHỈ cho `overlap_share` của K1 (hàng 20). Thiết kế: NHAT_KY 2.70. "
         "**KHÔNG nằm trong `data_labels`** (không phải bộ chấm; không nộp).",
         f"- **Ngày dựng:** {datetime.date.today().isoformat()} · mã `experts/P1/coverage/ovft_data_3011.py` (seed {SEED}), Claude Code theo lệnh Huấn 30/11.",
         "- **Nguồn + giấy phép:** `p1_tunhien_v2` (YouTube, Creative Commons Attribution, kênh không chuyên). Chia theo kênh `zlib.crc32('yt:'+channel_id) % 5`: "
         "fold 0-1 train · fold 2 dev · fold 3-4 dành cho `p1_noichong_v3`. Trong dữ liệu thật **không có kênh nào ở fold 0**, nên train = fold 1.",
         "- **Cách trộn:** hai kênh khác nhau cùng ngôn ngữ, mỗi nguồn chuẩn hoá RMS −23 dBFS, B lệch cho tỉ lệ chồng (|A∧B|/|A∨B| trên mặt nạ `k1.speech_mask`) "
         "gần đích nhất (`bo_sung_hang.tim_lech`). Train: nguồn là cửa sổ ngẫu nhiên 12 s; đích chồng 10 % = 0 (B sau A 0,3 s), 90 % ~ U(1, 50) %; "
         "70 % cặp cùng giới (chọn B trong 3 kênh có F0 gần nhất), 30 % khác giới. Dev: đoạn giữa 12 s như `p1_noichong_v2`, chỉ cặp cùng giới (mỗi kênh tối đa hai cặp), mức 0 / 5 / 8 / 12 / 20 / 40 %. "
         f"Lọc (chốt trước khi chạy mô hình nào): nguồn dev / test ≥ {MIN_LOI_S:g} s lời (VAD năng lượng) và mọi mức trong ±{100 * TOL_PP:g} điểm % so với đích; "
         "cửa sổ train ≥ 3 s lời, kênh không có cửa sổ như vậy bị bỏ khỏi train. Bản dựng đầu (chưa lọc) nằm ở `_quarantine/ban1`.",
         f"- **Giới tính:** proxy F0 trung vị pyin (`f0_kenh.json`), ngưỡng {GEN_HZ:g} Hz; không có nhãn thật.",
         "- **Nhãn:** RTTM hai người (`train.rttm`, `dev.rttm`) = các khoảng của mặt nạ `k1.speech_mask` từng nguồn (dịch theo độ lệch B). Cùng định nghĩa với nhãn "
         "tỉ lệ chồng của `p1_noichong_v2` / `v3`. Đo độc lập: `ovft_data_3011.py kiem` dựng lại mặt nạ từ tệp nguồn + tệp đầu ra.",
         "- **Hạn chế:** nhãn từ VAD năng lượng (nhiễu: tiếng thở, nền); ít kênh train (vi 22, en 13); trộn nhân tạo; chưa nghe tay.",
         f"- **Số hỗn hợp:** train {len(man_tr)} · dev {len(man_dv)}.",
         f"- **Kênh dùng:** train vi {kt['vi']}, en {kt['en']} · dev vi {kd['vi']}, en {kd['en']}.",
         f"- **Cặp train:** {dict(ct)} · **cặp dev:** {dict(cd)}", ""]
    open(os.path.join(OUT_TR, "README.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")


# ----------------------------------------------------------------------------- kiểm độc lập
def kiem(chi_test: bool = False) -> None:
    """Dựng lại mặt nạ từ TỆP NGUỒN (_nguon / tệp YouTube gốc) và so với tệp đầu ra + nhãn ghi: số đo độc lập trên đầu ra (P1 §3.6)."""
    loi = []
    if os.path.exists(OUT_TEST):
        prov = [json.loads(x) for x in open(os.path.join(OUT_TEST, "provenance.jsonl"), encoding="utf-8")]
        for p in prov:
            y, sr = sf.read(os.path.join(ROOT, p["file"]), dtype="float64")
            if sr != SR or y.ndim != 1 or D.sha256(os.path.join(ROOT, p["file"])) != p["sha256"] or np.max(np.abs(y)) >= 1.0:
                loi.append((p["id"], "định dạng / sha256 / cắt đỉnh"))
            ga = [D.load(os.path.join(ROOT, s["path"])) for s in p["nguon"]]
            a, b = (D.normalize(x)[0] for x in ga)
            lech = int(round(p["tham_so"]["lech_b_s"] * SR / HOP))
            z = D.normalize(B.tron(a, b, lech))[0]
            if len(z) != len(y) or np.corrcoef(z, y)[0, 1] < 0.9999:
                loi.append((p["id"], "tệp không khớp phép trộn ghi"))
            tl = 100 * B.ti_le_chong(B.mat_na(a), B.mat_na(b), lech)
            if abs(tl - p["do_lai"]["noi_chong_pct_do"]) > 0.05:
                loi.append((p["id"], f"đo lại {tl:.2f} ≠ ghi {p['do_lai']['noi_chong_pct_do']}"))
            if (p["do_lai"]["noi_chong_pct_do"] <= 10) != (p["mong_doi"] == "accept"):
                loi.append((p["id"], "mong_doi không khớp ngưỡng 10 %"))
            gx = [C.giua(C.doc(os.path.join(ROOT, g[0]))) for g in (p["tham_so"]["goc_a"], p["tham_so"]["goc_b"])]   # nguồn _nguon = đoạn giữa của tệp gốc
            if any(len(g) != len(s) or np.abs(g - s).max() > 1e-6 for g, s in zip(gx, ga)):
                loi.append((p["id"], "_nguon không phải đoạn giữa của tệp gốc"))
        log(f"kiem test: {len(prov)} tệp, lỗi {len(loi)} {loi[:5]}")
    for split in ("train", "dev"):
        pm = os.path.join(OUT_TR, f"manifest_{split}.json")
        if chi_test or not os.path.exists(pm):
            continue
        man = json.load(open(pm, encoding="utf-8"))
        rng = random.Random(1)
        for m in rng.sample(man, min(60, len(man))):                          # mẫu 60 hỗn hợp / split
            p = os.path.join(OUT_TR, m["file"])
            y, _ = sf.read(p, dtype="float64")
            xa, _ = doc_nguon({"file": m["nguon_a"]["file"]}, mau=m["nguon_a"]["bat_dau_mau"])
            xb, _ = doc_nguon({"file": m["nguon_b"]["file"]}, mau=m["nguon_b"]["bat_dau_mau"])
            a, b = D.normalize(xa)[0], D.normalize(xb)[0]
            lech = int(round(m["lech_b_s"] * SR / HOP))
            z = D.normalize(B.tron(a, b, lech))[0]
            tl = 100 * B.ti_le_chong(B.mat_na(a), B.mat_na(b), lech)
            if D.sha256(p) != m["sha256"] or len(z) != len(y) or np.corrcoef(z, y)[0, 1] < 0.9999 or abs(tl - m["noi_chong_pct_do"]) > 0.05:
                loi.append((m["id"], "không khớp nguồn / nhãn"))
            gx = {k: sorted(m["segs"][k]) for k in "AB"}
            if gx["A"] != khoang(B.mat_na(a)) or gx["B"] != khoang(B.mat_na(b), lech * HOP / SR):
                loi.append((m["id"], "RTTM không khớp mặt nạ dựng lại"))
        log(f"kiem {split}: mẫu 60, lỗi tích luỹ {len(loi)} {loi[:5]}")
    if loi:
        raise SystemExit(1)
    log("kiem dat")


# ----------------------------------------------------------------------------- chính
def selftest() -> None:
    assert fold_cua("yt:UC35mCo0HtVcFoYXyv44PgFQ") == zlib.crc32(b"yt:UC35mCo0HtVcFoYXyv44PgFQ") % 5
    assert [phan_fold(f) for f in range(5)] == ["train", "train", "dev", "test", "test"]
    f0 = {"a": 100, "b": 105, "c": 130, "d": 200, "e": 210, "f": 250, "g": 260}
    assert cap_cung_gioi(f0) == [("a", "b"), ("d", "e"), ("f", "g")], cap_cung_gioi(f0)      # c (nam, lẻ) bị bỏ; không có cặp chéo giới
    assert cap_cung_gioi(f0, 1) == [("b", "c"), ("e", "f")]
    m = np.array([0, 1, 1, 0, 1, 1, 1, 0], bool)
    assert khoang(m, 1.0) == [[1.02, 1.06], [1.08, 1.14]], khoang(m, 1.0)
    assert rttm("x", {"A": [[0.0, 1.5]]}) == ["SPEAKER x 1 0.000 1.500 <NA> <NA> A <NA> <NA>"]
    lo, hi = wilson(23, 24)
    assert abs(lo - 0.798) < 0.002 and hi > 0.99, (lo, hi)
    x = np.sin(np.arange(12 * SR) * 0.05) * 0.1
    r = tron_mot(x, x, 0.0)
    assert r["do"] == 0.0 and np.max(np.abs(r["y"])) <= 0.99 and len(r["y"]) > 24 * SR
    print("ovft_data_3011 selftest dat")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1]
    if cmd == "selftest":
        return selftest()
    if cmd == "kiem":
        return kiem(chi_test=len(sys.argv) > 2 and sys.argv[2] == "test")
    nguon = kenh_nguon()
    log(f"kênh nguồn: {collections.Counter((e['lang'], phan_fold(e['fold'])) for e in nguon.values())}")
    f0 = f0_bang(nguon)
    nguon = {ch: e for ch, e in nguon.items() if ch in f0}
    if cmd == "f0":
        log(f"f0 xong: {len(f0)} kênh")
    elif cmd == "train":
        dung_train(nguon, f0)
    elif cmd == "dev":
        dung_dev(nguon, f0)
    elif cmd == "test":
        dung_test(nguon, f0)
        the_bo_test()
    elif cmd == "readme_test":
        the_bo_test()
    elif cmd == "readme":
        the_bo_train(json.load(open(os.path.join(OUT_TR, "manifest_train.json"), encoding="utf-8")),
                     json.load(open(os.path.join(OUT_TR, "manifest_dev.json"), encoding="utf-8")), nguon, f0)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
