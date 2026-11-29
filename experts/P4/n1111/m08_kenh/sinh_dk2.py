# -*- coding: utf-8 -*-
"""m08_kenh (11/11) — bo cham T4.5 thu hai `m08_dieukien2` (sua phep do, de xuat 1 cua lanes/P4/nghien_cuu_1111/m08_kenh.md).
Ghep tu experts/P4/sinh_dieu_kien.py + sinh_dieu_kien_kenh.py (khong sua ban goc; import ham thuan cua chung):
  - on10b / on10c / on25b: on tu ngan hang MS-SNSD + DEMAND (cache/n1111_m08_kenh/on/test) KHONG giao 60 tep MUSAN FT-4v da hoc; SNR theo RMS ca tep
    (them_on cua sinh_dieu_kien); on10b va on10c la HAI lan rut on khac nhau (tang n).
  - aac_24, aac_32, opus_32, mp3_128: 4 cau hinh nen >= 24 kbps cua P0 (v6.common.CODEC_CONFIGS) ma T4.5 chua co; ma bang v6.phone.channels.apply.
  - Nguon CU (S_old = nguon cua p4_dieukien, de ghep doi voi on10 cu): 7 dieu kien tren.
  - Nguon MOI (S_new, cung luat chon nhu chon_nguon, seed 1, ngoai S_old): 7 dieu kien tren + on10 (MUSAN cu, nhu p4_dieukien) + 3 kenh app
    (app_zalo_tin_nhan, app_goi_ghi_lai, app_volte_ghi_cuoc_goi) -> tang n cho on10 / kenh app.
  id m8dk2_<cond>_<id goc> (do_dieu_kien tach cond = id[:-len(src)-1].split('_', 1)[1]); edits giu nguyen (channels.align bu tre).
Can ffmpeg static (libvo_amrwbenc) trong PATH cho VoLTE.
  python experts/P4/n1111/m08_kenh/sinh_dk2.py [--jobs 1] [--n 40 --n-that 120 --seed 1]
  python experts/P4/n1111/m08_kenh/sinh_dk2.py --smoke        (2 nguon cu + 2 moi -> cache/n1111_m08_kenh/smoke, khong ghi data_labels)
  python experts/P4/n1111/m08_kenh/sinh_dk2.py selftest"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import random
import sys
import time
import zlib

import numpy as np
import soundfile as sf

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
from experts.P4 import common as C  # noqa: E402
from experts.P4.sinh_dieu_kien import KINDS, MUSAN, doc_on, them_on  # noqa: E402

BO, TT = "m08_dieukien2", "m8dk2"
CACHE = os.path.join(KHO, "experts", "P4", "cache", "n1111_m08_kenh")
ON_TEST = os.path.join(CACHE, "on", "test")
NEN = ("aac_24", "aac_32", "opus_32", "mp3_128")
APP = ("app_zalo_tin_nhan", "app_goi_ghi_lai", "app_volte_ghi_cuoc_goi")
ON_MOI = {"on10b": (10, "b"), "on10c": (10, "c"), "on25b": (25, "d")}
COND_CU = list(ON_MOI) + list(NEN)
COND_MOI = ["on10"] + list(ON_MOI) + list(NEN) + list(APP)


def ten(cond: str, src: str) -> str:
    return f"{TT}_{cond}_{src}"


def ban_ghi(e: dict, cond: str, bo: str, cmeta: dict) -> dict:
    """ban ghi manifest moi (ham thuan): copy e, id / src / wav / meta.host_file / meta.cond."""
    r = copy.deepcopy({k: v for k, v in e.items() if not k.startswith("_")})
    r["id"], r["src"], r["cfg"] = ten(cond, e["id"]), e["id"], "goc"
    r["wav"] = f"../v6/{bo}/{e['kind']}/{r['id']}.wav"
    r["meta"].pop("cond", None)
    r["meta"]["host_file"] = e["id"]
    r["meta"]["cond"] = {"host_file_goc": e["meta"].get("host_file"), **cmeta}
    return r


def nguon_goc() -> dict:
    """id -> ban ghi natvi / naten goc hop le (co wav + khung XLS-R, dung_de_hoc, qua lockbox Guard), co khoa _wav."""
    from v6.data.kiem_bo import dung_de_hoc
    from v6.data.lockbox import Guard
    out = {}
    for s in ("natvi", "naten"):
        g = Guard(set_name=s, allow_unknown_ids=True)
        for e in json.load(open(os.path.join(KHO, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            w = os.path.normpath(os.path.join(C.D.V4, e["wav"])) if e.get("wav") else ""
            if (e["cfg"] == "goc" and w and dung_de_hoc(e) and not e["meta"].get("lockbox") and g.why(e) is None and os.path.exists(w)
                    and os.path.exists(os.path.join(C.D.FR, e["id"] + ".npy"))):
                e["_wav"] = w
                out[e["id"]] = e
    return out


def chon_moi(goc: dict, loai: set, n: int, n_that: int, seed: int) -> list:
    """nhu sinh_dieu_kien.chon_nguon (n / kieu / ngon ngu + n_that nguyen_ban xen ke nguon), nhung NGOAI `loai` (ham thuan theo goc)."""
    rd, sel = random.Random(seed), []
    for lg in ("vi", "en"):
        recs = [e for i, e in sorted(goc.items()) if e["meta"].get("lang") == lg and i not in loai]
        chosen = []
        for k in KINDS:
            c = [e for e in recs if e["kind"] == k]
            chosen += rd.sample(c, min(n, len(c)))
        srcs = {e["meta"].get("source") for e in chosen}
        that = [e for e in recs if e["kind"] == "nguyen_ban" and e["meta"].get("source") in srcs]
        rd.shuffle(that)
        by = {}
        for e in sorted(that, key=lambda e: str(e["meta"].get("source"))):
            by.setdefault(e["meta"]["source"], []).append(e)
        rr = [e for grp in zip(*by.values()) for e in grp] if by else []
        rr += [e for g in by.values() for e in g if e not in rr]
        sel += chosen + rr[:n_that]
    return sel


def xu_ly(e: dict, conds: list, outdir: str, bo: str, bank_moi: list, bank_cu: list) -> tuple[list, list]:
    from v6.phone import channels
    x, sr = sf.read(e["_wav"], dtype="float32")
    x = x.mean(1) if x.ndim > 1 else x
    assert sr == 16000, (e["id"], sr)
    out, err = [], []
    for cond in conds:
        rid = ten(cond, e["id"])
        p = os.path.join(outdir, e["kind"], rid + ".wav")
        try:
            if cond in ON_MOI:
                snr, h = ON_MOI[cond]
                nz, nm = doc_on(bank_moi, len(x), np.random.default_rng(zlib.crc32((e["id"] + h).encode())))
                cm = {"truc": "on", "gia_tri": snr, "on": nm, "ngan_hang": "MS-SNSD + DEMAND (khong giao MUSAN-60)"}
                y = them_on(x, nz, snr)
            elif cond == "on10":                                        # nhu sinh_dieu_kien.xu_ly: rng crc32(id), lan rut dau tien
                nz, nm = doc_on(bank_cu, len(x), np.random.default_rng(zlib.crc32(e["id"].encode())))
                cm = {"truc": "on", "gia_tri": 10, "on": nm, "ngan_hang": "MUSAN-60 (nhu p4_dieukien)"}
                y = them_on(x, nz, 10)
            else:
                y, m = channels.apply(x, cond, zlib.crc32(e["id"].encode()) % 2 ** 31)
                cm = {"truc": "kenh_ung_dung" if cond in APP else "nen", "gia_tri": cond, "mo_ta": m["mo_ta"], "ma": "v6.phone.channels (P0 24/10)"}
            y = np.asarray(y, np.float32)[:len(x)]
            pk = float(np.abs(y).max())
            if pk > 0.99:
                y = y * 0.99 / pk
            if not os.path.exists(p):
                os.makedirs(os.path.dirname(p), exist_ok=True)
                sf.write(p + ".tmp.wav", y, 16000, subtype="PCM_16")
                os.replace(p + ".tmp.wav", p)
            out.append(ban_ghi(e, cond, bo, cm))
        except Exception as ex:                                         # noqa: BLE001 - ghi loi, chay tiep
            err.append((e["id"], cond, f"{type(ex).__name__}: {ex}"[:200]))
    return out, err


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--n-that", dest="n_that", type=int, default=120)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    bank_moi = sorted(glob.glob(os.path.join(ON_TEST, "*.wav")))
    bank_cu = sorted(glob.glob(os.path.join(MUSAN, "**", "*.wav"), recursive=True))
    assert len(bank_moi) >= 20 and len(bank_cu) == 60, (len(bank_moi), len(bank_cu))
    assert not {os.path.basename(p) for p in bank_moi} & {os.path.basename(p) for p in bank_cu}
    goc = nguon_goc()
    dk = json.load(open(os.path.join(KHO, "data_labels", "v6", "p4_dieukien", "manifest.json"), encoding="utf-8"))
    dkk = json.load(open(os.path.join(KHO, "data_labels", "v6", "p4_dieukien_kenh", "manifest.json"), encoding="utf-8"))
    s_cu = sorted({r["src"] for r in dk} & set(goc))
    moi = chon_moi(goc, {r["src"] for r in dk} | {r["src"] for r in dkk}, a.n, a.n_that, a.seed)
    viec = [(goc[s], COND_CU) for s in s_cu] + [(e, COND_MOI) for e in moi]
    if a.smoke:
        viec = viec[:2] + viec[len(s_cu):len(s_cu) + 1] + [v for v in viec[len(s_cu):] if v[0]["kind"] == "nguyen_ban"][:1]
    bo = BO if not a.smoke else "m08_smoke"
    outdir = os.path.join(KHO, "data_labels", "v6", BO) if not a.smoke else os.path.join(CACHE, "smoke")
    print(f"nguon cu {len(s_cu)}, nguon moi {len(moi)} ({sum(e['kind'] == 'nguyen_ban' for e in moi)} that), {sum(len(c) for _, c in viec)} ban ghi; "
          f"on moi {len(bank_moi)} tep, MUSAN {len(bank_cu)} tep -> {outdir}", flush=True)
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=a.jobs, batch_size=4, verbose=5)(delayed(xu_ly)(e, c, outdir, bo, bank_moi, bank_cu) for e, c in viec)
    recs, errs = [r for rs, _ in res for r in rs], [x for _, es in res for x in es]
    os.makedirs(outdir, exist_ok=True)
    mp = os.path.join(outdir, "manifest.json")
    json.dump(recs, open(mp, "w", encoding="utf-8"), ensure_ascii=False)
    import collections
    ck = collections.Counter((r["meta"]["cond"]["gia_tri"] if r["meta"]["cond"]["truc"] != "on" else
                              ("on10b" if "_on10b_" in r["id"] else "on10c" if "_on10c_" in r["id"] else "on25b" if "_on25b_" in r["id"] else "on10"),
                              r["meta"]["lang"]) for r in recs)
    open(os.path.join(outdir, "README.md"), "w", encoding="utf-8").write(
        f"# {bo} — T4.5 do lai (m08_kenh, {time.strftime('%d/%m/%Y')}; chi CHAM, khong hoc)\n\n" + (__doc__ or "") +
        f"\n\n{len(recs)} ban ghi, {len({r['src'] for r in recs})} nguon, loi bo qua {len(errs)}, {time.time() - t0:.0f} s. "
        f"On moi: {len(bank_moi)} tep ({', '.join(sorted({os.path.basename(p) for p in bank_moi})[:60])}).\n\n"
        "| cond | vi | en |\n|---|---|---|\n" + "".join(f"| {c} | {ck.get((c, 'vi'), 0)} | {ck.get((c, 'en'), 0)} |\n" for c in sorted({k for k, _ in ck}))
        + ("\nLoi:\n" + "\n".join(f"- {i} {c}: {m}" for i, c, m in errs[:50]) if errs else ""))
    print(f"{len(recs)} ban ghi -> {mp}; loi {len(errs)} {errs[:3]}")
    if errs and len(errs) > 0.01 * max(1, len(recs)):
        sys.exit(2)


def selftest() -> None:
    e = {"id": "v6nat_xoa_loi_0001", "kind": "xoa_loi", "cfg": "goc", "src": "v6nat_xoa_loi_0001", "wav": "../v6/natvi/xoa_loi/v6nat_xoa_loi_0001.wav",
         "_wav": "/x.wav", "meta": {"host_file": "vox_a", "edits": [{"start": 1.0}], "lang": "vi", "cond": {"cu": 1}}}
    for c in COND_MOI:
        r = ban_ghi(e, c, BO, {"truc": "t", "gia_tri": c})
        assert r["id"][:-len(r["src"]) - 1].split("_", 1)[1] == c, (c, r["id"])        # khop cach do_dieu_kien tach cond
        assert r["src"] == e["id"] and "_wav" not in r and r["meta"]["host_file"] == e["id"] and r["meta"]["edits"] == e["meta"]["edits"]
        assert r["meta"]["cond"]["host_file_goc"] == "vox_a" and r["wav"] == f"../v6/{BO}/xoa_loi/{r['id']}.wav"
    assert e["meta"]["cond"] == {"cu": 1} and e["meta"]["host_file"] == "vox_a"                # khong sua ban ghi goc
    goc = {f"i{k:03d}": {"id": f"i{k:03d}", "kind": KINDS[k % len(KINDS)] if k % 4 else "nguyen_ban", "meta": {"lang": "vi" if k % 2 else "en", "source": "s" + str(k % 3)}}
           for k in range(400)}
    s1 = chon_moi(goc, {"i001", "i003"}, 3, 5, 1)
    assert s1 == chon_moi(goc, {"i001", "i003"}, 3, 5, 1) and not {"i001", "i003"} & {e["id"] for e in s1}
    assert len({e["id"] for e in s1}) == len(s1)
    from v6.phone import channels
    assert all(c in channels.CONFIGS for c in NEN + APP)
    assert all(channels.CONFIGS[c][0][0][2] >= 24 for c in NEN)                               # 4 cau hinh deu >= 24 kbps
    print("sinh_dk2 selftest dat")


if __name__ == "__main__":
    selftest() if sys.argv[1:2] == ["selftest"] else main()
