# -*- coding: utf-8 -*-
"""P4 - T4.5 truc «sua roi moi gui qua UNG DUNG»: cung cac tep nguon cua p4_dieukien, ap 4 kenh chinh cua he thong (v6.phone.channels.MAIN_PHONE,
ma GOC cua P0 gui 24/10 — cung thuoc voi cfg app_* cua natvi / naten) + AMR-WB 12,65 don (truc bo sot cua p4_dieukien vi ffmpeg may thieu bo ma).
Can ffmpeg co libvo_amrwbenc trong PATH (ban tinh: VoiceAudit_dl/ffmpeg_static/ffmpeg-7.0.2-amd64-static). Kenh khong doi moc (channels.align).
  PATH=<ffmpeg_tinh>:$PATH python -m experts.P4.sinh_dieu_kien_kenh [--jobs 24]   -> data_labels/v6/p4_dieukien_kenh/{manifest.json, README.md, <kind>/p4dk_<cfg>_<id goc>.wav}
  ... --nguon hoc --n 1200 --seed 0 --ten p4_hoc_kenh --tien-to p4hk    (24/10, vong (a)): tap HOC them = natvi/naten goc co wav NGOAI 952 nguon
      cua p4_dieukien, kinds 03 + nguyen_ban + da_ghep_*, chon ngau nhien --n tep; id p4hk_<cfg>_<id goc> (tien to khac de khong trung bo cham)
  python -m experts.P4.sinh_dieu_kien_kenh selftest"""
from __future__ import annotations

import argparse
import json
import os
import sys
import zlib

import numpy as np
import soundfile as sf

from experts.P4 import common as C

SET = "p4_dieukien_kenh"
CFGS = ["app_zalo_tin_nhan", "app_whatsapp_telegram", "app_goi_ghi_lai", "app_volte_ghi_cuoc_goi", "amrwb_12"]


def ten(cfg: str, src: str, tt: str = "p4dk") -> str:
    """id ban ghi: <tt>_<cfg>_<id goc> (do_dieu_kien tach cond bang id[:-len(src)-1].split('_', 1)[1]) (ham thuan)."""
    return f"{tt}_{cfg}_{src}"


KIEU_HOC = ("ghep_thay", "ghep_chen", "xoa_loi", "nguyen_ban", "da_ghep_giong", "da_ghep_nen", "da_hai_cho")


def chon_nguon_hoc(goc: dict, loai: set, n: int, seed: int) -> list:
    """id natvi/naten goc co wav, khong thuoc `loai` (nguon bo cham), kind trong KIEU_HOC, lay ngau nhien n (ham thuan)."""
    ok = sorted(i for i, e in goc.items() if i not in loai and e["kind"] in KIEU_HOC and e.get("wav"))
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(ok, size=min(n, len(ok)), replace=False).tolist())


def mot_tep(e: dict, root: str, bo: str = SET, tt: str = "p4dk") -> list:
    from v6.phone import channels
    y, sr = sf.read(os.path.normpath(os.path.join(C.D.V4, e["wav"])), dtype="float32")
    assert sr == 16000
    out = []
    for cfg in CFGS:
        rid = ten(cfg, e["id"], tt)
        p = os.path.join(root, e["kind"], rid + ".wav")
        try:
            z, meta = channels.apply(y, cfg, zlib.crc32(e["id"].encode()) % 2 ** 31)
        except Exception as ex:                                        # ffmpeg / bo ma loi -> bo qua dieu kien do, ghi README
            out.append({"loi": f"{e['id']} {cfg}: {type(ex).__name__}"})
            continue
        sf.write(p, z, 16000, subtype="PCM_16")
        m = {k: v for k, v in e["meta"].items() if k not in ("k1", "cond")}
        m.update(host_file=e["id"], cond={"truc": "kenh_ung_dung", "gia_tri": cfg, "mo_ta": meta["mo_ta"], "nguon_thong_so": meta["nguon_thong_so"],
                                          "ma": "v6.phone.channels (P0 24/10)", "ffmpeg": "7.0.2 static"})
        out.append({"id": rid, "kind": e["kind"], "cfg": "goc", "src": e["id"], "wav": f"../v6/{bo}/{e['kind']}/{rid}.wav", "meta": m})
    return out


def main() -> None:
    from joblib import Parallel, delayed
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--nguon", choices=["dieukien", "hoc"], default="dieukien", help="dieukien: cung 952 nguon cua p4_dieukien (bo CHAM); hoc: goc ngoai 952 nguon do (tap HOC them)")
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ten", default=SET)
    ap.add_argument("--tien-to", dest="tien_to", default="p4dk")
    a = ap.parse_args()
    dk = json.load(open(os.path.join(C.BASE, "data_labels", "v6", "p4_dieukien", "manifest.json"), encoding="utf-8"))
    loai = {r["src"] for r in dk}
    goc = {}
    for s in ("natvi", "naten"):
        for e in json.load(open(os.path.join(C.BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            if e["cfg"] == "goc" and e.get("wav") and os.path.exists(os.path.normpath(os.path.join(C.D.V4, e["wav"]))) and not e["meta"].get("lockbox"):
                goc[e["id"]] = e
    srcs = sorted(loai & set(goc)) if a.nguon == "dieukien" else chon_nguon_hoc(goc, loai, a.n, a.seed)
    from v6.data.lockbox import Guard
    g = Guard(set_name=a.ten, allow_unknown_ids=True)
    n0, srcs = len(srcs), [s for s in srcs if g.why(goc[s]) is None]            # tap khoa v2 (vd person voxp:None) -> bo ngay luc chon
    print(f"bo {n0 - len(srcs)} tep nguon tap khoa", flush=True)
    root = os.path.join(C.BASE, "data_labels", "v6", a.ten)
    for k in {goc[s]["kind"] for s in srcs}:
        os.makedirs(os.path.join(root, k), exist_ok=True)
    res = Parallel(n_jobs=a.jobs, batch_size=4, verbose=2)(delayed(mot_tep)(goc[s], root, a.ten, a.tien_to) for s in srcs)
    recs = [r for rr in res for r in rr if "id" in r]
    loi = [r["loi"] for rr in res for r in rr if "loi" in r]
    json.dump(recs, open(os.path.join(root, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False)
    open(os.path.join(root, "README.md"), "w", encoding="utf-8").write(
        f"# {a.ten} — " + ("T4.5 truc «sua roi gui qua ung dung» (chi de cham)" if a.nguon == "dieukien" else "tap HOC them cho H1 (vong (a) 24/10): KHONG dung de cham")
        + f"\n\n{len(srcs)} tep nguon = " + ("dung cac tep nguon cua `p4_dieukien`" if a.nguon == "dieukien" else f"natvi / naten goc co wav NGOAI 952 nguon cua `p4_dieukien`, kinds {KIEU_HOC}, chon ngau nhien seed {a.seed}")
        + " (natvi / naten goc, co wav + khung, qua lockbox Guard luc chon). Ap {', '.join(CFGS)} bang `v6.phone.channels` (ma goc P0 gui 24/10, cung thuoc voi cfg app_* cua natvi / naten), "
        f"ffmpeg 7.0.2 static (johnvansickle.com, co libvo_amrwbenc). Kenh dung khu on WebRTC muc <= 2 -> nhan khong doi (quyet dinh 18). "
        f"Moc khong doi (channels.align bu tre). {len(recs)} ban ghi; loi bo qua: {len(loi)}.\n")
    print(f"{len(recs)} ban ghi tu {len(srcs)} tep nguon -> {root}/manifest.json; loi {len(loi)} {loi[:3]}")


def selftest() -> None:
    assert ten("app_zalo_tin_nhan", "v6nat_xoa_loi_0001") == "p4dk_app_zalo_tin_nhan_v6nat_xoa_loi_0001"
    rid, src = ten("amrwb_12", "abc_1"), "abc_1"
    assert rid[:-len(src) - 1].split("_", 1)[1] == "amrwb_12"          # khop cach do_dieu_kien tach ten dieu kien
    assert ten("amrwb_12", "abc_1", "p4hk") == "p4hk_amrwb_12_abc_1"
    goc = {f"i{k}": {"kind": ["ghep_thay", "nen_cuc_bo", "xoa_loi"][k % 3], "wav": "x"} for k in range(30)}
    ch = chon_nguon_hoc(goc, {"i0", "i3"}, 10, 0)
    assert len(ch) == 10 and "i0" not in ch and "i3" not in ch and all(goc[i]["kind"] != "nen_cuc_bo" for i in ch) and ch == chon_nguon_hoc(goc, {"i0", "i3"}, 10, 0)
    print("sinh_dieu_kien_kenh selftest dat")


if __name__ == "__main__":
    selftest() if sys.argv[1:2] == ["selftest"] else main()
