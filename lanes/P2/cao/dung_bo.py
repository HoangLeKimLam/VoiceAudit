# -*- coding: utf-8 -*-
"""P2 — dung HOST va BO 'p2x_caovi' (chi ban goc, nhan 01 «co kha nang») tu cac kenh tieng Viet moi cao (lanes/P2/cao/kenh_chon_*.tsv).

Vi sao khong chay thang v6.scrape.hosts / v6.scrape.build_sets: hai buoc do GHI DE data/scrape/hosts_*/hosts.jsonl va bo kiem thu
chung scrapevi / scrapeen (id v6scrapevi_*). O day DUNG LAI ham cua chuoi cao (hosts.build_rows, hosts.cap_groups, qc.dedup,
build_natural.make_one, build_sets._meta_fix) — cung luat loc, cung dinh dang — nhung ghi ra cho RIENG va id tien to p2x_:
  data/scrape/p2x_hosts_vi/hosts.jsonl, data/scrape/p2x_hosts_long_vi/hosts.jsonl   (dong host I4; wav van o hosts_vi/yt, hosts_long_vi/yt)
  data/scrape/meta/p2x_qc_dedup.json                                                (trung lap giua video moi + voi host cu / tu nhien)
  data_labels/v6/p2x_caovi/{nguyen_ban/<id>.wav, manifest.json, thong_ke.json}       (id p2x_caovi_nguyen_ban_NNNN)

Nhom chong ro ri: kenh = nhom ('yt:<kenh>'), tru khi buoc gom giong noi (meta/p2x_spk_groups.json) hop kenh:
  kenh moi trung giong mot kenh CU da co host -> dung lai dung ten nhom cua kenh cu (cung fold voi bo scrapevi);
  cac kenh moi trung giong nhau -> ten nhom cua buoc gom.

  python lanes/P2/cao/dung_bo.py trung_lap            (nhe: doc wav host cu / tu nhien de doi chieu)
  python lanes/P2/cao/dung_bo.py host [--max-hours-group 3]
  python lanes/P2/cao/dung_bo.py bo [--per-video 6] [--seed 0]
  python lanes/P2/cao/dung_bo.py selftest"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys
from typing import Any, Iterable, Mapping

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import chi_kenh_moi as M  # noqa: E402  (ngon ngu dot cao: P2_LANG = vi | en)

LANG = M.ngon_ngu()
TEN_BO = f"p2x_cao{LANG}"                                            # p2x_caovi | p2x_caoen
TIEN_TO = f"{TEN_BO}_"
NATURAL_HOSTS = os.path.join(BASE, "data", "natural_v6", "hosts", "hosts.jsonl")
GIOI_HAN_DOI_CHIEU = 6000          # so host tu nhien doi chieu trung lap (nhu hang doi chung)


def duong_dan() -> dict[str, str]:
    from v6.scrape import util as U
    d = M.duoi(LANG)                                                 # '' cho vi: giu nguyen ten tep cu
    return {"host_std": os.path.join(U.SCRAPE, f"p2x_hosts_{LANG}", "hosts.jsonl"),
            "host_long": os.path.join(U.SCRAPE, f"p2x_hosts_long_{LANG}", "hosts.jsonl"),
            "dedup": os.path.join(U.META, f"p2x_qc_dedup{d}.json"),
            "spk": os.path.join(U.META, f"p2x_spk_groups{d}.json"),
            "bo": os.path.join(BASE, "data_labels", "v6", TEN_BO)}


def _crc_khoa(khoa_kenh: str, lang: str = LANG) -> bool:
    """Khoa kenh / ten nhom (= nguoi noi cua tep cao) thuoc tap khoa: crc32 % 5 == 0 (du lieu cao, lanes/DU_LIEU.md muc 6);
    tieng Anh them crc32 % 2 == 1 (luat ban 1 nguoi noi tieng Anh trong v6.common.lockbox_reason)."""
    import zlib
    c = zlib.crc32(khoa_kenh.encode("utf-8"))
    return c % 5 == 0 or (lang == "en" and c % 2 == 1)


def ban_do_nhom(spk_map: Mapping[str, str], kenh_moi: Iterable[str], nhom_cu: Mapping[str, str],
                la_khoa=_crc_khoa) -> dict[str, str]:
    """{khoa kenh 'yt:<id>': ten nhom} CHI cho kenh moi bi hop (ham thuan).
    spk_map: {khoa kenh: nhom gom giong} (ca kenh cu lan moi); nhom_cu: {khoa kenh cu: ten nhom dang dung trong host cu}."""
    thanh_vien: dict[str, list[str]] = collections.defaultdict(list)
    for k, g in spk_map.items():
        thanh_vien[g].append(k)
    out = {}
    for k in kenh_moi:
        g = spk_map.get(k)
        if not g:
            continue
        khoa = sorted(m for m in thanh_vien[g] if la_khoa(m))
        if khoa:
            raise ValueError(f"kenh {k} trung giong voi kenh tap khoa {khoa}: phai bo kenh nay va bao P0")
        cu = sorted({nhom_cu[m] for m in thanh_vien[g] if m in nhom_cu})
        if len(cu) > 1:
            raise ValueError(f"kenh {k} trung giong voi nhieu nhom cu {cu}: can nguoi xem (khong tu gop nhom cua bo chung)")
        if cu:
            if la_khoa(cu[0]):
                raise ValueError(f"kenh {k} trung giong voi nhom cu {cu[0]} thuoc tap khoa: phai bo kenh nay va bao P0")
            out[k] = cu[0]
            continue
        # ten nhom sau gop la nguoi noi cua tep (build_sets._meta_fix) -> chinh ten nay phai ngoai tap khoa; khong thi lay khoa kenh
        # thanh vien nho nhat ngoai tap khoa lam ten (tat dinh), van chung mot nhom nen cung fold
        ten = g if not la_khoa(g) else next((m for m in sorted(thanh_vien[g]) if not la_khoa(m)), None)
        if ten is None:
            raise ValueError(f"nhom gop {g} khong co ten nao ngoai tap khoa: can nguoi xem")
        out[k] = ten
    return out


def kiem_khong_khoa(ban_ghi: Iterable[Mapping[str, Any]]) -> None:
    """Chot cuoi truoc khi ghi: khong ban ghi nao thuoc lockbox (v6.common.lockbox_reason) hay fold 0 cua du lieu cao.
    ban_ghi: muc manifest ({'id', 'meta'}) hoac dong host ({'group', 'person'}); loi -> ValueError (khong ghi gi)."""
    from v6 import common as C
    hong = []
    for e in ban_ghi:
        meta = e.get("meta") or {"lang": LANG, "speaker": e.get("person") or e.get("group"), "person": e.get("person") or e.get("group")}
        why = C.lockbox_reason({"id": e.get("id", ""), "meta": meta})
        if why or C.assign_fold([str(meta.get("person"))]) == 0:
            hong.append((e.get("id") or e.get("file"), why or "fold0"))
    if hong:
        raise ValueError(f"{len(hong)} ban ghi thuoc tap khoa, khong ghi: {hong[:5]}")


def video_trung(dedup: Mapping[str, Any], ids_moi: set[str]) -> dict[str, str]:
    """{video moi can bo: ly do} tu ket qua qc.dedup (ham thuan). Cap moi-moi: giu video co ten nho hon; moi-cu / moi-host: bo video moi."""
    bo: dict[str, str] = {}
    for p in dedup.get("dup_pairs") or []:
        a, b = sorted((p["a"], p["b"]))
        if a not in ids_moi and b not in ids_moi:
            continue
        if a in ids_moi and b in ids_moi:
            bo.setdefault(b, f"trung video moi {a}")
        else:
            for v, w in ((a, b), (b, a)):
                if v in ids_moi:
                    bo.setdefault(v, f"trung tep cao cu {w}")
    for h in dedup.get("against_hits") or []:
        if h["scraped"] in ids_moi:
            bo.setdefault(h["scraped"], f"trung host co san {h['host']}")
    return bo


def kenh_va_cong() -> tuple[set[str], dict[str, dict]]:
    """(tap kenh moi, cong hien tai da thu hep ve kenh moi va da bo co loai mac dinh)."""
    from v6.scrape import gate as G
    ids = M.kenh_chon()
    khoa = M.kiem_tap_khoa(ids)
    if not ids or khoa:
        raise SystemExit(f"DUNG: danh sach rong hoac co kenh thuoc tap khoa: {khoa}")
    M.thu_hep(ids)
    return ids, G.current()


def buoc_trung_lap() -> None:
    from v6.scrape import qc as Q
    from v6.scrape import util as U
    _, gated = kenh_va_cong()
    ids_moi = {i for i, g in gated.items() if g.get("ok")}
    items, n_approx = Q.scraped_envelopes()      # MOI tep cao con duong bao (cu + moi); cap cu-cu bi bo qua o video_trung
    da_loc = {r["id"] for r in U.latest_by(U.read_jsonl(U.FILTERED)).values() if r.get("ok")}
    thieu = sorted(ids_moi & da_loc - {n for n, _ in items})
    if thieu:
        raise SystemExit(f"DUNG: {len(thieu)} video moi da qua loc nhung khong co duong bao (frames): {thieu[:5]}")
    against = [os.path.join(U.hosts_dir(LANG), "hosts.jsonl"), os.path.join(U.hosts_dir(LANG, "long"), "hosts.jsonl")]
    against += [NATURAL_HOSTS] if os.path.exists(NATURAL_HOSTS) else []
    res = Q.dedup(items, 4, Q.iter_hosts(against, GIOI_HAN_DOI_CHIEU + 4000))
    res["against"] = [os.path.relpath(p, BASE).replace("\\", "/") for p in against]
    res["bo"] = video_trung(res, ids_moi)
    res["da_kiem"] = sorted(ids_moi & {n for n, _ in items})
    res["n_moi"] = len(res["da_kiem"])
    with open(duong_dan()["dedup"], "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print(f"trung lap: {res['n_moi']} video moi / {len(items)} tep cao co duong bao ({n_approx} pha xap xi), {len(res['dup_pairs'])} cap trung, "
          f"{len(res['against_hits'])} trung host co san, bo {len(res['bo'])} video -> {duong_dan()['dedup']}")
    for v, why in res["bo"].items():
        print("  bo", v, why)


def buoc_host(max_hours: float) -> None:
    from v6.scrape import hosts as H
    from v6.scrape import spk_cluster as S
    from v6.scrape import util as U
    P = duong_dan()
    ids, gated = kenh_va_cong()
    if not os.path.exists(P["dedup"]):
        raise SystemExit("chua co ket qua trung lap: chay 'trung_lap' truoc")
    with open(P["dedup"], encoding="utf-8") as fh:
        dd = json.load(fh)
    bo = dd.get("bo") or {}
    co_doan = {s["id"] for s in U.read_jsonl(U.SEGMENTS) if s.get("file") and s.get("channel_id") in ids}
    sot = sorted(co_doan & {i for i, g in gated.items() if g.get("ok")} - set(dd.get("da_kiem") or []))
    if sot:
        raise SystemExit(f"DUNG: {len(sot)} video co doan nhung chua qua kiem trung lap (chay lai 'trung_lap'): {sot[:5]}")
    kiem_gom_giong(P["spk"], ids)
    gated = {i: g for i, g in gated.items() if i not in bo}
    cu = {f"{r.get('source', 'yt')}:{r['channel_id']}": r["group"] for t in ("std", "long")
          for r in U.read_jsonl(os.path.join(U.hosts_dir(LANG, t), "hosts.jsonl"))}
    spk = ban_do_nhom(S.load_map(P["spk"]), [f"yt:{c}" for c in sorted(ids)], cu)
    if spk:
        print(f"  gom giong noi: {len(spk)} kenh moi bi hop -> {sorted(set(spk.values()))}")
    segs = [s for s in U.read_jsonl(U.SEGMENTS) if s.get("channel_id") in ids]
    aligned = U.latest_by(U.read_jsonl(U.ALIGNED), "file")
    tabs = [U.latest_by(U.read_jsonl(p)) for p in (U.FETCHED, U.PROBED, U.FILTERED)] + [gated]
    lid = H.load_lid()
    stats: dict[str, Any] = {"generated_at": U.now_iso(), "max_hours_group": max_hours, "video_bo_vi_trung": bo, "spk": spk}
    for tier, key in (("std", "host_std"), ("long", "host_long")):
        rows, why = H.build_rows(segs, aligned, *tabs, lang=LANG, tier=tier, lid=lid, spk_map=spk)
        rows = H.cap_groups(rows, max_hours)
        kiem_khong_khoa(rows)
        os.makedirs(os.path.dirname(P[key]), exist_ok=True)
        U.write_jsonl(P[key], rows)
        hrs = sum(r["dur"] for r in rows) / 3600
        stats[tier] = {"n": len(rows), "hours": round(hrs, 3), "groups": len({r["group"] for r in rows}),
                       "videos": len({r["video_id"] for r in rows}), "dropped": why}
        print(f"{LANG} {tier:4s}: {len(rows)} host, {hrs:.2f} h, {stats[tier]['groups']} nhom, {stats[tier]['videos']} video "
              f"| bo: {why} -> {P[key]}")
    with open(os.path.join(os.path.dirname(P["host_std"]), "hosts_stats.json"), "w", encoding="utf-8") as fh:
        json.dump(stats, fh, ensure_ascii=False, indent=1)


def kiem_gom_giong(path: str, ids: set[str]) -> None:
    """Buoc gom giong noi phai da chay SAU lan cat doan cuoi; thieu / cu -> dung (khong coi la 'khong kenh nao trung nguoi':
    kenh trung nguoi roi vao hai fold la ro ri)."""
    from v6.scrape import util as U
    if not os.path.exists(path):
        raise SystemExit(f"DUNG: chua co {path} (chay buoc spk trong sau_tai.sh)")
    with open(path, encoding="utf-8") as fh:
        gen = json.load(fh).get("generated_at") or ""
    segs = [s for s in U.read_jsonl(U.SEGMENTS) if s.get("file") and s.get("channel_id") in ids and s.get("tier") == "std"]
    moi_nhat = max((s.get("segmented_at") or "" for s in segs), default="")
    if not segs or gen < moi_nhat:
        raise SystemExit(f"DUNG: gom giong noi ({gen}) cu hon lan cat doan cuoi ({moi_nhat}) hoac chua co doan: chay lai buoc spk")


def chon_host(rows: list[dict], per_video: int, seed: int, min_words: int) -> list[dict]:
    """Chon <= per_video host moi video, xao tron tat dinh (ham thuan); bo host qua it tu."""
    rng = random.Random(seed)
    pool = sorted((r for r in rows if len(r["words"]) >= min_words), key=lambda r: r["file"])
    rng.shuffle(pool)
    dem: collections.Counter = collections.Counter()
    out = []
    for r in pool:
        if dem[r["video_id"]] < per_video:
            dem[r["video_id"]] += 1
            out.append(r)
    return sorted(out, key=lambda r: (r["group"], r["video_id"], r["start"]))


def buoc_bo(per_video: int, seed: int) -> None:
    import numpy as np
    import soundfile as sf
    from v6.natural import build_natural as BN
    from v6.scrape import build_sets as BS
    from v6.scrape import util as U
    from vaudit.asr import Word
    P = duong_dan()
    outd = P["bo"]
    man_path = os.path.join(outd, "manifest.json")
    if os.path.exists(man_path):
        raise SystemExit(f"DUNG: {man_path} da co — khong ghi de bo da dung (doi ten / chuyen di truoc neu muon dung lai)")
    rows = chon_host(U.read_jsonl(P["host_std"]), per_video, seed, BN.MIN_WORDS)
    if not rows:
        raise SystemExit(f"DUNG: {P['host_std']} rong hoac chua co (chay 'host' truoc)")
    hdir = U.hosts_dir(LANG)
    rng, nrng = random.Random(seed), np.random.default_rng(seed)
    os.makedirs(os.path.join(outd, "nguyen_ban"), exist_ok=True)
    man = []
    for r in rows:
        words = [Word(t, a, b) for t, a, b in r["words"]]
        h = BN.NHost(r["file"], r["cluster"], r["person"], r["source"], r["text"], [w.text for w in words],
                     os.path.join(hdir, r["source"], r["file"] + ".wav"), words, {})
        wav, meta = BN.make_one("nguyen_ban", h, {}, {}, rng, nrng)
        vid = f"{TIEN_TO}nguyen_ban_{len(man):04d}"
        p = os.path.join(outd, "nguyen_ban", vid + ".wav")
        wav = np.asarray(wav, np.float32)
        peak = float(np.abs(wav).max()) if len(wav) else 0.0
        if peak > 0.999:
            wav = wav / peak * 0.999
        sf.write(p, wav, BN.SR)
        man.append({"id": vid, "kind": "nguyen_ban", "cfg": "goc", "src": vid,
                    "wav": os.path.relpath(p, BS.V4).replace("\\", "/"), "meta": BS._meta_fix(meta, r, LANG)})
    kiem_khong_khoa(man)
    with open(man_path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(man, fh, ensure_ascii=False, indent=0)
    os.replace(man_path + ".tmp", man_path)
    tk = thong_ke(man)
    with open(os.path.join(outd, "thong_ke.json"), "w", encoding="utf-8") as fh:
        json.dump(tk, fh, ensure_ascii=False, indent=1)
    print(f"{len(man)} tep -> {man_path}; {tk['so_nhom']} nhom, {tk['so_video']} video, {tk['gio']} h; tep theo fold nguoi noi "
          f"(crc32(person) % 5, he thong dung khi cham) {tk['tep_theo_fold_nguoi_noi']}; theo meta.fold {tk['tep_theo_meta_fold']}")


def thong_ke(man: list[dict]) -> dict[str, Any]:
    """So lieu cho the bo (ham thuan tru ham tinh fold cua he thong)."""
    from v6 import common as C
    nhom: dict[str, dict] = {}
    for e in man:
        m = e["meta"]
        g = nhom.setdefault(m["person"], {"tep": 0, "video": set(), "giay": 0.0, "kenh": set(),
                                         "fold_nguoi_noi": C.assign_fold([m["person"]]), "fold_meta": m.get("fold")})
        sc = m["scrape"]
        g["tep"] += 1
        g["video"].add(sc["video_id"])
        g["kenh"].add(sc["channel_id"])
        g["giay"] += float(sc["end"]) - float(sc["start"])
    fold = collections.Counter(g["fold_nguoi_noi"] for g in nhom.values() for _ in range(g["tep"]))
    return {"so_tep": len(man), "so_nhom": len(nhom), "so_video": len({v for g in nhom.values() for v in g["video"]}),
            "gio": round(sum(g["giay"] for g in nhom.values()) / 3600, 2),
            "tep_theo_fold_nguoi_noi": dict(sorted(fold.items())),
            "tep_theo_meta_fold": dict(sorted(collections.Counter(e["meta"].get("fold") for e in man).items())),
            "nhom_theo_fold_nguoi_noi": dict(sorted(collections.Counter(g["fold_nguoi_noi"] for g in nhom.values()).items())),
            "giay_phep": dict(collections.Counter(e["meta"]["scrape"]["license"] for e in man)),
            "pool": dict(collections.Counter(e["meta"]["scrape"]["pool"] for e in man)),
            "nhom": {k: {**g, "video": sorted(g["video"]), "kenh": sorted(g["kenh"]), "giay": round(g["giay"], 1)}
                     for k, g in sorted(nhom.items())}}


def selftest() -> None:
    ko = lambda k: False                                            # noqa: E731
    m = ban_do_nhom({"yt:A": "scrape:yt:A+1", "yt:B": "scrape:yt:A+1", "yt:C": "scrape:yt:C+1", "yt:D": "scrape:yt:C+1"},
                    ["yt:B", "yt:C", "yt:D", "yt:E"], {"yt:A": "yt:A"}, ko)
    assert m == {"yt:B": "yt:A", "yt:C": "scrape:yt:C+1", "yt:D": "scrape:yt:C+1"}, m
    try:
        ban_do_nhom({"yt:A": "g", "yt:B": "g", "yt:N": "g"}, ["yt:N"], {"yt:A": "yt:A", "yt:B": "yt:B"}, ko)
        raise AssertionError("phai bao loi khi trung nhieu nhom cu")
    except ValueError:
        pass
    try:
        ban_do_nhom({"yt:K": "g", "yt:N": "g"}, ["yt:N"], {}, lambda k: k == "yt:K")
        raise AssertionError("phai bao loi khi trung giong voi kenh tap khoa")
    except ValueError:
        pass
    d = {"dup_pairs": [{"a": "n2", "b": "n1"}, {"a": "n3", "b": "cu1"}, {"a": "cu3", "b": "cu4"}], "against_hits": [{"host": "h", "scraped": "n4"},
                                                                                      {"host": "h", "scraped": "cu2"}]}
    assert video_trung(d, {"n1", "n2", "n3", "n4"}) == {"n2": "trung video moi n1", "n3": "trung tep cao cu cu1",
                                                       "n4": "trung host co san h"}
    rows = [{"file": f"f{i}", "video_id": "v" if i < 5 else "w", "group": "g", "start": i, "words": [0] * (3 if i == 0 else 9)}
            for i in range(8)]
    got = chon_host(rows, 2, 0, 8)
    assert len(got) == 4 and all(r["file"] != "f0" for r in got) and got == chon_host(rows, 2, 0, 8)
    assert collections.Counter(r["video_id"] for r in got) == {"v": 2, "w": 2}
    # ten nhom sau gop roi vao tap khoa -> doi sang khoa kenh thanh vien ngoai khoa; nhom cu thuoc khoa -> bao loi
    khoa_g = lambda k: k.startswith("scrape:")                         # noqa: E731
    assert ban_do_nhom({"yt:N": "scrape:x", "yt:P": "scrape:x"}, ["yt:N", "yt:P"], {}, khoa_g) == {"yt:N": "yt:N", "yt:P": "yt:N"}
    try:
        ban_do_nhom({"yt:A": "g", "yt:N": "g"}, ["yt:N"], {"yt:A": "scrape:cu"}, khoa_g)
        raise AssertionError("phai bao loi khi nhom cu thuoc tap khoa")
    except ValueError:
        pass
    import zlib
    le = next(f"yt:x{i}" for i in range(200) if zlib.crc32(f"yt:x{i}".encode()) % 5 and zlib.crc32(f"yt:x{i}".encode()) % 2)
    assert _crc_khoa(le, "en") and not _crc_khoa(le, "vi")
    from v6.common import lockbox_reason
    assert lockbox_reason({"meta": {"lang": "en", "speaker": le}}) is not None
    tot = next(f"yt:x{i}" for i in range(200) if zlib.crc32(f"yt:x{i}".encode()) % 5 and zlib.crc32(f"yt:x{i}".encode()) % 2 == 0)
    kiem_khong_khoa([{"id": "a", "meta": {"lang": "en", "speaker": tot, "person": tot}}, {"file": "f", "group": tot, "person": tot}])
    for xau in ({"id": "b", "meta": {"lang": "en", "speaker": le, "person": le}},
                {"id": "c", "meta": {"lang": "vi", "speaker": "scrape:x", "person": next(f"yt:z{i}" for i in range(200)
                                                                                       if zlib.crc32(f"yt:z{i}".encode()) % 5 == 0)}}):
        try:
            kiem_khong_khoa([xau])
            raise AssertionError(f"phai chan {xau['id']}")
        except ValueError:
            pass
    print("selftest dat")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("trung_lap")
    p = sub.add_parser("host")
    p.add_argument("--max-hours-group", type=float, default=3.0)
    p = sub.add_parser("bo")
    p.add_argument("--per-video", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    sub.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd == "selftest":
        selftest()
    elif a.cmd == "trung_lap":
        buoc_trung_lap()
    elif a.cmd == "host":
        buoc_host(a.max_hours_group)
    else:
        buoc_bo(a.per_video, a.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
