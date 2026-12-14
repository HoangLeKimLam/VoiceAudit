# -*- coding: utf-8 -*-
"""P2 — dung BAN SUA 02 / 03 tu host cua cac kenh tieng Viet moi (de do muc bat tren nhom kenh chua thay), va BO DOI CHUNG cho cong cu 02.

Vi sao khong chay v6.scrape.build_sets: no ghi vao bo chung scrapevi (id v6scrapevi_*) va can v6/tools/backends.py — goi P2 khong co.
O day dung lai ham cua nhom (build_natural.make_one: chon doan, ghep, xoa, tron; build_sets._meta_fix) va chi THAY phan goi cong cu 02
bang lanes/P2/cao/cong_cu_02.py (cung thu vien, tham so theo meta.edits cua scrapevi) — va luc chay, khong sua tep cua nhom.

  moi        -> data_labels/v6/p2x_caovisua/   id p2x_caovisua_<loai>_NNNN
               03: xoa_loi, ghep_thay, ghep_chen — DUNG ham cua nhom, khong khac gi scrapevi.
               02: giong_toan_cuc, giong_cuc_bo, nen_toan_cuc, nen_cuc_bo — cong cu P2 dung lai (thieu ho N4, N7).
  doi_chung  -> data_labels/v6/p2x_doichung02/ id p2x_doichung02_<loai>_NNNN
               lam lai TUNG tep giong_toan_cuc / nen_toan_cuc cua scrapevi: cung host, cung ho, cung tham so da ghi — de so diem tung cap
               voi ban cua nhom. Neu hai ban cho diem gan nhau thi ban sua 02 cua bo `moi` moi doc duoc nhu ban cua nhom.
Khong co TTS / nhai giong (cam voi nguoi trong du lieu cao). Ca hai bo la du lieu cao: tap kiem thu, khong chon nguong tren do.

  python lanes/P2/cao/dung_ban_sua.py moi [--per-video 3] [--seed 0]
  P2_LANG=en python lanes/P2/cao/dung_ban_sua.py moi      (-> data_labels/v6/p2x_caoensua/, host p2x_hosts_en)
  python lanes/P2/cao/dung_ban_sua.py doi_chung [--seed 0]
  python lanes/P2/cao/dung_ban_sua.py selftest"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys
import time
from typing import Any, Callable, Iterable

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import chi_kenh_moi as M  # noqa: E402  (ngon ngu: P2_LANG = vi (mac dinh) | en)

LANG = M.ngon_ngu()
BO_MOI, BO_DC = f"p2x_cao{LANG}sua", "p2x_doichung02"     # vi: p2x_caovisua (30/11) · en: p2x_caoensua (14/12)
LOAI_03 = ("xoa_loi", "ghep_thay", "ghep_chen")
LOAI_02 = ("giong_toan_cuc", "giong_cuc_bo", "nen_toan_cuc", "nen_cuc_bo")
LOAI_DC = ("giong_toan_cuc", "nen_toan_cuc")
GIU = (int, float, str, bool)


def thu_tu_host(files: Iterable[str], seed: int, loai: str) -> list[str]:
    """Thu tu duyet host cho mot loai: xao tron tat dinh, khac nhau giua cac loai (ham thuan)."""
    xs = sorted(files)
    random.Random(f"{seed}:{loai}").shuffle(xs)
    return xs


def con_cho(dem: collections.Counter, video: str, per_video: int) -> bool:
    return dem[video] < per_video


def tham_so_goc(edit: dict) -> dict:
    """Tham so cong cu nhom da ghi cho mot thao tac ca tep (bo cac so DO duoc, chi giu thu de lam lai)."""
    bo = {"level2", "kind", "tool", "tool_family", "tool_group", "family", "qc_ok", "strength_ok", "clip_frac", "burst_db", "env_lag_ms", "f0_shift_st",
          "gain_fix_db", "latency_ms", "align_r", "nf_drop_db", "speech_drop_db", "model"}
    return {k: v for k, v in edit.items() if k not in bo}


def nap_host(path: str) -> tuple[list, dict]:
    """Dong host I4 -> NHost cua build_natural (nhu build_sets.load_scrape_hosts, nhung tu tep host cho truoc)."""
    from v6.natural import build_natural as BN
    from v6.scrape import util as U
    from vaudit.asr import Word
    hdir = U.hosts_dir(LANG)
    out, info = [], {}
    for r in U.read_jsonl(path):
        words = [Word(t, a, b) for t, a, b in r["words"]]
        out.append(BN.NHost(r["file"], r["cluster"], r["person"], r["source"], r["text"], [w.text for w in words],
                            os.path.join(hdir, r["source"], r["file"] + ".wav"), words, {}))
        info[r["file"]] = r
    return out, info


def va_cong_cu() -> None:
    """Thay (luc chay) phan goi cong cu 02 cua build_natural bang ban dung lai cua P2; cac ho khong co tren may bi loai."""
    import cong_cu_02 as C2
    from v6.natural import build_natural as BN
    BN._process = C2.xu_ly
    BN.DEN_FAMS, BN.VOC_FAMS = list(C2.HO_NEN), list(C2.HO_GIONG)


class BoGhi:
    """Ghi wav + dong manifest cho mot bo; tu choi ghi de bo da co."""

    def __init__(self, ten: str) -> None:
        from v6.scrape import build_sets as BS
        self.ten, self.v4 = ten, BS.V4
        self.outd = os.path.join(BASE, "data_labels", "v6", ten)
        self.man_path = os.path.join(self.outd, "manifest.json")
        if os.path.exists(self.man_path):
            raise SystemExit(f"DUNG: {self.man_path} da co — khong ghi de bo da dung (chuyen sang _quarantine truoc neu muon dung lai)")
        self.man: list[dict] = []
        self.dem: collections.Counter = collections.Counter()

    def them(self, loai: str, wav: Any, meta: dict, host_row: dict) -> str:
        import numpy as np
        import soundfile as sf
        from v6.natural import build_natural as BN
        from v6.scrape import build_sets as BS
        vid = f"{self.ten}_{loai}_{self.dem[loai]:04d}"
        p = os.path.join(self.outd, loai, vid + ".wav")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        wav = np.asarray(wav, np.float32)
        peak = float(np.abs(wav).max()) if len(wav) else 0.0
        if peak > 0.999:
            wav = wav / peak * 0.999
        sf.write(p, wav, BN.SR)
        self.man.append({"id": vid, "kind": loai, "cfg": "goc", "src": vid, "wav": os.path.relpath(p, self.v4).replace("\\", "/"),
                         "meta": BS._meta_fix(meta, host_row, LANG)})
        self.dem[loai] += 1
        return vid

    def luu(self, thong_ke: dict) -> None:
        os.makedirs(self.outd, exist_ok=True)
        with open(self.man_path + ".tmp", "w", encoding="utf-8") as fh:
            json.dump(self.man, fh, ensure_ascii=False, indent=0)
        os.replace(self.man_path + ".tmp", self.man_path)
        with open(os.path.join(self.outd, "thong_ke.json"), "w", encoding="utf-8") as fh:
            json.dump(thong_ke, fh, ensure_ascii=False, indent=1)


def tom_tat(man: list[dict], bo_qua: dict) -> dict:
    """So lieu cho the bo (ham thuan)."""
    ho: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for e in man:
        for x in e["meta"].get("edits") or []:
            ho[e["kind"]][str(x.get("family") or x.get("op") or "?")] += 1
    return {"so_tep": len(man), "theo_loai": dict(collections.Counter(e["kind"] for e in man)),
            "nhom_theo_loai": {k: len({e["meta"]["person"] for e in man if e["kind"] == k}) for k in sorted({e["kind"] for e in man})},
            "so_nhom": len({e["meta"]["person"] for e in man}), "so_video": len({e["meta"]["scrape"]["video_id"] for e in man}),
            "ho_cong_cu": {k: dict(sorted(v.items())) for k, v in sorted(ho.items())}, "bo_qua": bo_qua}


def buoc_moi(per_video: int, seed: int) -> None:
    import numpy as np
    from v6.natural import build_natural as BN
    from v6.scrape import util as U
    G = BoGhi(BO_MOI)
    hosts, info = nap_host(os.path.join(U.SCRAPE, f"p2x_hosts_{LANG}", "hosts.jsonl"))
    if not hosts:
        raise SystemExit(f"DUNG: p2x_hosts_{LANG}/hosts.jsonl rong (chay dung_bo.py host truoc)")
    nhom = {str(info[h.file].get("group") or h.person) for h in hosts}       # 'group' la khoa ma lockbox_reason xet (qua _meta_fix)
    if any(not g.startswith("yt:") for g in nhom):
        raise SystemExit(f"DUNG: nhom khong phai yt:<kenh>, luat khoa chua kiem cho dang nay: {sorted(g for g in nhom if not g.startswith('yt:'))[:5]}")
    khoa = M.kiem_tap_khoa({g.split(":", 1)[1] for g in nhom}, LANG)
    if khoa:
        raise SystemExit(f"DUNG: host co nhom thuoc tap khoa: {khoa[:5]}")
    va_cong_cu()
    theo_file = {h.file: h for h in hosts}
    by_cluster, by_person = collections.defaultdict(list), collections.defaultdict(list)
    for h in hosts:
        by_cluster[h.speaker].append(h)
        if str(info[h.file].get("pool") or "").endswith("lecture"):
            by_person[h.person].append(h)
    rng, nrng = random.Random(seed), np.random.default_rng(seed)
    bo_qua: dict[str, dict] = {}
    t0 = time.time()
    for loai in LOAI_03 + LOAI_02:
        dem: collections.Counter = collections.Counter()
        ly_do: collections.Counter = collections.Counter()
        for f in thu_tu_host(theo_file, seed, loai):
            h = theo_file[f]
            if not con_cho(dem, h.speaker, per_video) or len(h.words) < BN.MIN_WORDS:
                continue
            try:
                r = BN.make_one(loai, h, by_person, by_cluster, rng, nrng)
            except Exception as ex:  # noqa: BLE001  (mot host hong khong dung ca buoc; dem lai de bao cao)
                ly_do[f"loi_{type(ex).__name__}"] += 1
                continue
            if r is None:
                ly_do["khong_dat"] += 1                              # khong chon duoc doan / khong co doan cho / cong cu khong dat cong QC
                continue
            G.them(loai, r[0], r[1], info[f])
            dem[h.speaker] += 1
        bo_qua[loai] = dict(ly_do)
        G.luu(tom_tat(G.man, bo_qua))
        print(f"  {loai:15s} {G.dem[loai]:4d} tep / {len(dem)} video · bo qua {dict(ly_do)} · {time.time() - t0:.0f} s", flush=True)
    tk = tom_tat(G.man, bo_qua)
    print(f"{tk['so_tep']} tep -> {G.man_path}; {tk['so_nhom']} nhom, {tk['so_video']} video; theo loai {tk['theo_loai']}")


def buoc_doi_chung(seed: int) -> None:
    import numpy as np
    import cong_cu_02 as C2
    from v6.natural import build_natural as BN
    from v6.scrape import util as U
    if LANG != "vi":
        raise SystemExit("DUNG: bo doi chung chi lam cho tieng Viet (so voi scrapevi); chay khong dat P2_LANG")
    G = BoGhi(BO_DC)
    hosts, info = nap_host(os.path.join(U.hosts_dir(LANG), "hosts.jsonl"))
    theo_file = {h.file: h for h in hosts}
    with open(os.path.join(BASE, "data_labels", "v6", "scrapevi", "manifest.json"), encoding="utf-8") as fh:
        goc = [e for e in json.load(fh) if e["kind"] in LOAI_DC]
    nrng = np.random.default_rng(seed)
    ly_do: collections.Counter = collections.Counter()
    t0 = time.time()
    for e in goc:
        if not e["meta"].get("edits"):
            ly_do["khong_ghi_thao_tac"] += 1                         # vd khu on WebRTC cua ung dung da doi nhan 01 (edits chuyen sang truong khac)
            continue
        ed = e["meta"]["edits"][0]
        fam, loai, f = str(ed.get("family")), e["kind"], e["meta"]["host_file"]
        if fam not in C2.HO_GIONG + C2.HO_NEN:
            ly_do[f"khong_co_ho_{fam}"] += 1
            continue
        if f not in theo_file:
            ly_do["thieu_host"] += 1
            continue
        h, ts = theo_file[f], tham_so_goc(ed)
        try:
            z, p = C2.doi_giong(h.dry, fam, int(ed["n_steps"]), nrng, ts) if loai.startswith("giong") else C2.khu_on(h.dry, fam, nrng, ts)
        except Exception as ex:  # noqa: BLE001  (mot tep hong khong lam mat ca bo: manifest chi ghi o cuoi)
            ly_do[f"loi_{fam}"] += 1
            print(f"    {e['id']}: {type(ex).__name__} {ex}", flush=True)
            continue
        if z is None:
            ly_do[f"khong_dat_qc_{fam}"] += 1                        # ban cua nhom dat cong cua nhom, ban dung lai khong dat cong cua P2
            continue
        meta = BN._meta(h, [dict(level2=ed["level2"], kind="global", doi_chung_cua=e["id"], **{k: v for k, v in p.items() if isinstance(v, GIU)})], h.text)
        G.them(loai, z, meta, info[f])
    tk = tom_tat(G.man, {"doi_chung": dict(ly_do)})
    G.luu(tk)
    print(f"{tk['so_tep']} / {len(goc)} tep -> {G.man_path} · {time.time() - t0:.0f} s; theo loai {tk['theo_loai']}; ho {tk['ho_cong_cu']}; bo qua {dict(ly_do)}")


def selftest() -> None:
    a, b = thu_tu_host(["c", "a", "b", "d"], 0, "xoa_loi"), thu_tu_host(["d", "b", "a", "c"], 0, "xoa_loi")
    assert a == b and sorted(a) == ["a", "b", "c", "d"] and thu_tu_host(list("abcdefgh"), 0, "x") != thu_tu_host(list("abcdefgh"), 0, "y")
    d: collections.Counter = collections.Counter({"v": 3})
    assert not con_cho(d, "v", 3) and con_cho(d, "w", 3)
    ed = {"level2": "02_giong_toan_cuc", "kind": "global", "tool": "x", "family": "V2", "n_steps": -3, "pitchq": "speed", "f0_shift_st": -3.0, "qc_ok": True}
    assert tham_so_goc(ed) == {"n_steps": -3, "pitchq": "speed"}
    man = [{"kind": "xoa_loi", "meta": {"person": "p1", "scrape": {"video_id": "v1"}, "edits": [{"op": "xoa_loi"}]}},
           {"kind": "giong_toan_cuc", "meta": {"person": "p2", "scrape": {"video_id": "v2"}, "edits": [{"family": "V1"}]}}]
    tk = tom_tat(man, {})
    assert tk["so_tep"] == 2 and tk["so_nhom"] == 2 and tk["ho_cong_cu"] == {"giong_toan_cuc": {"V1": 1}, "xoa_loi": {"xoa_loi": 1}}
    print("selftest dat")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("moi")
    p.add_argument("--per-video", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("doi_chung")
    p.add_argument("--seed", type=int, default=0)
    sub.add_parser("selftest")
    a = ap.parse_args()
    lam: dict[str, Callable[[], None]] = {"selftest": selftest, "moi": lambda: buoc_moi(a.per_video, a.seed), "doi_chung": lambda: buoc_doi_chung(a.seed)}
    lam[a.cmd]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
