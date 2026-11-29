# -*- coding: utf-8 -*-
"""P2 — chay MOT buoc cua chuoi cao v6.scrape nhung CHI cho cac kenh moi da chon (tep danh sach ben duoi), khong sua ma chuoi cao.

Vi sao can: whitelist chung con cac kenh thuoc TAP KHOA (crc32('yt:<kenh>') % 5 == 0) ma trang thai cua chung da bi go khoi goi P2;
chay nguyen `discover tabs` / `fetch` se liet ke va tai lai chung. Lop boc nay:
  - thu hep whitelist (v6.scrape.util.load_whitelist) va cong (v6.scrape.gate.current) ve dung cac kenh trong danh sach;
  - bo khoi cong cac video mang co ma hosts.py loai mac dinh (gate.EXCLUDE_FLAGS: ton giao / nguy co tre em) -> khong tai tep se bi bo;
  - TU CHOI chay neu danh sach co kenh thuoc tap khoa.
Cac buoc sau khi tai (probe, filter, segment, align, lid, spk, hosts) khong can lop boc: chung chi xu ly tep da tai.

  python lanes/P2/cao/chi_kenh_moi.py v6.scrape.discover tabs --lang vi --max-channels 80 --per-tab 200 --prio 3
  python lanes/P2/cao/chi_kenh_moi.py v6.scrape.fetch --lang vi --per-channel 3 --dry-run
  python lanes/P2/cao/chi_kenh_moi.py selftest"""
from __future__ import annotations

import csv
import glob
import os
import runpy
import sys

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, BASE)
DS = os.path.join(BASE, "lanes", "P2", "cao", "kenh_chon_*.tsv")
# Chi cac buoc nay duoc chay qua lop boc: cong da thu hep ma chay hosts / gate / build_sets se GHI DE trang thai chung bang ban thieu.
DUOC_CHAY = ("v6.scrape.discover", "v6.scrape.fetch", "v6.scrape.segment")


def kenh_chon(pattern: str = DS) -> set[str]:
    out: set[str] = set()
    for p in sorted(glob.glob(pattern)):
        with open(p, encoding="utf-8", newline="") as fh:
            out |= {r["channel_id"] for r in csv.DictReader(fh, delimiter="\t") if r.get("channel_id")}
    return out


def kiem_tap_khoa(ids: set[str]) -> list[str]:
    from v6 import common as C
    return sorted(c for c in ids if C.assign_fold([f"yt:{c}"]) == 0)


def thu_hep(ids: set[str]) -> None:
    """Va hai ham nap: whitelist va cong chi con cac kenh trong ids."""
    from v6.scrape import gate as G
    from v6.scrape import util as U
    wl_goc, cur_goc = U.load_whitelist, G.current

    def wl(*a, **kw):
        return {c: r for c, r in wl_goc(*a, **kw).items() if c in ids}

    cam = set(G.EXCLUDE_FLAGS)

    def cur(*a, **kw):
        return {i: g for i, g in cur_goc(*a, **kw).items()
                if g.get("channel_id") in ids and not cam & set(g.get("flags") or [])}

    U.load_whitelist, G.current = wl, cur


def thu_hep_them(ids: set[str], path: str | None) -> set[str]:
    """Bien moi truong P2_CHI_KENH = tep moi dong mot ma kenh: chi lam TAP CON nay cua danh sach da chon (vd luot tai bo sung cho
    kenh chua co tep qua loc). Khong bao gio mo rong ra ngoai danh sach."""
    if not path:
        return ids
    with open(path, encoding="utf-8") as fh:
        return ids & {x.strip() for x in fh if x.strip()}


def kiem_doi_so(argv: list[str], ids: set[str]) -> str | None:
    """'discover meta' KHONG doc whitelist: chi thu hep bang --channel -> bat buoc co, va moi kenh phai thuoc danh sach (ham thuan)."""
    if argv[:2] != ["v6.scrape.discover", "meta"]:
        return None
    ch = [argv[i + 1] for i, x in enumerate(argv[:-1]) if x == "--channel"]
    if not ch:
        return "discover meta phai co --channel (khong co se lay metadata cua MOI kenh trong flat.jsonl)"
    la = sorted(set(ch) - ids)
    return f"--channel ngoai danh sach: {la}" if la else None


def selftest() -> None:
    import tempfile as _t
    with _t.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as fh:
        fh.write("\n".join(["a", "z"]))
    assert thu_hep_them({"a", "b"}, fh.name) == {"a"} and thu_hep_them({"a", "b"}, None) == {"a", "b"}
    os.unlink(fh.name)
    assert kiem_doi_so(["v6.scrape.fetch"], {"a"}) is None
    assert kiem_doi_so(["v6.scrape.discover", "meta", "--lang", "vi"], {"a"})
    assert kiem_doi_so(["v6.scrape.discover", "meta", "--channel", "a", "--channel", "b"], {"a"})
    assert kiem_doi_so(["v6.scrape.discover", "meta", "--channel", "a"], {"a"}) is None
    import tempfile
    d = tempfile.mkdtemp()
    for n, rows in enumerate((["UCaaaaaaaaaaaaaaaaaaaaaa"], ["UCbbbbbbbbbbbbbbbbbbbbbb", "UCaaaaaaaaaaaaaaaaaaaaaa"])):
        with open(os.path.join(d, f"kenh_chon_{n}.tsv"), "w", encoding="utf-8") as fh:
            fh.write("channel_id\tchannel_name\n" + "".join(f"{c}\tx\n" for c in rows))
    assert kenh_chon(os.path.join(d, "kenh_chon_*.tsv")) == {"UCaaaaaaaaaaaaaaaaaaaaaa", "UCbbbbbbbbbbbbbbbbbbbbbb"}
    from v6 import common as C
    khoa = next(f"UC{n:022d}" for n in range(1000) if C.assign_fold([f"yt:UC{n:022d}"]) == 0)
    mo = next(f"UC{n:022d}" for n in range(1000) if C.assign_fold([f"yt:UC{n:022d}"]) != 0)
    assert kiem_tap_khoa({khoa, mo}) == [khoa]
    from v6.scrape import gate as G
    from v6.scrape import util as U
    giu = (U.load_whitelist, G.current)
    try:
        U.load_whitelist = lambda *a, **kw: {mo: {"x": 1}, khoa: {"x": 2}}
        G.current = lambda *a, **kw: {"v1": {"channel_id": mo}, "v2": {"channel_id": khoa}, "v3": {},
                                      "v4": {"channel_id": mo, "flags": ["minor_risk"]}}
        thu_hep({mo})
        assert list(U.load_whitelist()) == [mo] and list(G.current()) == ["v1"]
    finally:
        U.load_whitelist, G.current = giu
    print("selftest dat")


def main() -> int:
    if sys.argv[1:] == ["selftest"]:
        selftest()
        return 0
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    if sys.argv[1] not in DUOC_CHAY:
        print(f"DUNG: lop boc chi chay {DUOC_CHAY}, khong chay {sys.argv[1]!r}")
        return 4
    ids = kenh_chon()
    khoa = kiem_tap_khoa(ids)
    if not ids or khoa:
        print(f"DUNG: danh sach rong hoac co kenh thuoc tap khoa: {khoa}")
        return 4
    ids = thu_hep_them(ids, os.environ.get("P2_CHI_KENH"))
    if not ids:
        print("DUNG: P2_CHI_KENH khong con kenh nao thuoc danh sach")
        return 4
    loi = kiem_doi_so(sys.argv[1:], ids)
    if loi:
        print(f"DUNG: {loi}")
        return 4
    thu_hep(ids)
    print(f"[chi_kenh_moi] {len(ids)} kenh duoc phep", flush=True)
    mod, sys.argv = sys.argv[1], sys.argv[1:]
    runpy.run_module(mod, run_name="__main__")
    return 0


if __name__ == "__main__":
    sys.exit(main())
