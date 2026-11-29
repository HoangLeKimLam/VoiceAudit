# -*- coding: utf-8 -*-
"""P2 — GOI Y KENH MOI tu ket qua `discover search` (data/scrape/meta/search.jsonl): gom theo kenh, bo kenh da co trong whitelist,
bo kenh thuoc TAP KHOA (crc32('yt:<channel_id>') % 5 == 0 — khong tai, khong giu), va so loc bang CHINH cac luat noi dung cua
v6.scrape.gate (ton giao, tre em, hoc sinh, tieu de da bien tap). Chi dung METADATA da co, khong goi mang.

Day la danh sach de NGUOI duyet (kenh khong chuyen? chu so huu that?), khong tu them vao whitelist.

  python lanes/P2/cao/goi_y_kenh.py [--min-video 3] [--top 80]        ·        python lanes/P2/cao/goi_y_kenh.py selftest"""
from __future__ import annotations

import argparse
import os
import re
import sys
from collections import Counter, defaultdict

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, BASE)

VI_RE = re.compile(r"[ăâđêôơưàảãáạằẳẵắặầẩẫấậèẻẽéẹềểễếệìỉĩíịòỏõóọồổỗốộờởỡớợùủũúụừửữứựỳỷỹýỵ]", re.I)
MAX_BAD = 0.34                                                       # ti le tieu de vuong luat noi dung toi da de con duoc goi y


def la_tieng_viet(title: str) -> bool:
    return len(VI_RE.findall(title or "")) >= 3


def fold_kenh(cid: str) -> int:
    from v6 import common as C
    return C.assign_fold([f"yt:{cid}"])


def co_cua_tieu_de(title: str, channel: str, cid: str) -> list[str]:
    """Cac ly do noi dung (theo luat cua gate) khien mot video bi loai / bi gan co."""
    from v6.scrape import gate as G
    t = G._nfkc(title)
    out = []
    if G.TITLE_RE.search(t):
        out.append("bien_tap")
    if G.CHILD_RE.search(t) or G.CHILD_HARD_RE.search(t) or G.CHILD_SOFT_RE.search(t):
        out.append("tre_em")
    if G.MINOR_RE.search(t):
        out.append("hoc_sinh")
    if G.RELIG_SENS_RE.search(t) or G.is_religious({"channel_id": cid, "channel": channel, "title": title}):
        out.append("ton_giao")
    return out


def gom(rows: list[dict], wl: dict) -> list[dict]:
    by = defaultdict(list)
    for r in rows:
        if r.get("channel_id"):
            by[r["channel_id"]].append(r)
    out = []
    for cid, rs in by.items():
        vids = {r["id"]: r for r in rs}
        ten = next((r.get("channel") for r in rs if r.get("channel")), "")
        co = Counter(c for r in vids.values() for c in co_cua_tieu_de(r.get("title") or "", ten, cid))
        out.append({"cid": cid, "ten": ten, "n": len(vids), "gio": sum((r.get("duration") or 0) for r in vids.values()) / 3600,
                    "vi": sum(la_tieng_viet(r.get("title") or "") for r in vids.values()) / len(vids), "co": dict(co),
                    "xau": max(co.values(), default=0) / len(vids), "fold": fold_kenh(cid), "wl": cid in wl,
                    "truy_van": sorted({r.get("query") for r in rs if r.get("query")}), "tieu_de": [r.get("title") for r in list(vids.values())[:4]]})
    return out


def selftest() -> None:
    assert la_tieng_viet("Buổi học trực tuyến số 3") and not la_tieng_viet("Weekly webinar on Python")
    assert "ton_giao" in co_cua_tieu_de("Pháp thoại tối thứ bảy", "Chùa X", "c1") and "tre_em" in co_cua_tieu_de("Tiếng Anh cho bé", "K", "c2")
    assert "hoc_sinh" in co_cua_tieu_de("Luyện thi vào 10 môn Toán", "K", "c3") and co_cua_tieu_de("Hội thảo quản trị dự án", "K", "c4") == []
    rows = [{"id": f"v{n}", "channel_id": "UCabc", "channel": "Kênh A", "duration": 3600, "title": "Hội thảo quản trị dự án", "query": "q"} for n in range(3)]
    rows.append(dict(rows[0]))                                       # video lap lai o truy van khac khong dem hai lan
    g = gom(rows, {})
    assert len(g) == 1 and g[0]["n"] == 3 and abs(g[0]["gio"] - 3.0) < 1e-9 and g[0]["vi"] == 1.0 and g[0]["xau"] == 0 and 0 <= g[0]["fold"] < 5
    print("selftest dat")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="xem", choices=("xem", "selftest"))
    ap.add_argument("--min-video", type=int, default=3)
    ap.add_argument("--top", type=int, default=80)
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        selftest()
        return 0
    sys.stdout.reconfigure(encoding="utf-8")
    from v6.scrape import util as U
    ch = gom(U.read_jsonl(U.SEARCH), U.load_whitelist())
    vi = [c for c in ch if c["vi"] >= 0.6]
    print(f"kenh trong ket qua tim: {len(ch)} · tieu de tieng Viet: {len(vi)} · da co trong whitelist: {sum(c['wl'] for c in vi)} · "
          f"thuoc tap khoa (bo): {sum(c['fold'] == 0 and not c['wl'] for c in vi)}")
    ok = [c for c in vi if not c["wl"] and c["fold"] != 0 and c["n"] >= a.min_video and c["xau"] <= MAX_BAD]
    print(f"con lai sau so loc (>= {a.min_video} video, <= {MAX_BAD:.0%} tieu de vuong luat noi dung): {len(ok)} kenh\n")
    for c in sorted(ok, key=lambda c: -c["n"])[:a.top]:
        print(f"{c['cid']} f{c['fold']} · {c['n']:3d} video · {c['gio']:6.1f} h · co {c['co'] or '-'} · {c['ten']}")
        for t in c["tieu_de"]:
            print(f"      {(t or "")[:110]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
