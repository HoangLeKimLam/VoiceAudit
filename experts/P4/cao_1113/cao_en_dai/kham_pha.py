# -*- coding: utf-8 -*-
"""cao_en_dai buoc 1: tim bai noi tieng Anh 1 nguoi noi tu FOSDEM (nam != 2024) + media.ccc.de (su kien != 37c3), cong giay phep TUNG bai.
FOSDEM: giay phep = cau tuyen bo tren https://video.fosdem.org/ (CC BY 2.0 BE, ap moi video duoi cay do) -> kiem tung URL nam duoi video.fosdem.org/<nam>/.
CCC: giay phep = dong 'Licensed to the public under <url>' trong mo ta CUA TUNG bai (API / trang bai); chi nhan CC BY / BY-SA / CC0.
Loai: nguoi noi da trinh bay o FOSDEM 2024 hoac 37c3 (kenh tap cham longen), kenh lockbox (Guard), bai > 1 nguoi, bai < 20 phut.
  .venv/bin/python -X utf8 -B -m experts.P4.cao_1113.cao_en_dai.kham_pha --fosdem 2019 2020 2023 2025 --ccc 36c3 38c3 camp2019 camp2023 MCH2022 emf2024
-> data/scrape/cao_en_dai/meta/ung_vien.jsonl (moi nguoi 1 bai) + kham_pha_loai.tsv"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import time
import unicodedata
import urllib.request
import xml.etree.ElementTree as ET

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
OUT = os.path.join(BASE, "data", "scrape", "cao_en_dai", "meta")
UA = {"User-Agent": "Mozilla/5.0 (research data collection)"}
LIC_RE = re.compile(r"Licensed to the public under\s*(?:<a[^>]*>)?\s*(https?://creativecommons\.org/[^\s<\"]+)", re.I)


def get(url: str, tries: int = 3) -> bytes:
    for k in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(3)


def slug(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_")


def cc_ok(url: str) -> str | None:
    """'CC BY 4.0' / 'CC BY-SA 4.0' / 'CC0 1.0' neu url creativecommons la BY, BY-SA hoac CC0; None neu NC / ND / khac (ham thuan)."""
    m = re.search(r"creativecommons\.org/(licenses|publicdomain)/([a-z\-]+)/([0-9.]+)", url.lower())
    if not m:
        return None
    kind, ver = m.group(2), m.group(3)
    return {"by": f"CC BY {ver}", "by-sa": f"CC BY-SA {ver}", "zero": f"CC0 {ver}"}.get(kind)


def fosdem(year: int, ban: set, loai: list) -> list[dict]:
    root = ET.fromstring(get(f"https://fosdem.org/{year}/schedule/xml"))
    out = []
    for ev in root.iter("event"):
        title = ev.findtext("title") or ""
        persons = [p.text or "" for p in ev.iter("person")]
        vids = [l.get("href") for l in ev.iter("link") if (l.get("href") or "").startswith(f"https://video.fosdem.org/{year}/")
                and l.get("href").endswith((".webm", ".mp4", ".av1.webm"))]
        h, m = (ev.findtext("duration") or "0:0").split(":")[:2]
        dur = int(h) * 60 + int(m)
        lang = (ev.findtext("language") or "").strip().lower()
        key = f"fosdem{year}:{ev.get('id')}"
        why = ("nhieu_nguoi" if len(persons) != 1 else "khong_video" if not vids else "ngan" if dur < 20
               else "khong_en" if lang not in ("", "en", "english") else "nguoi_tap_cham" if slug(persons[0]) in ban else None)
        if why:
            loai.append((key, why, title))
            continue
        webm = sorted(vids, key=lambda u: (not u.endswith(".webm") or u.endswith(".av1.webm"), u))[0]
        out.append({"source": "fosdem", "key": key, "media": webm, "page": f"https://fosdem.org/{year}/schedule/event/{ev.findtext('slug')}/",
                    "title": title, "speaker_name": persons[0], "spk": slug(persons[0]), "event": f"fosdem{year}",
                    "room": ev.findtext("room"), "track": ev.findtext("track"), "sched_min": dur,
                    "license": "CC BY 2.0 BE", "license_src": "https://video.fosdem.org/ (tuyen bo giay phep cho moi video duoi cay nay)",
                    "license_url": "http://creativecommons.org/licenses/by/2.0/be/"})
    return out


def ccc(conf: str, ban: set, loai: list) -> list[dict]:
    d = json.loads(get(f"https://api.media.ccc.de/public/conferences/{conf}"))
    out = []
    for e in d["events"]:
        key = f"ccc:{e['guid']}"
        why = ("nhieu_nguoi" if len(e.get("persons") or []) != 1 else "khong_en" if e.get("original_language") != "eng"
               else "ngan" if (e.get("duration") or 0) < 1200 else "nguoi_tap_cham" if slug(e["persons"][0]) in ban else None)
        if why:
            loai.append((key, why, e["title"]))
            continue
        m = LIC_RE.search(e.get("description") or "")
        src = "api_description"
        if not m:   # mo ta API khong co dong giay phep -> doc trang bai
            m = LIC_RE.search(get(e["frontend_link"]).decode("utf-8", "ignore")); src = "trang_bai"
        lic = cc_ok(m.group(1)) if m else None
        if not lic:
            loai.append((key, "giay_phep:" + (m.group(1) if m else "khong_thay"), e["title"]))
            continue
        out.append({"source": "ccc", "key": key, "guid": e["guid"], "api": e["url"], "page": e["frontend_link"], "title": e["title"],
                    "speaker_name": e["persons"][0], "spk": slug(e["persons"][0]), "event": conf, "room": None, "track": None,
                    "sched_min": round(e["duration"] / 60), "license": lic, "license_url": html.unescape(m.group(1)),
                    "license_src": f"{e['frontend_link']} ({src}: 'Licensed to the public under ...')"})
    return out


def ban_set() -> set:
    """nguoi noi cua FOSDEM 2024 (moi phong) + 37c3: tap cham longen lay tu cac nguon nay (phu luc A) -> khong dung lai giong ho."""
    s = {slug(p.text or "") for p in ET.fromstring(get("https://fosdem.org/2024/schedule/xml")).iter("person")}
    s |= {slug(p) for e in json.loads(get("https://api.media.ccc.de/public/conferences/37c3"))["events"] for p in e.get("persons") or []}
    return s - {""}


def main() -> None:
    import sys
    sys.path.insert(0, BASE)
    from v6.data.lockbox import Guard
    ap = argparse.ArgumentParser()
    ap.add_argument("--fosdem", type=int, nargs="*", default=[])
    ap.add_argument("--ccc", nargs="*", default=[])
    ap.add_argument("--ra", default="ung_vien.jsonl")
    a = ap.parse_args()
    assert 2024 not in a.fosdem and "37c3" not in a.ccc, "FOSDEM 2024 / 37c3 bi cam ca nam / ca su kien"
    os.makedirs(OUT, exist_ok=True)
    ban, loai, cands = ban_set(), [], []
    for y in a.fosdem:
        cands += fosdem(y, ban, loai)
    for c in a.ccc:
        cands += ccc(c, ban, loai)
    g = Guard(set_name="cao_en_dai", allow_unknown_ids=True)
    seen = set()
    old = os.path.join(OUT, a.ra)
    if os.path.exists(old):   # dot sau: khong lay lai nguoi da co
        seen = {json.loads(l)["spk"] for l in open(old, encoding="utf-8")}
    for f in os.listdir(OUT):
        if f.startswith("ung_vien") and f.endswith(".jsonl") and f != a.ra:
            seen |= {json.loads(l)["spk"] for l in open(os.path.join(OUT, f), encoding="utf-8")}
    keep = []
    for c in cands:
        c["person"] = c["channel_id"] = f"spk:{c['spk']}"
        if c["spk"] in seen:
            loai.append((c["key"], "trung_nguoi", c["title"]))
            continue
        if g.why({"id": "caoen_" + c["key"], "meta": {"source": c["source"], "channel_id": c["channel_id"], "person": c["person"]}}):
            loai.append((c["key"], "lockbox", c["title"]))
            continue
        seen.add(c["spk"])
        c["retrieved_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        keep.append(c)
    with open(os.path.join(OUT, a.ra), "a", encoding="utf-8") as f:
        for c in keep:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with open(os.path.join(OUT, "kham_pha_loai.tsv"), "a", encoding="utf-8") as f:
        for r in loai:
            f.write("\t".join(str(x).replace("\t", " ") for x in r) + "\n")
    from collections import Counter
    print(len(keep), "ung vien;", Counter(c["event"] for c in keep), "; loai", Counter(r[1].split(":")[0] for r in loai))


if __name__ == "__main__":
    assert cc_ok("http://creativecommons.org/licenses/by/4.0") == "CC BY 4.0" and cc_ok("https://creativecommons.org/licenses/by-nc/4.0/") is None
    assert cc_ok("https://creativecommons.org/publicdomain/zero/1.0/") == "CC0 1.0" and slug("José Ö. Smith") == "jose_o_smith"
    main()
