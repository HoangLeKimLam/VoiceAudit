# -*- coding: utf-8 -*-
"""cao_en_dai buoc 1b: YouTube CC BY — tim bang tim kiem co loc Creative Commons (sp=EgIwAQ==), roi KIEM TUNG VIDEO bang metadata yt-dlp:
license == 'Creative Commons Attribution license (reuse allowed)'; kenh khong chuyen (so nguoi theo doi < --max-fol, khong tick xac minh);
dai >= 20 phut; ngon ngu en (neu co ghi); khong ton giao / tre em / truong pho thong / nhac (tu khoa tieu de + mo ta + ten kenh);
khong thuoc phu luc A / tap khoa (Guard); moi kenh 1 video. person = 'yt:<channel_id>' (= quy uoc kho).
  PATH=<node>:$PATH PYTHONPATH=<yt-dlp 2026> .venv/bin/python -X utf8 -B -m experts.P4.cao_1113.cao_en_dai.kham_pha_yt --q "lecture" "podcast" ...
-> meta/ung_vien_yt.jsonl"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.parse

from experts.P4.cao_1113.cao_en_dai.kham_pha import BASE, OUT

CC = "Creative Commons Attribution license (reuse allowed)"
CAM = re.compile(r"\b(church|sermon|bible|jesus|christ|god|gospel|pray|prayer|worship|islam|quran|allah|muslim|hindu|buddh\w*|mosque|temple|"
                 r"kids?|children|child|toddler|nursery|preschool|kindergarten|elementary|primary school|high school|middle school|grade \d+|"
                 r"k-12|homeschool|music|song|remix|lyrics|asmr|meditation|sleep|religio\w*|spiritual|faith|scripture|rosary|catholic|"
                 r"baptist|ministry|pastor|rabbi|torah|imam|devotional|minecraft|fortnite|gameplay)\b", re.I)


TO_CHUC = re.compile(r"\b(universit\w*|college|institut\w*|school|academy|foundation|news|tv|radio|official|government|ministry|council|"
                     r"department|agency|media|studios?|network|channel|press|records|entertainment|broadcast\w*)\b", re.I)   # kenh to chuc / chuyen nghiep


def ytdlp(args: list[str], timeout: int = 300) -> list[dict]:
    r = subprocess.run([sys.executable, "-m", "yt_dlp", "--js-runtimes", "node", "--ignore-errors", "--no-warnings", "-J", *args],
                       capture_output=True, text=True, timeout=timeout)
    try:
        d = json.loads(r.stdout) if r.stdout.strip() else None
        return [d] if isinstance(d, dict) else []
    except ValueError:
        return []


LIEN_MACH = re.compile(r"\b(talk|lecture|webinar|meetup|seminar|presentation|workshop|recording|recorded|zoom|livestream|live stream)\b", re.I)


UNG_DUNG = [(r"\bzoom\b", "zoom"), (r"google meet", "google_meet"), (r"\bteams\b", "ms_teams"), (r"\bwebex\b", "webex"),
            (r"\bskype\b", "skype"), (r"streamyard", "streamyard"), (r"\bobs\b", "obs")]
THIET_BI = [(r"\biphone\b|\bphone\b|\bsmartphone\b|\bandroid phone\b", "dien_thoai"), (r"\bgopro\b", "gopro"),
            (r"\blaptop\b|\bmacbook\b", "laptop"), (r"\bwebcam\b", "webcam"),
            (r"blue yeti|\byeti\b|shure|\brode\b|usb mic|at2020|fifine|samson q2u", "micro_usb_ban"), (r"lapel|lavalier", "micro_cai_ao")]
KIEU = [(r"\bpodcast\b|\bepisode\b|\bep\.? ?\d", "podcast"), (r"\bvlog\b|walk(ing)? (and|&) talk|\bwalk with me\b", "vlog"),
        (r"\blive\b|livestream|live stream", "live"), (r"\btalk\b|\blecture\b|\bseminar\b|\bwebinar\b|\bmeetup\b|\bpresentation\b", "bai_noi")]


def suy(txt: str, bang: list) -> str | None:
    """nhan dau tien khop trong bang regex (ham thuan)."""
    return next((v for r, v in bang if re.search(r, txt, re.I)), None)


def tim(q: str, n: int, cc: bool = True) -> list[str]:
    url = f"https://www.youtube.com/results?search_query={urllib.parse.quote(q)}" + ("&sp=EgIwAQ%3D%3D" if cc else "")
    d = ytdlp(["--flat-playlist", "--playlist-end", str(n), url])
    return [e["id"] for e in (d[0].get("entries") or []) if e.get("id") and len(e["id"]) == 11] if d else []


def main() -> None:
    sys.path.insert(0, BASE)
    from v6.data.lockbox import Guard
    from experts.P4.sinh_tep_dai import kenh_cam
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--max-fol", dest="max_fol", type=int, default=50000)
    ap.add_argument("--khong-cc", dest="khong_cc", action="store_true",
                    help="ngoai le P0 13/11 (lanes/P4/cao_1113/NGOAI_LE_GIAY_PHEP_1311.md): nhan ca video khong CC, chi khi da phat truc tiep (was_live) "
                         "hoac tieu de la ban ghi bai noi / bai giang / webinar (it bi cat ghep)")
    ap.add_argument("--mo-rong", dest="mo_rong", action="store_true", help="(dot 5, da dang dieu kien ghi) khong CC: bo yeu cau live / bai noi; ghi kieu_noi_dung")
    ap.add_argument("--min-phut", dest="min_phut", type=float, default=20.0)
    ap.add_argument("--dot", default="", help="nhan dot ghi vao ung vien")
    a = ap.parse_args()
    ban = kenh_cam(os.path.join(BASE, "supplement", "kenh_tap_cham_long.md")) | {
        "yt:UCG4ZjL-JpSqwPoxd5yNpMGA", "yt:UCnjhMYHUcZMCfGbukz05DhA"}   # tap khoa (phu luc A)
    g = Guard(set_name="cao_en_dai", allow_unknown_ids=True)
    out_p = os.path.join(OUT, "ung_vien_yt.jsonl")
    seen_ch = {json.loads(l)["channel_id"] for l in open(out_p, encoding="utf-8")} if os.path.exists(out_p) else set()
    loai_p = os.path.join(OUT, "kham_pha_yt_loai.tsv")
    seen_v = {l.split("\t")[0] for l in open(loai_p, encoding="utf-8")} if os.path.exists(loai_p) else set()
    for q in a.q:
        q, _, giong = q.partition("|")   # "truy van|giong muc tieu" (vd "nigerian podcast|chau_phi"): giong theo truy van, KHONG kiem
        ids = tim(q, a.n, not a.khong_cc)
        print(q, len(ids), "video", flush=True)
        for vid in ids:
            if vid in seen_v:
                continue
            seen_v.add(vid)
            d = ytdlp(["--skip-download", f"https://www.youtube.com/watch?v={vid}"], 120)
            if not d:
                open(loai_p, "a", encoding="utf-8").write(f"{vid}\tkhong_doc_duoc_metadata\n"); continue
            d = d[0]
            ch = d.get("channel_id") or ""
            txt = " ".join(str(d.get(k) or "") for k in ("title", "description", "channel")) + " " + " ".join(d.get("tags") or []) + " " + " ".join(d.get("categories") or [])
            fol = d.get("channel_follower_count") or 0
            lang = (d.get("language") or "").lower()
            m = CAM.search(txt)
            is_cc = d.get("license") == CC
            why = ("giay_phep:" + str(d.get("license")) if not is_cc and not a.khong_cc
                   else "khong_cc_khong_ro_lien_mach" if not is_cc and not a.mo_rong and not (d.get("was_live") or LIEN_MACH.search(str(d.get("title"))))
                   else "trung_kenh" if ch in seen_ch
                   else "kenh_cam" if f"yt:{ch}" in ban else f"kenh_lon:{fol}" if fol >= a.max_fol or d.get("channel_is_verified")
                   else f"kenh_to_chuc:{d.get('channel')}" if TO_CHUC.search(str(d.get("channel") or ""))
                   else "ngan" if (d.get("duration") or 0) < a.min_phut * 60 else "dai_qua" if (d.get("duration") or 0) > 4 * 3600
                   else f"ngon_ngu:{lang}" if lang and not lang.startswith("en") else "dang_live" if d.get("is_live")
                   else f"noi_dung:{m.group(0)}" if m else None)
            if not why and g.why({"id": f"caoen_yt_{vid}", "meta": {"source": "yt", "channel_id": ch, "person": f"yt:{ch}"}}):
                why = "lockbox"
            if why:
                open(loai_p, "a", encoding="utf-8").write(f"{vid}\t{why}\t{str(d.get('title'))[:80]}\n"); continue
            seen_ch.add(ch)
            c = {"source": "yt", "key": f"yt:{vid}", "media": f"https://www.youtube.com/watch?v={vid}", "page": f"https://www.youtube.com/watch?v={vid}",
                 "title": d.get("title"), "speaker_name": d.get("channel"), "spk": ch, "event": "youtube", "room": None, "track": q,
                 "sched_min": round((d.get("duration") or 0) / 60), "license": "CC BY 3.0 (YouTube: " + CC + ")" if is_cc else "youtube_standard",
                 "license_url": "https://creativecommons.org/licenses/by/3.0/legalcode" if is_cc else None,
                 **({} if is_cc else {"giay_phep_ngoai_le": "P0_1311"}), "was_live": bool(d.get("was_live")), "license_src": f"yt-dlp metadata 'license' cua chinh video {vid}",
                 "person": f"yt:{ch}", "channel_id": ch, "channel_follower_count": fol, "upload_date": d.get("upload_date"),
                 "yt_language": lang or None, "retrieved_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "dot": a.dot or None,
                 "giong_muc_tieu": giong or None, "kieu_noi_dung": "live" if d.get("was_live") else suy(txt, KIEU),
                 "ung_dung": "youtube_live" if d.get("was_live") and not suy(txt, UNG_DUNG) else suy(txt, UNG_DUNG),
                 "thiet_bi": suy(txt, THIET_BI), "thiet_bi_ung_dung_suy_doan": True}
            open(out_p, "a", encoding="utf-8").write(json.dumps(c, ensure_ascii=False) + "\n")
            print("  +", vid, ch, fol, c["title"][:70], flush=True)


if __name__ == "__main__":
    assert CAM.search("Sunday sermon") and CAM.search("for kids") and not CAM.search("Linux kernel scheduling lecture")
    main()
