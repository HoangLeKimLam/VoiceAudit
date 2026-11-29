# -*- coding: utf-8 -*-
"""cao_vi_hoithoai buoc 2 (cong giay phep + duyet): info.jsonl x duyet_kenh.tsv (duyet tay theo kenh: nhan / thu / loai)
-> meta/chon.tsv (video se tai) + meta/loai.tsv (video bi loai + ly do). Kiem TUNG video:
  license == 'Creative Commons Attribution license (reuse allowed)' (YouTube chi co CC BY), kenh khong thuoc phu luc A / tap khoa crc32 % 5,
  age_limit 0, khong tu khoa ton giao / tre em / truong pho thong trong tieu de + mo ta, 8-150 phut. <= --moi-kenh video / kenh.
  python -X utf8 -B experts/P4/cao_1113/cao_vi_hoithoai/chon.py [--moi-kenh 3]"""
import argparse
import csv
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from discover import OUT, banned, jl, locked  # noqa: E402

CC = "Creative Commons Attribution license (reuse allowed)"
CAM = re.compile(r"phật|chùa|thiền|kinh thánh|thánh ca|chúa|công giáo|tin lành|đạo tràng|pháp sư|tâm linh|niệm|cầu nguyện|mục sư|linh mục|"
                 r"thiếu nhi|mầm non|tiểu học|thcs|thpt|học sinh|trẻ em|bé yêu|em bé|lớp \d|ôn thi|karaoke|vietsub", re.I)
CUE = ("podcast", "trò chuyện", "phỏng vấn", "talk", "tọa đàm", "toạ đàm", "giao lưu", "đối thoại", "khách mời", "cùng", "với")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moi-kenh", type=int, default=3)
    ap.add_argument("--khong-cc", dest="khong_cc", action="store_true",
                    help="ngoai le P0 13/11: nhan ca video giay phep YouTube thuong (license rong) -> license youtube_standard, ngoai_le P0_1311")
    a = ap.parse_args()
    duyet = {r["channel_id"]: r for r in csv.DictReader(open(f"{OUT}/duyet_kenh.tsv", encoding="utf-8"), delimiter="\t")}
    ban = banned()
    tay = {r["id"]: r["ly_do"] for r in csv.DictReader(open(f"{OUT}/loai_video_tay.tsv", encoding="utf-8"), delimiter="\t")} \
        if os.path.exists(f"{OUT}/loai_video_tay.tsv") else {}
    old = {r["id"] for r in csv.DictReader(open(f"{OUT}/chon.tsv", encoding="utf-8"), delimiter="\t")} if os.path.exists(f"{OUT}/chon.tsv") else set()
    keep, drop = {}, []
    for d in jl(f"{OUT}/info.jsonl"):
        ch = d.get("channel_id") or ""
        if ch not in duyet:
            continue                                             # chua duyet kenh: de lo sau
        why = None
        if d["id"] in tay:
            why = "duyet_tay_video:" + tay[d["id"]]
        elif duyet[ch]["quyet"] == "loai":
            why = "kenh_loai:" + duyet[ch]["ly_do"]
        elif d.get("license") != CC and not (a.khong_cc and d.get("license") in (None, "")):
            why = f"giay_phep:{d.get('license')}"
        elif f"yt:{ch}" in ban:
            why = "phu_luc_A"
        elif locked(ch):
            why = "tap_khoa_crc32"
        elif d.get("age_limit"):
            why = "age_limit"
        elif CAM.search(f"{d.get('title') or ''} {(d.get('description') or '')[:500]}"):
            why = "tu_khoa_cam:" + CAM.search(f"{d.get('title') or ''} {(d.get('description') or '')[:500]}").group(0)
        elif not 480 <= (d.get("duration") or 0) <= 150 * 60:
            why = f"do_dai:{d.get('duration')}"
        if why:
            drop.append((d["id"], ch, why))
        else:
            keep.setdefault(ch, []).append(d)
    rows = []
    for ch, xs in keep.items():
        xs.sort(key=lambda d: (d["id"] not in old, -sum(c in (d.get("title") or "").lower() for c in CUE), abs((d.get("duration") or 0) - 2400)))
        for d in xs[:a.moi_kenh]:
            rows.append({"id": d["id"], "channel_id": ch, "channel": d.get("channel"), "duration": d.get("duration"), "license": d["license"] or "youtube_standard",
                         "url": d.get("webpage_url"), "upload_date": d.get("upload_date"), "subs": d.get("channel_follower_count"),
                         "duyet": duyet[ch]["quyet"], "ngoai_le": "" if d["license"] == CC else "P0_1311", "title": (d.get("title") or "").replace("\t", " ").replace("\n", " ")})
        drop += [(d["id"], ch, f"vuot_tran_{a.moi_kenh}_video_moi_kenh") for d in xs[a.moi_kenh:]]
    with open(f"{OUT}/chon.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    with open(f"{OUT}/loai_video.tsv", "w", encoding="utf-8") as f:
        f.write("id\tchannel_id\tly_do\n" + "".join(f"{i}\t{c}\t{y}\n" for i, c, y in drop))
    print(f"chon {len(rows)} video / {len(keep)} kenh; loai {len(drop)}")


if __name__ == "__main__":
    main()
