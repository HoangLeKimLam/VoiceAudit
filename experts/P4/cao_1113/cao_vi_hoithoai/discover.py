# -*- coding: utf-8 -*-
"""cao_vi_hoithoai buoc 1: tim video hoi thoai tieng Viet tren YouTube bang bo loc Creative Commons (sp=EgIwAQ==),
roi lay metadata day du TUNG video (truong `license`) -> data/scrape/cao_vi_hoithoai/meta/{flat,info}.jsonl.
Bo ngay tu dau: kenh phu luc A / kenh_tap_cham_long.md, kenh tap khoa crc32('yt:<id>') % 5 == 0.
  python -X utf8 -B experts/P4/cao_1113/cao_vi_hoithoai/discover.py search  [tu khoa ...]
  python -X utf8 -B experts/P4/cao_1113/cao_vi_hoithoai/discover.py info    (metadata day du cho ung vien chua co)"""
import json
import os
import re
import subprocess
import sys
import urllib.parse
import zlib

R = "/data/work/longvnm/local/VoiceAudit_longvnm"
OUT = f"{R}/data/scrape/cao_vi_hoithoai/meta"
YTDLP = f"{R}/experts/P4/cao_1113/cao_vi_hoithoai/ytdlp.sh"
QUERIES = ["podcast", "trò chuyện", "phỏng vấn", "talkshow", "tọa đàm", "giao lưu", "tâm sự", "nói chuyện cùng", "khách mời",
           "thảo luận", "đối thoại", "cuộc trò chuyện", "trao đổi cùng", "chia sẻ kinh nghiệm", "buổi chia sẻ", "hỏi đáp", "tán gẫu",
           "chuyện nghề", "podcast tiếng việt", "phỏng vấn sinh viên", "webinar", "hội thảo", "bàn luận", "radio trò chuyện",
           "cafe trò chuyện", "nói chuyện với", "trò chuyện với", "phỏng vấn chuyên gia", "talk show", "livestream trò chuyện",
           "podcast tập", "tập podcast", "chém gió", "nhận định", "bình luận", "đàm đạo", "chia sẻ cùng", "góc nhìn"]
BANNED_MD = [f"{R}/supplement/kenh_tap_cham_long.md"]


def banned() -> set:
    out = set()
    for p in BANNED_MD:
        out |= {l.strip()[3:-1] for l in open(p, encoding="utf-8") if l.strip().startswith("- `") and l.strip().endswith("`")}
    return out


def locked(ch: str) -> bool:
    return zlib.crc32(f"yt:{ch}".encode()) % 5 == 0


def jl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")] if os.path.exists(path) else []


NOCC = os.environ.get("KHONG_CC") == "1"   # ngoai le P0 13/11 (lanes/P4/cao_1113/NGOAI_LE_GIAY_PHEP_1311.md): tim KHONG bo loc CC, ghi flat_nocc.jsonl
FLAT = f"{OUT}/flat_nocc.jsonl" if NOCC else f"{OUT}/flat.jsonl"


def search(qs):
    seen = {d["id"] for d in jl(f"{OUT}/flat.jsonl")} | {d["id"] for d in jl(f"{OUT}/flat_nocc.jsonl")}
    ban = banned()
    with open(FLAT, "a", encoding="utf-8") as f:
        for q in qs:
            url = f"https://www.youtube.com/results?search_query={urllib.parse.quote(q)}" + ("" if NOCC else "&sp=EgIwAQ%253D%253D")
            p = subprocess.run([YTDLP, "--flat-playlist", "-j", "--playlist-end", "200", "--sleep-requests", "1", url],
                               capture_output=True, text=True, timeout=900)
            n = 0
            for l in p.stdout.splitlines():
                try:
                    d = json.loads(l)
                except ValueError:
                    continue
                ch = d.get("channel_id") or ""
                if d.get("id") in seen or not ch:
                    continue
                seen.add(d["id"])
                n += 1
                f.write(json.dumps({"id": d["id"], "q": q, "dur": d.get("duration"), "channel_id": ch, "channel": d.get("channel"),
                                    "title": d.get("title"), "ban": f"yt:{ch}" in ban, "lockbox": locked(ch)}, ensure_ascii=False) + "\n")
            print(f"[{q}] +{n} moi (rc={p.returncode})", flush=True)


KEEP = ("id", "title", "description", "duration", "channel_id", "channel", "channel_follower_count", "uploader_id", "license",
        "categories", "tags", "upload_date", "language", "was_live", "live_status", "view_count", "webpage_url", "age_limit")


def info():
    have = {d["id"] for d in jl(f"{OUT}/info.jsonl")}
    todo = [d for d in jl(FLAT) if d["id"] not in have and not d["ban"] and not d["lockbox"]
            and (d.get("dur") or 0) >= 240]
    cue = ("podcast", "trò chuyện", "phỏng vấn", "talk", "tọa đàm", "toạ đàm", "giao lưu", "khách mời", "đối thoại", "tâm sự", "cùng", "với",
           "ep", "tập", "#", "chia sẻ", "trao đổi", "thảo luận", "nói chuyện")
    todo.sort(key=lambda d: -sum(c in (d.get("title") or "").lower() for c in cue))     # tieu de giong hoi thoai lay truoc
    if os.environ.get("CUE_ONLY") == "1":   # dot 3: YouTube cham -> chi lay tieu de co tu khoa hoi thoai manh
        manh = ("podcast", "phỏng vấn", "trò chuyện", "tọa đàm", "toạ đàm", "talkshow", "talk show", "giao lưu", "khách mời", "đối thoại", "tâm sự cùng")
        todo = [d for d in todo if any(c in (d.get("title") or "").lower() for c in manh)]
    if NOCC:   # vong tron theo kenh (nhieu kenh khac nhau truoc), 10-120 phut, toi da MAX_INFO video moi lan chay
        bo = re.compile(r"phật|chùa|thiền|kinh thánh|thánh ca|chúa|công giáo|đạo tràng|pháp sư|tâm linh|niệm|cầu nguyện|thiếu nhi|mầm non|tiểu học|"
                        r"thcs|thpt|học sinh|trẻ em|bé |karaoke|vietsub|nhạc|lofi|audio truyện|truyện ma|đọc truyện|sách nói|full movie|phim |"
                        r"tập \d+ vtv|vtv|htv|thvl|game|minecraft|liên quân|free fire|asmr", re.I)
        todo = [d for d in todo if 600 <= (d.get("dur") or 0) <= 7200 and not bo.search(f"{d.get('title') or ''} {d.get('channel') or ''}")]
        rank, seen = {}, {}
        for d in todo:
            seen[d["channel_id"]] = seen.get(d["channel_id"], 0) + 1
            rank[d["id"]] = seen[d["channel_id"]]
        todo.sort(key=lambda d: rank[d["id"]])
        todo = todo[:int(os.environ.get("MAX_INFO", "600"))]
    print(len(todo), "video can metadata", flush=True)
    with open(f"{OUT}/info.jsonl", "a", encoding="utf-8") as f:
        for i in range(0, len(todo), 25):
            ids = [f"https://www.youtube.com/watch?v={d['id']}" for d in todo[i:i + 25]]
            p = subprocess.run([YTDLP, "-j", "--skip-download", "--no-warnings", "--ignore-errors", "--sleep-requests", "1", *ids],
                               capture_output=True, text=True, timeout=1800)
            for l in p.stdout.splitlines():
                try:
                    d = json.loads(l)
                except ValueError:
                    continue
                f.write(json.dumps({k: d.get(k) for k in KEEP}, ensure_ascii=False) + "\n")
            f.flush()
            print(i + 25, "/", len(todo), flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    search(sys.argv[2:] or QUERIES) if sys.argv[1] == "search" else info()
