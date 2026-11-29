# -*- coding: utf-8 -*-
"""cao_da_dang (chep tu cao_vi_dai; tu khoa HOI THOAI / HOP theo CDD_LANG) buoc 1: tim video YouTube co bo loc Creative Commons (sp: CC + dai > 20 phut / 4-20 phut) theo tu khoa tieng Viet.
Chi lay metadata phang (khong tai). Ghi data/scrape/cao_vi_dai/meta/search.jsonl (them, khong ghi de dong cu).
  .venv/bin/python -X utf8 -B experts/P4/cao_1113/cao_vi_dai/tim.py
  --khong-cc: ngoai le P0 13/11 (lanes/P4/cao_1113/NGOAI_LE_GIAY_PHEP_1311.md) -> tim KHONG loc CC (chi loc do dai), tu khoa
  huong toi nguoi noi ca nhan + giong vung mien; ra meta/search_khongcc.jsonl"""
import datetime, json, os, subprocess, sys, urllib.parse

from chung import LANG, OUT, ytdlp

SP = {"EgQYAjAB": "cc_dai_20p", "EgQYAzAB": "cc_vua_4_20p"}
TU_KHOA_VI = ["tọa đàm trực tuyến", "talkshow chia sẻ", "podcast trò chuyện", "phỏng vấn khách mời", "buổi họp trực tuyến", "họp nhóm",
              "zoom meeting tiếng Việt", "hội thảo trực tuyến", "diễn đàn", "workshop chia sẻ", "sinh hoạt chuyên môn", "câu lạc bộ chia sẻ",
              "meetup", "trò chuyện cùng chuyên gia", "livestream giao lưu", "bàn tròn thảo luận", "phiên thảo luận", "hỏi đáp trực tiếp",
              "gặp gỡ giao lưu", "chia sẻ cùng khách mời", "trò chuyện cùng", "phỏng vấn nhanh", "phỏng vấn người dân", "nói chuyện với bạn",
              "hai người nói chuyện", "kể chuyện cùng bạn bè", "tâm sự cùng", "cà phê sáng", "livestream hỏi đáp", "seminar khoa học",
              "báo cáo khoa học hội nghị", "thảo luận nhóm", "phản biện", "góc chia sẻ", "chuyện trò", "đối thoại", "tập podcast",
              "talk", "chương trình giao lưu", "hội nghị trực tuyến"]
TU_KHOA_EN = ["podcast conversation", "panel discussion", "roundtable discussion", "community call", "community meeting", "working group meeting",
              "sig meeting", "office hours", "weekly sync", "town hall meeting", "interview podcast", "fireside chat", "meetup talk q&a",
              "group discussion", "book club discussion", "study group", "user group meeting", "standup meeting", "team meeting recording",
              "board meeting", "open meeting", "public meeting", "council meeting", "planning meeting", "workshop discussion",
              "conversation with", "chat with", "live q&a", "ask me anything", "debate club", "seminar discussion", "reading group",
              "journal club", "hangout", "twitter spaces recording", "discord stage", "virtual meetup", "contributor call", "maintainers call",
              "steering committee meeting"]
TU_KHOA = TU_KHOA_EN if LANG == "en" else TU_KHOA_VI


SP_KCC = {"EgIYAg==": "dai_20p", "EgIYAw==": "vua_4_20p"}
TU_KHOA_KCC = ["vlog tâm sự một mình", "podcast cá nhân tiếng Việt", "nói chuyện cùng các bạn", "livestream trò chuyện", "chia sẻ thật lòng",
               "kể chuyện đời mình", "vlog miền Tây", "giọng miền Tây nói chuyện", "vlog Huế", "giọng Huế", "vlog Nghệ An", "giọng Nghệ An",
               "vlog Quảng Nam", "giọng Quảng", "vlog Bình Định", "vlog Thanh Hóa", "vlog Hải Phòng", "vlog Nam Định", "vlog Tây Nguyên",
               "vlog Đà Nẵng", "vlog Cần Thơ", "vlog Hà Tĩnh", "vlog Quảng Bình", "vlog Thái Bình", "vlog Sóc Trăng", "vlog Bến Tre",
               "nông dân chia sẻ kinh nghiệm", "thợ sửa chữa hướng dẫn", "bác sĩ chia sẻ", "giảng viên chia sẻ", "kỹ sư chia sẻ",
               "lập trình viên chia sẻ", "du học sinh tâm sự", "người Việt ở nước ngoài tâm sự", "review sách", "tâm sự nghề",
               "kinh nghiệm khởi nghiệp", "hướng dẫn nấu ăn nói chuyện", "câu chuyện cuộc sống tâm sự", "đọc và bình luận"]


def main():
    if "--khong-cc" in sys.argv:
        global SP, TU_KHOA
        SP, TU_KHOA = SP_KCC, TU_KHOA_KCC
    out = os.path.join(OUT, "meta", "search_khongcc.jsonl" if "--khong-cc" in sys.argv else "search.jsonl")
    done = {(json.loads(l)["query"], json.loads(l)["sp"]) for l in open(out, encoding="utf-8")} if os.path.exists(out) else set()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "a", encoding="utf-8") as f:
        for q in TU_KHOA:
            for sp in SP:
                if (q, sp) in done:
                    continue
                url = "https://www.youtube.com/results?" + urllib.parse.urlencode({"search_query": q, "sp": sp})
                r = ytdlp(["--flat-playlist", "-J", "--playlist-end", "120", url])
                if r.returncode:
                    print("loi", q, sp, r.stderr[-300:], file=sys.stderr)
                    continue
                now = datetime.datetime.now().isoformat(timespec="seconds")
                for e in json.loads(r.stdout).get("entries") or []:
                    f.write(json.dumps({"id": e.get("id"), "channel_id": e.get("channel_id"), "channel": e.get("channel"), "duration": e.get("duration"),
                                        "title": e.get("title"), "query": q, "sp": sp, "retrieved_at": now}, ensure_ascii=False) + "\n")
                f.flush()
                print(q, SP[sp], "ok", flush=True)


if __name__ == "__main__":
    main()
