# -*- coding: utf-8 -*-
"""cao_da_dang (chep tu cao_vi_dai, them: loai kenh da dung o moi bo khac, tu khoa en, KHONG ngoai le) buoc 3: cong giay phep TUNG VIDEO. Doc danh sach id (moi dong 'id' hoac 'id<TAB>...'), goi yt-dlp -j --skip-download
theo lo 20, ghi data/scrape/cao_vi_dai/meta/giay_phep.jsonl (them; bo qua id da co): license, kenh, do dai, live, tieu de, mo ta...
Quyet dinh 'gate_ok' = license dung chuoi CC BY cua YouTube + kenh khong cam / khong tap khoa crc32 % 5 + >= 330 s + khong tu khoa loai tru.
--ngoai-le (ngoai le P0 13/11, lanes/P4/cao_1113/NGOAI_LE_GIAY_PHEP_1311.md): KHONG doi hoi CC; video khong CC van qua cong nhung ghi
  license_thuc = 'youtube_standard' (hoac chuoi license that) + giay_phep_ngoai_le = 'P0_1311' de tach duoc. Moi luat khac giu nguyen.
  .venv/bin/python -X utf8 -B experts/P4/cao_1113/cao_vi_dai/giay_phep.py <tep_id> [--ngoai-le]"""
import datetime, json, os, re, sys

from chung import CC_BY, OUT, kenh_cam, kenh_da_dung, khoa_crc, ytdlp

# tu khoa loai tru (ton giao / tre em / truong pho thong / truyen hinh bao chi) tren ten kenh + tieu de
LOAI = re.compile(r"chùa|phật|pháp thoại|thiền|kinh thánh|thánh lễ|hội thánh|giáo xứ|giáo phận|công giáo|tin lành|mục sư|linh mục|"
                  r"thượng tọa|đại đức|sư cô|ni sư|thầy thích|tịnh độ|niệm|cao đài|chúa|bài giảng lễ|"
                  r"thiếu nhi|mầm non|mẫu giáo|trẻ em|cho bé|bé học|baby|kids|hoạt hình|truyện cổ tích|"
                  r"lớp \d|lớp1|thpt|thcs|tiểu học|ôn thi|thi vào 10|đại học quốc gia đề|gia sư|học sinh|"
                  r"\bvtv|\bhtv|truyền hình|official|tin tức|thời sự|news|vietsub|thuyết minh|lồng tiếng|"
                  r"\b(church|sermon|bible|jesus|christ|gospel|pray|prayer|worship|islam|quran|allah|muslim|hindu|buddh\w*|mosque|"
                  r"kids?|children|toddler|nursery|preschool|kindergarten|elementary school|high school|middle school|grade \d+|k-12|homeschool|"
                  r"lyrics|asmr|meditation|religio\w*|spiritual|scripture|rosary|catholic|baptist|ministry|pastor|rabbi|torah|imam|devotional|"
                  r"tv|broadcast|radio)\b", re.I)


def gate(r: dict, cam: dict, ngoai_le: bool = False, dung: frozenset = frozenset()) -> list:
    why = []
    person = f"yt:{r.get('channel_id')}"
    if r.get("license") != CC_BY and not ngoai_le:
        why.append(f"license:{r.get('license')}")
    if person in cam:
        why.append(f"kenh_cam:{cam[person]}")
    if person in dung:
        why.append("kenh_da_dung_o_bo_khac")
    if khoa_crc(person):
        why.append("tap_khoa_crc32")
    if (r.get("duration") or 0) < 330:
        why.append("ngan_hon_330s")
    if LOAI.search(f"{r.get('channel') or ''} {r.get('title') or ''}"):
        why.append("tu_khoa_loai_tru")
    if ngoai_le and r.get("license") != CC_BY and (r.get("channel_follower_count") or 0) > 1_000_000:
        why.append("kenh_lon_tren_1tr_theo_doi_nghi_chuyen")             # khong CC: chi kenh khong chuyen
    if r.get("live_status") in ("is_live", "is_upcoming"):
        why.append("dang_live")
    return why


def main():
    ids = [l.split("\t")[0].strip() for l in open(sys.argv[1], encoding="utf-8") if l.strip() and not l.startswith("#")]
    out = os.path.join(OUT, "meta", "giay_phep.jsonl")
    done = {json.loads(l)["id"] for l in open(out, encoding="utf-8")} if os.path.exists(out) else set()
    todo = [i for i in dict.fromkeys(ids) if i not in done]
    cam, dung = kenh_cam(), frozenset(kenh_da_dung())
    ngoai_le = "--ngoai-le" in sys.argv
    assert not ngoai_le, "16/11: chi CC BY (BRIEF_DA_DANG), khong dung ngoai le P0_1311"
    print(len(todo), "video can kiem", flush=True)
    for k in range(0, len(todo), 20):
        lo = todo[k:k + 20]
        r = ytdlp(["-j", "--skip-download", "--ignore-errors"] + [f"https://www.youtube.com/watch?v={i}" for i in lo], timeout=1800)
        now = datetime.datetime.now().isoformat(timespec="seconds")
        seen = set()
        with open(out, "a", encoding="utf-8") as f:
            for line in r.stdout.splitlines():
                try:
                    j = json.loads(line)
                except ValueError:
                    continue
                row = {x: j.get(x) for x in ("id", "channel_id", "channel", "uploader", "uploader_id", "license", "duration", "language",
                                             "live_status", "was_live", "title", "upload_date", "categories", "tags", "webpage_url", "availability",
                                             "channel_follower_count")}
                row["description"] = (j.get("description") or "")[:600]
                row["retrieved_at"] = now
                why = gate(row, cam, ngoai_le, dung)
                cc = row.get("license") == CC_BY
                row.update(gate_ok=not why, gate_why=why, cc=cc, license_thuc=row.get("license") or "youtube_standard",
                           giay_phep_ngoai_le=None if cc else "P0_1311")
                seen.add(row["id"])
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            for i in lo:
                if i not in seen:
                    f.write(json.dumps({"id": i, "gate_ok": False, "gate_why": ["khong_lay_duoc_metadata"], "retrieved_at": now}) + "\n")
        print(k + len(lo), "/", len(todo), flush=True)


if __name__ == "__main__":
    main()
