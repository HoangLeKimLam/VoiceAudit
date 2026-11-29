# -*- coding: utf-8 -*-
"""cao_da_dang (chep tu cao_vi_dai; nguon tim CC cua minh + agent cu, dem tieu de hoi thoai) buoc 2: gom ket qua tim CC (meta/search.jsonl cua minh + data/scrape/meta/search.jsonl cua nhom 17/10) theo kenh,
bo kenh cam / tap khoa crc32 / da dung o hosts_long_vi_p4(hoc) / tu khoa loai tru, in bang de CHON TAY (khong nghe, theo ten + tieu de).
Ra meta/kenh_ung_vien.tsv.  .venv/bin/python -X utf8 -B experts/P4/cao_1113/cao_vi_dai/chon.py
  --video <kenh_lo.tsv> <ra.txt> [--moi-kenh 4]: id video cua cac kenh da chon tay (tu ket qua tim + meta/kenh_video.jsonl),
  330 s - 3 h, uu tien 10-30 phut roi 10-60 phut, toi da --moi-kenh video / kenh -> tep id cho giay_phep.py"""
import collections, json, os, re

from chung import BASE, LANG, OUT, kenh_cam, kenh_da_dung, khoa_crc
from giay_phep import LOAI


HT = re.compile(r"tọa đàm|toạ đàm|talk|podcast|phỏng vấn|trò chuyện|giao lưu|khách mời|hội thảo|webinar|thảo luận|đối thoại|họp|hội nghị|"
                r"diễn đàn|workshop|seminar|meetup|bàn tròn|hỏi đáp|livestream|cùng|với|tâm sự|chia sẻ|"
                r"panel|roundtable|discussion|conversation|interview|meeting|call|office hours|sync|town hall|fireside|q&a|ama|chat|"
                r"debate|club|group|hangout|spaces|episode|ep\.? ?\d|with ", re.I)


def nguon() -> list:
    """ket qua tim (chi CC) cua minh + cua cac agent cu, chuan hoa truong (id, channel_id, channel, duration, title, query)."""
    ps = [os.path.join(OUT, "meta", "search.jsonl"), os.path.join(BASE, "data", "scrape", "cao_vi_hoithoai", "meta", "flat.jsonl")]
    if LANG == "vi":
        ps += [os.path.join(BASE, "data", "scrape", "cao_vi_dai", "meta", "search.jsonl"), os.path.join(BASE, "data", "scrape", "meta", "search.jsonl")]
    rows = []
    for p in ps:
        if os.path.exists(p):
            for l in open(p, encoding="utf-8"):
                r = json.loads(l)
                rows.append({"id": r.get("id"), "channel_id": r.get("channel_id"), "channel": re.sub(r"\s", " ", r.get("channel") or ""),
                             "duration": r.get("duration") or r.get("dur") or 0, "title": re.sub(r"\s", " ", r.get("title") or ""), "query": r.get("query") or r.get("q")})
    return rows


def main():
    cam, dung = kenh_cam(), kenh_da_dung()
    by = collections.defaultdict(dict)
    for r in nguon():
        if r["channel_id"] and r["id"] and r["duration"] >= 330:
            by[r["channel_id"]][r["id"]] = r
    out = []
    for ch, vids in by.items():
        p = f"yt:{ch}"
        name = next(iter(vids.values()))["channel"]
        why = "cam" if p in cam else "crc" if khoa_crc(p) else "da_dung" if p in dung else ""
        nloai = sum(bool(LOAI.search(f"{name} {v['title']}")) for v in vids.values())
        if nloai * 2 >= len(vids):
            why = why or "tu_khoa"
        ht = sum(bool(HT.search(v["title"])) for v in vids.values())
        out.append((why, -ht, -len(vids), ch, name, len(vids), sum(v["duration"] for v in vids.values()) / 3600,
                    " | ".join(v["title"][:60] for v in list(vids.values())[:4])))
    out.sort()
    with open(os.path.join(OUT, "meta", "kenh_ung_vien.tsv"), "w", encoding="utf-8") as f:
        f.write("loai\tn_hoi_thoai\tchannel_id\tkenh\tn_video_330s\tgio\tvi_du_tieu_de\n")
        for why, ht, _, ch, name, n, h, t in out:
            f.write(f"{why}\t{-ht}\t{ch}\t{name}\t{n}\t{h:.1f}\t{t}\n")
    c = collections.Counter(o[0] for o in out)
    print(len(out), "kenh;", dict(c))


def video(lo: str, ra: str, moi: int, max_dur: int = 10800) -> None:
    chs = [l.split("\t")[0].strip() for l in open(lo, encoding="utf-8") if l.strip() and not l.startswith("#")]
    rows = nguon()
    kv = os.path.join(OUT, "meta", "kenh_video.jsonl")
    if os.path.exists(kv):
        rows += [json.loads(l) for l in open(kv, encoding="utf-8")]
    gp = os.path.join(OUT, "meta", "giay_phep.jsonl")
    da = {json.loads(l)["id"] for l in open(gp, encoding="utf-8")} if os.path.exists(gp) else set()   # bo video da qua cong (da xu ly)
    by = collections.defaultdict(dict)
    tieu = {r["id"]: r.get("title") or "" for r in rows if r.get("id")}
    for r in rows:
        if r.get("id") and r["id"] not in da and 330 <= (r.get("duration") or 0) <= max_dur:
            by[r["channel_id"]][r["id"]] = r["duration"]
    n = 0
    with open(ra, "w", encoding="utf-8") as f:
        for ch in chs:
            vs = sorted(by[ch], key=lambda i: (not HT.search(tieu.get(i, "")), not 600 <= by[ch][i] <= 1800, not 600 <= by[ch][i] <= 3600, -by[ch][i]))[:moi]   # 16/11: uu tien tieu de hoi thoai, roi 10-30 phut
            for i in vs:
                f.write(f"{i}\t{ch}\n")
            n += len(vs)
    print(n, "video tu", len(chs), "kenh ->", ra)


# ---- 16/11: chon kenh theo LUAT (thay cho doc tay 3 467 kenh), moi kenh bi loai co ly do ----
VI_DAU = re.compile(r"[ăâđêôơưàảãáạằẳẵắặầẩẫấậèẻẽéẹềểễếệìỉĩíịòỏõóọồổỗốộờởỡớợùủũúụừửữứựỳỷỹýỵ]", re.I)
BO_TEN = [("nghi_giong_may_ke_chuyen", r"audio|truyện|sách nói|podcast sách|kể chuyện đêm|tâm sự thầm kín|tiềm thức|động lực|nhân quả|"
           r"tử vi|phong thủy|thiền|tâm linh|bài học cuộc sống|góc suy ngẫm|radio|đọc báo|tin nhanh|tóm tắt|review phim|"
           r"audiobook|story|storytelling|motivation|narrat|affirmation"),
          ("truyen_hinh_bao_chi_to_chuc_lon", r"\bvitv|\bvtc|\bvov|\bhtv|\bvtv|\bthvl|đài |báo |tạp chí|chuyên trang|truyền thông|media|"
           r"tập đoàn|bệnh viện|đại học|university|học viện|ubnd|ủy ban|bộ |sở |chính phủ|quốc hội|hội đồng|institute|foundation|official"),
          ("nhac_ca_hat", r"nhạc|karaoke|cải lương|vọng cổ|chèo|đờn ca|bolero|hát |music|song|cover|dj|remix|beat"),
          ("hoc_ngoai_ngu_tron_tieng", r"tiếng anh|tiếng trung|tiếng nhật|tiếng hàn|ielts|toeic|toefl|sensei|english|hsk|jlpt|\bn[1-5]\b"),
          ("ton_giao_tam_linh", r"tu viện|đạo tràng|oai nghi|chánh hạnh|sư phụ|đức thầy|thích |pháp |kinh |giáo lý|đạo tâm|phật|chùa|"
           r"thánh|chúa|tín ngưỡng|đồng|lên đồng|hầu|bói|vaknin|exorcist|rosary|dhamma|bhikkhu"),
          ("tre_em_hoc_sinh", r"bé |con |thiếu nhi|học sinh|lớp \d|mầm non|kids|baby")]


def chon_luat(n_ht_min: int = 1, hau_to: str = "") -> None:
    rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(OUT, "meta", "kenh_ung_vien.tsv"), encoding="utf-8")][1:]
    lay, bo = [], []
    for why, nht, ch, name, nv, gio, td in rows:
        if why:
            continue
        txt = f"{name} {td}".lower()
        lydo = [k for k, p in BO_TEN if re.search(p, txt, re.I)]
        if LANG == "vi" and not (VI_DAU.search(name) or len(VI_DAU.findall(td)) >= 8):
            lydo.append("khong_phai_tieng_viet")
        if LANG == "en" and len(VI_DAU.findall(f"{name} {td}")) >= 3:
            lydo.append("khong_phai_tieng_anh")
        if int(nht) < n_ht_min:
            lydo.append("tieu_de_khong_hoi_thoai")
        (bo if lydo else lay).append((ch, name, nht, ";".join(lydo) or f"tieu de hoi thoai {nht}/{nv} video; qua luat ten kenh"))
    ra = os.path.join(OUT, "chon")
    os.makedirs(ra, exist_ok=True)
    with open(os.path.join(ra, f"kenh_luat{hau_to}.tsv"), "w", encoding="utf-8") as f:
        f.write("# channel_id\tkenh\tn_hoi_thoai\tly_do_chon (chon theo luat chon.chon_luat 16/11)\n")
        for ch, name, nht, ly in lay:
            f.write(f"{ch}\t{name}\t{nht}\t{ly}\n")
    with open(os.path.join(ra, f"kenh_luat{hau_to}_bo.tsv"), "w", encoding="utf-8") as f:
        for ch, name, nht, ly in bo:
            f.write(f"{ch}\t{name}\t{nht}\t{ly}\n")
    print(len(lay), "kenh chon,", len(bo), "kenh bo (ly do trong chon/kenh_luat_bo.tsv)")


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["--luat"]:
        chon_luat()
    elif sys.argv[1:2] == ["--luat0"]:                                     # 16/11 dot 3: nhan ca kenh tieu de khong hoi thoai
        chon_luat(0, "0")
    elif sys.argv[1:2] == ["--video"]:
        a = sys.argv
        video(a[2], a[3], int(a[a.index("--moi-kenh") + 1]) if "--moi-kenh" in a else 4, int(a[a.index("--max-dur") + 1]) if "--max-dur" in a else 10800)
    else:
        main()
