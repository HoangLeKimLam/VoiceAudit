# -*- coding: utf-8 -*-
"""cao_vi_dai buoc 2: gom ket qua tim CC (meta/search.jsonl cua minh + data/scrape/meta/search.jsonl cua nhom 17/10) theo kenh,
bo kenh cam / tap khoa crc32 / da dung o hosts_long_vi_p4(hoc) / tu khoa loai tru, in bang de CHON TAY (khong nghe, theo ten + tieu de).
Ra meta/kenh_ung_vien.tsv.  .venv/bin/python -X utf8 -B experts/P4/cao_1113/cao_vi_dai/chon.py
  --video <kenh_lo.tsv> <ra.txt> [--moi-kenh 4]: id video cua cac kenh da chon tay (tu ket qua tim + meta/kenh_video.jsonl),
  330 s - 3 h, uu tien 10-30 phut roi 10-60 phut, toi da --moi-kenh video / kenh -> tep id cho giay_phep.py"""
import collections, json, os

from chung import BASE, OUT, kenh_cam, kenh_da_dung, khoa_crc
from giay_phep import LOAI


def main():
    cam, dung = kenh_cam(), kenh_da_dung()
    rows = []
    for p in (os.path.join(OUT, "meta", "search.jsonl"), os.path.join(BASE, "data", "scrape", "meta", "search.jsonl"),
              os.path.join(OUT, "meta", "search_khongcc.jsonl")):
        if os.path.exists(p):
            rows += [dict(json.loads(l), _kcc=p.endswith("khongcc.jsonl")) for l in open(p, encoding="utf-8")]
    by = collections.defaultdict(dict)
    for r in rows:
        if r.get("channel_id") and (r.get("duration") or 0) >= 330:
            by[r["channel_id"]][r["id"]] = r
    out = []
    for ch, vids in by.items():
        p = f"yt:{ch}"
        name = next(iter(vids.values())).get("channel") or ""
        why = "cam" if p in cam else "crc" if khoa_crc(p) else "da_dung" if p in dung else ""
        nloai = sum(bool(LOAI.search(f"{name} {v.get('title') or ''}")) for v in vids.values())
        if nloai * 2 >= len(vids):
            why = why or "tu_khoa"
        why = why or ("" if any(not v["_kcc"] for v in vids.values()) else "khongcc")
        out.append((why, -len(vids), ch, name, len(vids), sum(v["duration"] for v in vids.values()) / 3600,
                    " | ".join((v.get("title") or "")[:50] for v in list(vids.values())[:4])))
    out.sort()
    with open(os.path.join(OUT, "meta", "kenh_ung_vien.tsv"), "w", encoding="utf-8") as f:
        f.write("loai\tchannel_id\tkenh\tn_video_330s\tgio\tvi_du_tieu_de\n")
        for why, _, ch, name, n, h, t in out:
            f.write(f"{why}\t{ch}\t{name}\t{n}\t{h:.1f}\t{t}\n")
    c = collections.Counter(o[0] for o in out)
    print(len(out), "kenh;", dict(c))


def video(lo: str, ra: str, moi: int, max_dur: int = 10800) -> None:
    chs = [l.split("\t")[0].strip() for l in open(lo, encoding="utf-8") if l.strip() and not l.startswith("#")]
    rows = []
    for p in (os.path.join(OUT, "meta", "search.jsonl"), os.path.join(BASE, "data", "scrape", "meta", "search.jsonl"),
              os.path.join(OUT, "meta", "search_khongcc.jsonl"), os.path.join(OUT, "meta", "kenh_video.jsonl")):
        if os.path.exists(p):
            rows += [json.loads(l) for l in open(p, encoding="utf-8")]
    gp = os.path.join(OUT, "meta", "giay_phep.jsonl")
    da = {json.loads(l)["id"] for l in open(gp, encoding="utf-8")} if os.path.exists(gp) else set()   # bo video da qua cong (da xu ly)
    by = collections.defaultdict(dict)
    for r in rows:
        if r.get("id") and r["id"] not in da and 330 <= (r.get("duration") or 0) <= max_dur:
            by[r["channel_id"]][r["id"]] = r["duration"]
    n = 0
    with open(ra, "w", encoding="utf-8") as f:
        for ch in chs:
            vs = sorted(by[ch], key=lambda i: (not 600 <= by[ch][i] <= 1800, not 600 <= by[ch][i] <= 3600, -by[ch][i]))[:moi]   # uu tien 10-30 phut (tai nhanh)
            for i in vs:
                f.write(f"{i}\t{ch}\n")
            n += len(vs)
    print(n, "video tu", len(chs), "kenh ->", ra)


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["--video"]:
        a = sys.argv
        video(a[2], a[3], int(a[a.index("--moi-kenh") + 1]) if "--moi-kenh" in a else 4, int(a[a.index("--max-dur") + 1]) if "--max-dur" in a else 10800)
    else:
        main()
