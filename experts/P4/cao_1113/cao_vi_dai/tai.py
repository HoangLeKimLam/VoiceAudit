# -*- coding: utf-8 -*-
"""cao_vi_dai buoc 3b: tai CHI AM THANH (yt-dlp -x, giu codec goc, Opus 251 neu co), khong cookie, gioi han 6 MB/s (13/11 toi: 2 -> 6 MB/s vi video dai lam cham).
(Da thu --download-sections de chi tai 25 phut dau: YouTube gioi han toc do ~ thoi gian thuc qua ffmpeg -> bo; thay vao do
 chi chon video <= 60 phut o chon.py --max-dur.)
Chi video gate_ok trong meta/giay_phep.jsonl VA co ten trong tep chon (moi dong 'id'). Ra raw/<channel_id>/<id>.<ext>.
  .venv/bin/python -X utf8 -B experts/P4/cao_1113/cao_vi_dai/tai.py <tep_id>"""
import glob, json, os, sys

from chung import OUT, ytdlp


def main():
    want = [l.split("\t")[0].strip() for l in open(sys.argv[1], encoding="utf-8") if l.strip() and not l.startswith("#")]
    gate = {}
    for l in open(os.path.join(OUT, "meta", "giay_phep.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        gate[r["id"]] = r
    for i in want:
        g = gate.get(i)
        if not g or not g["gate_ok"]:
            print(i, "KHONG qua cong, bo", flush=True)
            continue
        if [p for p in glob.glob(os.path.join(OUT, "raw", g["channel_id"], i + ".*")) if not p.endswith(".part")]:
            continue
        r = ytdlp(["-x", "-f", "251/bestaudio", "--limit-rate", "6M", "--no-playlist", "-o",
                   os.path.join(OUT, "raw", g["channel_id"], "%(id)s.%(ext)s"), f"https://www.youtube.com/watch?v={i}"], timeout=3600)
        print(i, "ok" if r.returncode == 0 else "LOI " + r.stderr[-200:], flush=True)


if __name__ == "__main__":
    main()
