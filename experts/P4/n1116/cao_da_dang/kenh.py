# -*- coding: utf-8 -*-
"""cao_vi_dai buoc 2b: liet ke video cua kenh da chon tay (tab videos + streams, metadata phang), giu video >= 330 s.
Vao: tep tsv 'channel_id<TAB>ly do chon'. Ra meta/kenh_video.jsonl (them; bo qua kenh da liet ke).
  .venv/bin/python -X utf8 -B experts/P4/cao_1113/cao_vi_dai/kenh.py <kenh_chon.tsv> [--max 40]"""
import datetime, json, os, sys

from chung import OUT, ytdlp


def main():
    mx = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else 40
    chs = [l.split("\t")[0].strip() for l in open(sys.argv[1], encoding="utf-8") if l.strip() and not l.startswith("#")]
    out = os.path.join(OUT, "meta", "kenh_video.jsonl")
    done = {json.loads(l)["channel_id"] for l in open(out, encoding="utf-8")} if os.path.exists(out) else set()
    for ch in chs:
        if ch in done:
            continue
        rows = []
        for tab in ("videos", "streams"):
            r = ytdlp(["--flat-playlist", "-J", "--playlist-end", "300", f"https://www.youtube.com/channel/{ch}/{tab}"])
            if r.returncode == 0:
                rows += [dict(e, tab=tab) for e in json.loads(r.stdout).get("entries") or [] if (e.get("duration") or 0) >= 330]
        rows.sort(key=lambda e: -(e.get("duration") or 0))
        now = datetime.datetime.now().isoformat(timespec="seconds")
        with open(out, "a", encoding="utf-8") as f:
            for e in rows[:mx]:
                f.write(json.dumps({"channel_id": ch, "id": e["id"], "duration": e.get("duration"), "title": e.get("title"), "tab": e["tab"],
                                    "retrieved_at": now}, ensure_ascii=False) + "\n")
            if not rows:
                f.write(json.dumps({"channel_id": ch, "id": None, "retrieved_at": now}) + "\n")
        print(ch, len(rows), "video >= 330 s", flush=True)


if __name__ == "__main__":
    main()
