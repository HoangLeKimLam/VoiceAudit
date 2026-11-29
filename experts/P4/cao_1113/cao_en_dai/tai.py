# -*- coding: utf-8 -*-
"""cao_en_dai buoc 2: tai CHI am thanh cua ung vien -> raw/ (giu nguyen codec goc, khong ma hoa lai) -> wav_full/ 16 kHz mono PCM16.
FOSDEM: ffmpeg doc thang URL video, chep luong am thanh (-vn -c:a copy) TOI DA --phut phut dau (chi can 1 khuc <= 10 phut sau phan gioi thieu).
CCC: tep audio/opus (hoac mp3) cua chinh bai, ngon ngu eng.  Mot tien trinh nang (ffmpeg -threads 1), chay tuan tu.
  taskset -c 33-39 nice -n 10 .venv/bin/python -X utf8 -B -m experts.P4.cao_1113.cao_en_dai.tai --n 80 --ung-vien ung_vien.jsonl
-> meta/tai.jsonl (moi dong 1 tep da tai: key, raw, wav_full, codec, bitrate, dur) ; loi ghi meta/tai_loi.tsv (khong xoa gi)."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.parse
import urllib.request

from experts.P4.cao_1113.cao_en_dai.kham_pha import BASE, OUT, UA, get

D = os.path.join(BASE, "data", "scrape", "cao_en_dai")


def probe(p: str) -> dict:
    r = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", p], capture_output=True, text=True).stdout or "{}")
    s = next((x for x in r.get("streams", []) if x.get("codec_type") == "audio"), {})
    br = s.get("bit_rate") or r.get("format", {}).get("bit_rate")
    return {"codec": s.get("codec_name"), "sr_goc": int(s.get("sample_rate") or 0), "ch_goc": s.get("channels"),
            "bitrate": round(int(br) / 1000, 1) if br else None, "dur_raw": float(r.get("format", {}).get("duration") or 0)}


def ffmpeg(args: list[str]) -> None:
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-threads", "1", *args], check=True, timeout=3600)


def tai_mot(c: dict, phut: int) -> dict:
    name = c["key"].replace(":", "_").replace("/", "_")
    if c["source"] == "fosdem":
        raw = os.path.join(D, "raw", "fosdem", name + ".mka")
        os.makedirs(os.path.dirname(raw), exist_ok=True)
        if not os.path.exists(raw):
            u = subprocess.run(["curl", "-s", "-L", "-r", "0-0", "-o", "/dev/null", "-m", "60", "-w", "%{url_effective}", urllib.parse.quote(c["media"], safe=":/")],
                               capture_output=True, text=True).stdout.strip()   # video.fosdem.org chuyen huong toi mirror voi Location chua dau cach -> ffmpeg 400
            ffmpeg(["-i", u, "-t", str(phut * 60), "-vn", "-c:a", "copy", raw + ".part.mka"])
            os.replace(raw + ".part.mka", raw)
        url = c["media"]
    elif c["source"] == "yt":   # chi luong audio goc (bestaudio, khong ma hoa lai); can yt-dlp 2026 tren PYTHONPATH + node tren PATH
        vid = c["key"].split(":", 1)[1]
        d = os.path.join(D, "raw", "yt", c["channel_id"])
        os.makedirs(d, exist_ok=True)
        got = [f for f in os.listdir(d) if f.startswith(vid + ".") and not f.endswith(".part")]
        if not got:
            subprocess.run([sys.executable, "-m", "yt_dlp", "--js-runtimes", "node", "--no-warnings", "-q", "-f", "bestaudio[ext=webm]/bestaudio",
                            "--limit-rate", "4M", "-o", os.path.join(d, "%(id)s.%(format_id)s.%(ext)s"), c["media"]], check=True, timeout=3600)
            got = [f for f in os.listdir(d) if f.startswith(vid + ".") and not f.endswith(".part")]
        raw, url = os.path.join(d, got[0]), c["media"]
    else:
        ev = json.loads(get(c["api"]))
        recs = [r for r in ev["recordings"] if r["mime_type"] in ("audio/opus", "audio/mpeg") and (r.get("language") or "").startswith("eng")]
        if not recs:
            raise RuntimeError("khong co ban audio eng")
        r = sorted(recs, key=lambda r: r["mime_type"] != "audio/opus")[0]
        url = r["recording_url"]
        raw = os.path.join(D, "raw", "ccc", name + os.path.splitext(url)[1])
        os.makedirs(os.path.dirname(raw), exist_ok=True)
        if not os.path.exists(raw):
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as f, open(raw + ".part", "wb") as o:
                while b := f.read(1 << 20):
                    o.write(b)
            os.replace(raw + ".part", raw)
    wav = os.path.join(D, "wav_full", name + ".wav")
    os.makedirs(os.path.dirname(wav), exist_ok=True)
    ffmpeg(["-i", raw, "-t", str(phut * 60), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", wav])
    return {"key": c["key"], "name": name, "raw": os.path.relpath(raw, BASE), "wav_full": os.path.relpath(wav, BASE), "media_url": url, **probe(raw)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ung-vien", default="ung_vien.jsonl")
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--phut", type=int, default=14)
    ap.add_argument("--chon", default="", help="tep danh sach key (moi dong 1) — chi tai cac key nay, theo thu tu")
    a = ap.parse_args()
    cands = [json.loads(l) for l in open(os.path.join(OUT, a.ung_vien), encoding="utf-8")]
    if a.chon:   # danh sach chon co the tron nhieu tep ung vien
        cands = [json.loads(l) for f in sorted(os.listdir(OUT)) if f.startswith("ung_vien") and f.endswith(".jsonl")
                 for l in open(os.path.join(OUT, f), encoding="utf-8")]
        by = {c["key"]: c for c in cands}
        cands = [by[k.strip()] for k in open(a.chon, encoding="utf-8") if k.strip() in by]
    log = os.path.join(OUT, "tai.jsonl")
    done = {json.loads(l)["key"] for l in open(log, encoding="utf-8")} if os.path.exists(log) else set()
    n = 0
    for c in cands:
        if n >= a.n:
            break
        if c["key"] in done:
            continue
        try:
            r = tai_mot(c, a.phut)
        except Exception as e:   # ghi lai, khong xoa phan da tai
            open(os.path.join(OUT, "tai_loi.tsv"), "a", encoding="utf-8").write(f"{c['key']}\t{type(e).__name__}: {str(e)[:200]}\n")
            continue
        r["fetched_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        open(log, "a", encoding="utf-8").write(json.dumps(r, ensure_ascii=False) + "\n")
        n += 1
        print(n, c["key"], r["codec"], r["bitrate"], round(r["dur_raw"]), flush=True)


if __name__ == "__main__":
    main()
