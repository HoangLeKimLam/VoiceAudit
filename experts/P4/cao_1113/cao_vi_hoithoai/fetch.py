# -*- coding: utf-8 -*-
"""cao_vi_hoithoai buoc 3: tai CHI AUDIO (bestaudio goc, khong cookie) cho video trong meta/chon.tsv (da qua cong giay phep + duyet tay),
roi doi 16 kHz mono PCM16 -> wav/<id>.wav (ffmpeg -threads 1). Mot tien trinh, tuan tu. Ghi meta/fetched.jsonl.
  python -X utf8 -B experts/P4/cao_1113/cao_vi_hoithoai/fetch.py [--max-min 40]   (chi giu <= max-min phut dau cua wav)"""
import argparse
import csv
import glob
import json
import os
import subprocess
import time

R = "/data/work/longvnm/local/VoiceAudit_longvnm"
S = f"{R}/data/scrape/cao_vi_hoithoai"
YTDLP = f"{R}/experts/P4/cao_1113/cao_vi_hoithoai/ytdlp.sh"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-min", type=float, default=40.0)
    a = ap.parse_args()
    done = {json.loads(l)["id"] for l in open(f"{S}/meta/fetched.jsonl", encoding="utf-8")} if os.path.exists(f"{S}/meta/fetched.jsonl") else set()
    rows = [r for r in csv.DictReader(open(f"{S}/meta/chon.tsv", encoding="utf-8"), delimiter="\t") if r["id"] not in done]
    print(len(rows), "video can tai", flush=True)
    for r in rows:
        vid = r["id"]
        t0 = time.time()
        p = subprocess.run([YTDLP, "-f", "bestaudio[ext=webm]/bestaudio", "--no-playlist", "--no-warnings", "--limit-rate", "4M",
                            "--sleep-requests", "1", "-o", f"{S}/raw/%(id)s.%(ext)s", f"https://www.youtube.com/watch?v={vid}"],
                           capture_output=True, text=True, timeout=3600)
        raw = [f for f in glob.glob(f"{S}/raw/{vid}.*") if not f.endswith((".part", ".ytdl"))]
        rec = {"id": vid, "channel_id": r["channel_id"], "ok": False, "ngay_cao": time.strftime("%Y-%m-%d")}
        if raw:
            wav = f"{S}/wav/{vid}.wav"
            q = subprocess.run(["taskset", "-c", "33-39", "nice", "-n", "10", "ffmpeg", "-v", "error", "-threads", "1", "-y", "-i", raw[0],
                                "-t", str(a.max_min * 60), "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", wav], capture_output=True, text=True)
            rec.update(ok=q.returncode == 0, raw=os.path.relpath(raw[0], R), wav=os.path.relpath(wav, R), err=q.stderr[-300:] or None)
        else:
            rec["err"] = (p.stderr or "")[-300:]
        rec["s"] = round(time.time() - t0, 1)
        with open(f"{S}/meta/fetched.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(vid, rec["ok"], rec["s"], flush=True)
        if "Sign in to confirm" in (p.stderr or ""):
            print("BI CHAN (bot check) -> dung", flush=True)
            break


if __name__ == "__main__":
    main()
