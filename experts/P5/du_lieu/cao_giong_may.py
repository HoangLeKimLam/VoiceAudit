# -*- coding: utf-8 -*-
"""P5 · CAO GIONG MAY NGOAI DOI (YouTube, CHI giay phep Creative Commons) — tap CHAM cong cu thuong mai / chua thay
(ElevenLabs, Google, Azure, TikTok / CapCut, FPT.AI, Vbee, Viettel AI, Zalo AI, NotebookLM...) + case mo hinh hay sai.
Luat (lanes/CHUNG.md §2.8): chi CC BY / BY-SA / CC0; YouTube chi KENH KHONG CHUYEN (o day: <= MAX_SUBS nguoi theo doi);
khong ton giao, khong tre em / truong pho thong; khong nhai giong nguoi cao duoc (bo nay KHONG dung lam giong mau);
du lieu noi bo. Ban cao chi la «giong may co kha nang»: kenh phai qua NGHE KIEM (bo_nghe) moi vao manifest.
Buoc:
  tim   : yt-dlp tim theo truy van (loc CC sp=EgIwAQ==) -> _work/tim.jsonl
  meta  : yt-dlp -j tung video -> loc giay phep / do dai / kenh / chu de / dau hieu giong AI -> _work/ung_vien.jsonl
  tai   : tai am thanh, doi 16 kHz mono, cat <= N_CLIP doan CLIP_S s (bo IGNORE_HEAD_S dau) -> raw/<lang>/<kenh>/
  Thu muc du lieu tai ve: data/scrape_p5/ (du lieu khong tin cay; khong chay ma nao trong do).
  .venv/bin/python experts/P5/du_lieu/cao_giong_may.py tim|meta|tai [--lang vi|en]"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
OUT = os.path.join(BASE, "data", "scrape_p5")
W = os.path.join(OUT, "_work")
YT = os.environ.get("YTDLP", os.path.join(os.path.dirname(BASE), "va_gen", "venv_ytdlp", "bin", "yt-dlp"))
CC = "EgIwAQ%253D%253D"                     # bo loc Creative Commons cua trang tim YouTube
MAX_SUBS = 100_000
DUR = (30, 40 * 60)
N_CLIP, CLIP_S, IGNORE_HEAD_S = 3, 30.0, 15.0
PER_CHANNEL = 3
SUF = {"may": "", "hoithoai": "_hoithoai"}

Q = {"vi": ["đọc truyện giọng AI", "review truyện giọng đọc AI", "tóm tắt phim giọng AI", "tin tức giọng đọc AI",
            "giọng đọc FPT.AI", "giọng đọc Vbee", "giọng đọc Zalo AI", "Viettel AI giọng đọc", "giọng chị Google đọc truyện",
            "CapCut giọng đọc truyện", "text to speech tiếng Việt", "giọng AI kể chuyện", "sách nói giọng AI",
            "podcast giọng AI tiếng Việt", "ElevenLabs tiếng Việt đọc", "truyện audio giọng máy", "giọng đọc AI review phim",
            "lồng tiếng AI tiếng Việt", "kể chuyện lịch sử giọng AI", "đọc báo giọng AI"],
     "en": ["AI narrated story", "AI voice story narration", "text to speech story", "ElevenLabs narration",
            "AI voiceover documentary", "TikTok text to speech story", "AI generated podcast", "NotebookLM podcast",
            "AI audiobook chapter", "Google text to speech reading", "AI narrator history", "AI voice reddit story",
            "AI voice news summary", "synthetic voice narration", "AI voice explainer video", "Microsoft TTS voice reading",
            "AI voice horror story", "AI read aloud article", "AI voice motivational speech", "AI voice book summary"]}
# 29/11: kieu 'hoithoai' = HOI THOAI THAT dai, nhieu nguoi (mau am / tap cham vu oan; KHONG lam giong mau)
Q_HT = {"vi": ["podcast tiếng Việt trò chuyện", "talkshow trò chuyện cùng khách mời", "phỏng vấn trò chuyện", "vlog nói chuyện cùng bạn",
               "tọa đàm chia sẻ kinh nghiệm", "trò chuyện cuối tuần podcast", "bàn tròn thảo luận", "livestream giao lưu trò chuyện",
               "chia sẻ câu chuyện khởi nghiệp phỏng vấn", "podcast hai người nói chuyện", "hội thảo hỏi đáp", "phỏng vấn đường phố"],
        "en": ["podcast conversation two hosts", "interview conversation podcast", "panel discussion recording", "round table discussion",
               "casual conversation vlog", "Q&A session recording", "community meeting recording", "street interview"]}
DUR_HT = (5 * 60, 90 * 60)
AI_HINT = re.compile(r"\b(ai|a\.i\.|tts|text[ -]?to[ -]?speech|eleven ?labs|fpt\.?ai|vbee|viettel ?ai|zalo ?ai|capcut|tiktok voice|"
                     r"notebooklm|azure|polly|speechify|murf|play\.ht|synthes|giọng (đọc )?(ai|máy)|giọng ai|lồng tiếng ai|"
                     r"chị google|google (tts|dịch|translate)|voice ?over ai|ai voice|ai narrat|generated voice)\b", re.I)
ENGINE = [("elevenlabs", r"eleven ?labs"), ("fpt_ai", r"fpt\.?ai"), ("vbee", r"vbee"), ("viettel_ai", r"viettel ?ai"),
          ("zalo_ai", r"zalo ?ai"), ("capcut_tiktok", r"capcut|tiktok"), ("notebooklm", r"notebooklm"),
          ("google_tts", r"chị google|google (tts|translate|dịch)|google text"), ("azure_tts", r"azure|microsoft tts"),
          ("polly", r"polly"), ("speechify", r"speechify"), ("murf", r"murf"), ("playht", r"play\.ht")]
BAN = re.compile(r"(phật|chúa|kinh thánh|thánh kinh|cầu nguyện|tụng kinh|thiền sư|giáo hội|đạo phật|công giáo|"
                 r"thiếu nhi|mầm non|trẻ em|học sinh|tiểu học|bé học|cho bé|"
                 r"bible|church|prayer|sermon|gospel|quran|islam|buddh|kids|children|nursery|preschool|for toddlers)", re.I)


def yt(args: list[str], timeout: int = 300) -> str:
    r = subprocess.run([YT, "--no-warnings", "--sleep-requests", "1", *args], capture_output=True, text=True, timeout=timeout)
    return r.stdout


def jl_read(p: str) -> list[dict]:
    return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []


def jl_write(p: str, rows: list[dict]) -> None:
    with open(p, "w", encoding="utf-8") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")


def tim(lang: str, n: int, kieu: str = "may") -> None:
    from urllib.parse import quote_plus
    p = os.path.join(W, f"tim{SUF[kieu]}_{lang}.jsonl")
    seen = {r["id"] for r in jl_read(p)}
    rows = jl_read(p)
    for q in (Q if kieu == "may" else Q_HT)[lang]:
        url = f"https://www.youtube.com/results?search_query={quote_plus(q)}&sp={CC}"
        out = yt(["--flat-playlist", "--playlist-end", str(n), "--print", "%(id)s\t%(channel_id)s\t%(duration)s\t%(title)s", url])
        k = 0
        for l in out.splitlines():
            vid, ch, du, ti = (l.split("\t") + ["", "", ""])[:4]
            if vid and vid not in seen:
                seen.add(vid); k += 1
                rows.append({"id": vid, "channel_id": ch, "duration": float(du) if du not in ("", "NA") else None, "title": ti,
                             "query": q, "lang": lang})
        print(f"  {q!r}: +{k}", flush=True)
    jl_write(p, rows)
    print(f"{lang}: {len(rows)} video trong tim{SUF[kieu]}_{lang}.jsonl")


def meta(lang: str, kieu: str = "may") -> None:
    rows = jl_read(os.path.join(W, f"tim{SUF[kieu]}_{lang}.jsonl"))
    pm = os.path.join(W, f"meta{SUF[kieu]}_{lang}.jsonl")
    dur_ok = DUR if kieu == "may" else DUR_HT
    done = {r["id"]: r for r in jl_read(pm)}
    for k, r in enumerate(rows):
        if r["id"] in done or (r.get("duration") and not dur_ok[0] <= r["duration"] <= dur_ok[1]):
            continue
        try:
            j = json.loads(yt(["-j", "--skip-download", f"https://www.youtube.com/watch?v={r['id']}"], timeout=120) or "{}")
        except Exception as e:  # noqa: BLE001
            j = {"_err": repr(e)[:200]}
        done[r["id"]] = {"id": r["id"], "query": r["query"], "lang": lang, "title": j.get("title", r["title"]),
                         "channel_id": j.get("channel_id", r["channel_id"]), "channel": j.get("channel"),
                         "subs": j.get("channel_follower_count"), "license": j.get("license"), "duration": j.get("duration"),
                         "language": j.get("language"), "tags": (j.get("tags") or [])[:30],
                         "description": (j.get("description") or "")[:3000], "upload_date": j.get("upload_date"),
                         "categories": j.get("categories"), "err": j.get("_err")}
        if (k + 1) % 25 == 0:
            jl_write(pm, list(done.values())); print(f"  meta {k + 1}/{len(rows)}", flush=True)
    jl_write(pm, list(done.values()))
    cand, why = [], {}
    per_ch = {}
    for r in sorted(done.values(), key=lambda x: x["id"]):
        txt = " ".join([r["title"] or "", r["description"] or "", " ".join(r["tags"])])
        lic = (r.get("license") or "").lower()
        reason = None
        if "creative commons" not in lic:
            reason = "giay_phep"
        elif not r.get("duration") or not dur_ok[0] <= r["duration"] <= dur_ok[1]:
            reason = "do_dai"
        elif r.get("subs") is None or r["subs"] > MAX_SUBS:
            reason = "kenh_lon_hoac_khong_ro"
        elif BAN.search(txt):
            reason = "chu_de_cam"
        elif kieu == "may" and not AI_HINT.search(txt):
            reason = "khong_ghi_giong_ai"
        elif kieu != "may" and AI_HINT.search(txt):
            reason = "co_dau_hieu_ai"
        elif per_ch.get(r["channel_id"], 0) >= PER_CHANNEL:
            reason = "du_moi_kenh"
        why[reason] = why.get(reason, 0) + 1
        if reason:
            continue
        per_ch[r["channel_id"]] = per_ch.get(r["channel_id"], 0) + 1
        eng = [e for e, pat in ENGINE if re.search(pat, txt, re.I)]
        cand.append({**{k: r[k] for k in ("id", "lang", "title", "channel_id", "channel", "subs", "license", "duration", "query")},
                     "engine_hint": eng, "ai_evidence": (AI_HINT.search(txt).group(0) if AI_HINT.search(txt) else "")})
    jl_write(os.path.join(W, f"ung_vien{SUF[kieu]}_{lang}.jsonl"), cand)
    print(f"{lang}: {len(done)} co meta · loai {why} · ung vien {len(cand)} video / {len(per_ch)} kenh")


def tai(lang: str, kieu: str = "may") -> None:
    import numpy as np
    import soundfile as sf
    cand = jl_read(os.path.join(W, f"ung_vien{SUF[kieu]}_{lang}.jsonl"))
    clip_s = CLIP_S if kieu == "may" else 180.0          # hoi thoai: doan 3 phut (tep dai, nhieu luot)
    for k, c in enumerate(cand):
        d = os.path.join(OUT, "raw" + SUF[kieu], lang, c["channel_id"])
        os.makedirs(d, exist_ok=True)
        full = os.path.join(d, c["id"] + ".full.wav")
        if not os.path.exists(full):
            tmp = os.path.join(d, c["id"] + ".dl")
            yt(["-f", "bestaudio", "-o", tmp, "--no-playlist", f"https://www.youtube.com/watch?v={c['id']}"], timeout=900)
            src = next((os.path.join(d, f) for f in os.listdir(d) if f.startswith(c["id"] + ".dl")), None)
            if not src:
                print("  loi tai", c["id"]); continue
            subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", src, "-ac", "1", "-ar", "16000",
                            "-c:a", "pcm_s16le", full], check=False)
            os.remove(src)
        if not os.path.exists(full):
            continue
        y, sr = sf.read(full, dtype="int16")
        dur = len(y) / sr
        usable = dur - IGNORE_HEAD_S - 5
        n = int(min(N_CLIP, max(0, usable // clip_s)))
        starts = [IGNORE_HEAD_S + (usable - clip_s) * (i + 0.5) / n for i in range(n)] if n else []
        for i, s in enumerate(starts):
            sf.write(os.path.join(d, f"{c['id']}_c{i}.wav"), y[int(s * sr):int((s + clip_s) * sr)], sr, subtype="PCM_16")
        c["clips"] = [{"file": os.path.relpath(os.path.join(d, f"{c['id']}_c{i}.wav"), OUT), "start": round(s, 2)}
                      for i, s in enumerate(starts)]
        c["full_sec"] = round(dur, 1)
        if (k + 1) % 10 == 0:
            print(f"  tai {k + 1}/{len(cand)}", flush=True)
        time.sleep(1)
    jl_write(os.path.join(W, f"ung_vien{SUF[kieu]}_{lang}.jsonl"), cand)
    print(f"{lang}: {sum(len(c.get('clips', [])) for c in cand)} doan tu {sum(bool(c.get('clips')) for c in cand)} video")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("buoc", choices=["tim", "meta", "tai"])
    ap.add_argument("--lang", choices=["vi", "en"], required=True)
    ap.add_argument("--n", type=int, default=40, help="so ket qua moi truy van")
    ap.add_argument("--kieu", choices=["may", "hoithoai"], default="may")
    a = ap.parse_args()
    os.makedirs(W, exist_ok=True)
    {"tim": lambda: tim(a.lang, a.n, a.kieu), "meta": lambda: meta(a.lang, a.kieu), "tai": lambda: tai(a.lang, a.kieu)}[a.buoc]()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
