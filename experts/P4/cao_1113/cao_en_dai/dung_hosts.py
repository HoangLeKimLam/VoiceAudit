# -*- coding: utf-8 -*-
"""cao_en_dai buoc 5: gop ung_vien + tai + khuc + asr -> data/scrape/cao_en_dai/hosts.jsonl (cung dinh dang hosts_long_*).
Cong cuoi: LID P(en) >= 0,9; mat do tu >= 1,2 tu / s (khuc nhieu nhac / im lang bi loai); ty le tu CTC co trong loi whisper >= 0,5; thieu ASR -> cho dot sau (khong loai).
Viet lai hosts.jsonl tu dau moi lan (du lieu nguon chi them dong) ; loai moi -> loai.tsv.
  .venv/bin/python -X utf8 -B -m experts.P4.cao_1113.cao_en_dai.dung_hosts"""
from __future__ import annotations

import json
import os
import re

from experts.P4.cao_1113.cao_en_dai.kham_pha import BASE, OUT

D = os.path.join(BASE, "data", "scrape", "cao_en_dai")


def rd(p: str) -> list[dict]:
    p = os.path.join(OUT, p)
    return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []


def main() -> None:
    cand = {c["key"]: c for f in sorted(os.listdir(OUT)) if f.startswith("ung_vien") for c in rd(f)}
    tai = {t["key"]: t for t in rd("tai.jsonl")}
    asr = {a["file"]: a for f in sorted(os.listdir(OUT)) if f.startswith("asr") and f.endswith(".jsonl") for a in rd(f)}
    loai_p = os.path.join(D, "loai.tsv")
    da_loai = {l.split("\t")[0] for l in open(loai_p, encoding="utf-8")} if os.path.exists(loai_p) else set()
    hosts, moi_loai = [], []
    for k in rd("khuc.jsonl"):
        c, t, a = cand[k["key"]], tai[k["key"]], asr.get(k["file"])
        if a is None or (k["key"] in da_loai and not k.get("cong_on")):
            continue
        wps = len(a["words"]) / k["dur"]
        tv = set(re.findall(r"[a-z']+", a["text"].lower()))
        khop = sum(w[0] in tv for w in a["words"]) / max(1, len(a["words"]))   # tu CTC co trong loi whisper: thap = nhac / on / whisper ao giac
        why = ("lid_en<0.9" if a["lid_p"] < 0.9 else "it_tu<1.2/s" if wps < 1.2
               else "khop_loi_ctc_whisper<0.5" if khop < 0.5 else None)
        if why:
            moi_loai.append(f"{k['key']}\t{why} (lid {a['lid_p']}, {wps:.2f} tu/s, khop {khop:.2f})\n")
            continue
        vid = c["key"]
        hosts.append({"file": k["file"], "source": c["source"], "cluster": f"{c['person']}:{vid}", "person": c["person"], "dur": k["dur"],
                      "text": a["text"], "words": a["words"], "url": t["media_url"], "page": c["page"], "channel_id": c["channel_id"],
                      "license": c["license"], "license_url": c["license_url"], "license_src": c["license_src"], **({"giay_phep_ngoai_le": c["giay_phep_ngoai_le"]} if c.get("giay_phep_ngoai_le") else {}),
                      "was_live": c.get("was_live"), "channel_follower_count": c.get("channel_follower_count"), "codec": t["codec"],
                      "bitrate": t["bitrate"], "orig_file": t["raw"], "group": c["person"], "video_id": vid, "start": k["start"], "end": k["end"],
                      "tier": "long", "lang": "en", "kenh": "app_zoom" if k.get("cong_on") else f"{c['source']}_{t['codec']}",
                      **{f: c[f] for f in ("ung_dung", "thiet_bi", "thiet_bi_ung_dung_suy_doan", "kieu_noi_dung", "giong_muc_tieu", "dot") if c.get(f) is not None}, "pool": "talk_lecture", "conf_call": False,
                      "flags": [], "title": c["title"], "channel": f"{c['event']}" + (f" / {c['room']}" if c.get("room") else ""),
                      "speaker_name": c["speaker_name"], "event": c["event"], "retrieved_at": c["retrieved_at"], "fetched_at": t["fetched_at"],
                      "asr": a["asr"], "lang_check": "lid", "lid_p": a["lid_p"], "lid_top": "en", "lid_model": a["lid_model"],
                      "words_per_s": round(wps, 2), "khop_loi": round(khop, 3), "speech_rate": k["speech_rate"], "floor_db": k["floor_db"], "lv90_db": k["lv90_db"],
                      "clip_frac": k["clip_frac"], "su_kien_tep": k["su_kien_tep"]})
    with open(os.path.join(D, "hosts.jsonl"), "w", encoding="utf-8") as f:
        for h in hosts:
            f.write(json.dumps(h, ensure_ascii=False) + "\n")
    if moi_loai:
        open(loai_p, "a", encoding="utf-8").writelines(moi_loai)
    print(len(hosts), "host,", len({h["person"] for h in hosts}), "nguoi,", round(sum(h["dur"] for h in hosts) / 3600, 2), "h; loai moi", len(moi_loai))


if __name__ == "__main__":
    main()
