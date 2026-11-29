# -*- coding: utf-8 -*-
"""cao_da_dang (chep tu cao_vi_dai; theo CDD_LANG) buoc 7: dung data/scrape/cao_vi_dai/hosts.jsonl (cung dinh dang hosts_long_*) tu giay_phep + loc + cat + asr,
va loai.tsv (moi video / tep bi loai o moi buoc + ly do; tep KHONG bi xoa). Giu: LID p(vi) >= 0,9, >= 1 tu / 2 s.
  .venv/bin/python -X utf8 -B experts/P4/cao_1113/cao_vi_dai/hosts.py"""
import json, os

from chung import CC_BY, LANG, OUT, SRC, doc_loc


def doc(name):
    p = os.path.join(OUT, "meta", name)
    return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []


def main():
    gate = {r["id"]: r for r in doc("giay_phep.jsonl")}
    loc = {r["id"]: r for r in doc_loc()}
    cat = {r["file"]: r for r in doc("cat.jsonl")}
    asr = {r["file"]: r for r in doc("asr.jsonl")}
    nhac = {r["file"]: r for r in doc("nhac.jsonl")}                     # AST AudioSet (nhac.py); NGUONG_NHAC o sinh_tep_dai_cao
    chon = {r["video_id"] for r in cat.values()}
    loai, hosts = [], []
    for i, g in gate.items():
        if not g["gate_ok"]:
            loai.append((i, g.get("channel_id"), "cong_giay_phep", ";".join(g["gate_why"])))
    for i, r in loc.items():
        if not r.get("ok"):
            loai.append((i, gate[i].get("channel_id"), "loc_ban_goc_sach", ";".join(r.get("reasons") or [])))
        elif i not in chon:
            loai.append((i, gate[i].get("channel_id"), "cat_khuc", f"khuc lien mach dai nhat < 60 s ({r.get('keep_spans')})"))
    for f, c in cat.items():
        a = asr.get(f)
        g = gate[c["video_id"]]
        if a is None:
            continue
        nw = len(a["words"])
        if a["lid_p"] < 0.9 or nw < c["dur"] / 2:
            loai.append((c["video_id"], g["channel_id"], "lid_asr", f"lid_{LANG}={a['lid_p']} lid_vi={a.get('lid_vi')} lid_en={a.get('lid_en')} so_tu={nw} dur={c['dur']}"))
            continue
        ch = g["channel_id"]
        yt = SRC == "yt"
        assert g["license"] == CC_BY or not yt, g["id"]                    # 16/11: chi CC BY (khong ngoai le)
        hosts.append({"file": f, "source": SRC, "cluster": f"{SRC}:{ch}:{c['video_id']}", "person": f"{SRC}:{ch}", "dur": a["dur"], "text": a["text"],
                      "words": a["words"], "url": f"https://www.youtube.com/watch?v={c['video_id']}" if yt else g["webpage_url"], "channel_id": ch,
                      "license": g.get("license_thuc") or g["license"], "giay_phep_ngoai_le": None,
                      "codec": "opus" if yt else g.get("codec"), "orig_file": loc[c["video_id"]]["raw"], "group": f"{SRC}:{ch}", "video_id": c["video_id"], "start": c["start"],
                      "end": c["end"], "tier": "long", "lang": LANG, "kenh": "yt_opus251" if yt else g.get("kenh"), "pool": c["pool"], "conf_call": c["conf_call"],
                      "flags": c["flags"], "cut_mode": c["cut_mode"], "cuts_per_hour": c["cuts_per_hour"], "so_nguoi_noi": c["n_spk_est"],
                      "dominant_share": c["dominant_share"], "title": g["title"], "channel": g["channel"], "upload_date": g["upload_date"],
                      "retrieved_at": g["retrieved_at"], "asr": a["asr"], "lang_check": "lid", "lid_p": a["lid_p"], "lid_top": LANG,
                      "lid_model": a["lid_model"], "p_music_tb": nhac.get(f, {}).get("p_music_tb"),
                      "ty_le_music_ge03": nhac.get(f, {}).get("ty_le_music_ge0.3")})
    with open(os.path.join(OUT, "hosts.jsonl"), "w", encoding="utf-8") as f:
        for h in hosts:
            f.write(json.dumps(h, ensure_ascii=False) + "\n")
    with open(os.path.join(OUT, "loai.tsv"), "w", encoding="utf-8") as f:
        f.write("video_id\tchannel_id\tbuoc\tly_do\n")
        for row in loai:
            f.write("\t".join(str(x) for x in row) + "\n")
    print(len(hosts), "host,", len({h['person'] for h in hosts}), "kenh,", round(sum(h["dur"] for h in hosts) / 3600, 2), "gio;",
          sum(h["dur"] >= 300 for h in hosts), "tep >= 5 phut;", len(loai), "dong loai")


if __name__ == "__main__":
    main()
