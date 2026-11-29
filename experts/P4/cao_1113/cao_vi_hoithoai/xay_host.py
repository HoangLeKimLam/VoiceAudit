# -*- coding: utf-8 -*-
"""cao_vi_hoithoai buoc dung host (CPU): moi ban ghi (yt video / DataHive) da qua xu_ly (moc tu + luot noi) va loc (C1-C8) ->
toi da --moi-ban khuc LIEN MACH 1-10 phut nam tron trong keep_spans cua bo loc, mep khuc o khe giua hai tu, khuc phai la HOI THOAI:
2-4 nguoi (nguoi = >= 3 % thoi gian noi), >= 2 nguoi moi nguoi >= 10 %, >= 4 lan doi luot / phut, noi chong <= --max-chong.
DataHive: luot noi lay tu 2 kenh stereo (that, datahive_that.luot_that); YouTube: tu phan_nguoi (uoc luong).
Ra data/scrape/cao_vi_hoithoai/hosts.jsonl (cung dinh dang hosts_long_*: words [tu, s, e] + them turns [nguoi, s, e], word_spk,
so_nguoi_noi, ti_le_noi_chong) + wav khuc o data/scrape/cao_vi_hoithoai/<source>/<file>.wav + meta/loai.tsv (ban ghi / khuc bi loai).
  python -X utf8 -B experts/P4/cao_1113/cao_vi_hoithoai/xay_host.py [--moi-ban 3] [--max-chong 0.10]"""
import argparse
import csv
import json
import os
import sys
import zlib

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from datahive_that import do_chong_np  # noqa: E402

R = "/data/work/longvnm/local/VoiceAudit_longvnm"
S = __import__("os").environ.get("CVH_S", f"{R}/data/scrape/cao_vi_hoithoai")   # CONTEXT #277: CVH_S = goc khac (vd cao_vi_hoithoai_dz)
SR = 16000
DAI = (560, 400, 320, 240, 120, 60)   # 320: vua qua 5 phut, de vua keep_spans hon 400 / 560; dai truoc: khuc ngan chiem cho thi khuc dai khong con vua
DH_META = "/data/work/longvnm/local/VoiceAudit_dl/e4_ngoai/raw/datahive/metadata.jsonl"


def gan_nguoi(words, turns):
    """nguoi noi cua tung tu: nguoi duy nhat co luot phu >= 80 % tu va khong ai khac phu > 10 % (None neu chong / khong ro) (ham thuan)."""
    out = []
    for _, s, e in words:
        d = max(e - s, 1e-3)
        cov = {}
        for k, a, b in turns:
            o = min(b, e) - max(a, s)
            if o > 0:
                cov[k] = cov.get(k, 0) + o / d
        top = sorted(cov.items(), key=lambda kv: -kv[1])
        ok = top and top[0][1] >= 0.8 and (len(top) == 1 or top[1][1] <= 0.1)
        out.append(top[0][0] if ok else None)
    return out


def do_khuc(turns, a, b):
    """thong ke khuc [a, b]: (so nguoi >= 3 %, so nguoi >= 10 %, doi luot / phut, ti le chong / khung co tieng) (ham thuan)."""
    tt = [(k, max(s, a) - a, min(e, b) - a) for k, s, e in turns if e > a and s < b]
    tot = {}
    for k, s, e in tt:
        tot[k] = tot.get(k, 0) + e - s
    sp = sum(tot.values()) or 1e-9
    n3 = sum(v / sp >= 0.03 for v in tot.values())
    n10 = sum(v / sp >= 0.10 for v in tot.values())
    seq = [k for k, s, e in sorted(tt, key=lambda t: t[1]) if e - s >= 0.3]
    doi = sum(x != y for x, y in zip(seq, seq[1:]))
    o, s1 = do_chong_np(tt, b - a) if tt else (0, 1)
    return n3, n10, doi / ((b - a) / 60), o / max(s1, 1)


def khe_tu(words, min_gap=0.15):
    """diem giua cac khe >= min_gap giua hai tu lien tiep (ham thuan)."""
    return [(w1[2] + w2[1]) / 2 for w1, w2 in zip(words, words[1:]) if w2[1] - w1[2] >= min_gap]


def chon_khuc(words, turns, spans, dur, k0, n_max, max_chong):
    """[(a, b, thong_ke)] toi da n_max khuc khong chong nhau; do dai luan phien DAI bat dau tu k0 (ham thuan tren mang)."""
    gaps = np.array(khe_tu(words))
    out, used, rej = [], [], {}
    for j in range(len(DAI)):
        L = DAI[(k0 + j) % len(DAI)]
        for sa, sb in spans:
            sa = max(sa, 30.0)
            t = sa
            got = False
            while t + L <= sb and not got:
                if any(t < ub and t + L > ua for ua, ub in used):
                    t += 10
                    continue
                ga = gaps[(gaps >= t) & (gaps <= t + 3)]
                gb = gaps[(gaps >= t + L - 3) & (gaps <= min(t + L, sb))]
                if len(ga) and len(gb) and gb[-1] - ga[0] >= min(L * 0.9, L - 3):
                    a, b = float(ga[0]), float(gb[-1])
                    st = do_khuc(turns, a, b)
                    why = None if (2 <= st[0] <= 4 and st[1] >= 2 and st[2] >= 4 and st[3] <= max_chong) else \
                        ("so_nguoi" if not (2 <= st[0] <= 4 and st[1] >= 2) else "it_doi_luot" if st[2] < 4 else "noi_chong")
                    if why is None:
                        out.append((a, b, st))
                        used.append((a, b))
                        got = True
                    else:
                        rej[why] = rej.get(why, 0) + 1
                t += 10 if L <= 120 else 30
            if got:
                break
        if len(out) >= n_max:
            break
    return out, rej


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moi-ban", type=int, default=6)
    ap.add_argument("--max-chong", type=float, default=0.10)
    a = ap.parse_args()
    loc = {d["id"]: d for d in map(json.loads, open(f"{S}/meta/loc.jsonl", encoding="utf-8"))}
    info = {d["id"]: d for d in map(json.loads, open(f"{S}/meta/info.jsonl", encoding="utf-8"))}
    fet = {d["id"]: d for d in map(json.loads, open(f"{S}/meta/fetched.jsonl", encoding="utf-8")) if d["ok"]}
    dhm = {"dh_" + d["file_name"][:-4]: d for d in map(json.loads, open(DH_META, encoding="utf-8"))}
    hosts, loai = [], []
    ids = sorted(f[:-5] for f in os.listdir(f"{S}/xu_ly") if f.endswith(".json") and not f.endswith(".that.json") and f != "smoke.json")
    for i, rid in enumerate(ids):
        X = json.load(open(f"{S}/xu_ly/{rid}.json", encoding="utf-8"))
        L = loc.get(rid)
        dh = rid.startswith("dh_")
        if dh and zlib.crc32(f"datahive:{rid[3:]}".encode()) % 5 == 0:   # Guard coi DataHive la nguon cao: khoa kenh crc32 % 5 == 0 -> tap khoa
            loai.append((rid, "", "tap_khoa_crc32"))
            continue
        if L is None:
            loai.append((rid, "", "chua_loc"))
            continue
        if L["reasons"]:                                       # cung mot luat cho YouTube va DataHive (bo loc C1-C8)
            loai.append((rid, "", "bo_loc:" + ",".join(L["reasons"])))
            continue
        spans = L["keep_spans"]
        turns = json.load(open(f"{S}/xu_ly/{rid}.that.json"))["turns"] if dh else X["turns"]
        segs, rej = chon_khuc(X["words"], turns, spans, X["dur"], zlib.crc32(rid.encode()), a.moi_ban, a.max_chong)   # k0 theo ten: on dinh khi them ban ghi
        if not segs:
            loai.append((rid, "", "khong_khuc_hoi_thoai:" + json.dumps(rej)))
            continue
        x, sr = sf.read(f"{R}/{X['wav']}", dtype="float32")
        if dh:
            m = dhm[rid]
            base = {"source": "datahive", "person": f"datahive:{rid[3:]}", "cluster": f"datahive:{rid[3:]}", "channel_id": None,
                    "url": "https://huggingface.co/datasets/datahiveai/vietnamese-conversations-sample", "license": "CC-BY-4.0",
                    "codec": "mp3 128k stereo (app goi) -> tron mono", "kenh": "datahive_mp3_tron", "title": m.get("topic"), "channel": "DataHive",
                    "video_id": rid[3:], "orig_file": f"VoiceAudit_dl/e4_ngoai/raw/datahive/{rid[3:]}.mp3", "retrieved_at": "2026-11-13",
                    "turn_src": "that_2_kenh", "datahive_overlap_percent": m.get("overlap_percent"), "ung_dung": "app goi (DataHive)"}
        else:
            m = info[rid]
            base = {"source": "yt", "person": f"yt:{m['channel_id']}", "cluster": f"yt:{m['channel_id']}:{rid}", "channel_id": m["channel_id"],
                    "url": m["webpage_url"], "license": m["license"] or "youtube_standard",
                    "giay_phep_ngoai_le": None if m["license"] else "P0_1311", "codec": "opus/webm bestaudio", "kenh": "yt_bestaudio",
                    "title": m.get("title"), "channel": m.get("channel"), "video_id": rid, "orig_file": fet[rid]["raw"],
                    "upload_date": m.get("upload_date"), "retrieved_at": fet[rid]["ngay_cao"], "turn_src": "phan_nguoi_uoc_luong",
                    "subs": m.get("channel_follower_count"), "ung_dung": None}
        for k, (s0, s1, st) in enumerate(segs):
            f = f"{base['source']}_{rid.removeprefix('dh_')}_c{k:02d}"
            ww = [[w, round(p - s0, 3), round(q - s0, 3)] for w, p, q in X["words"] if p >= s0 and q <= s1]
            tt = [[kk, round(max(p, s0) - s0, 3), round(min(q, s1) - s0, 3)] for kk, p, q in turns if q > s0 and p < s1]
            os.makedirs(f"{S}/{base['source']}", exist_ok=True)
            sf.write(f"{S}/{base['source']}/{f}.wav", x[int(s0 * SR):int(s1 * SR)], SR, subtype="PCM_16")
            hosts.append({"file": f, **base, "group": base["person"], "dur": round(s1 - s0, 3), "start": round(s0, 3), "end": round(s1, 3),
                          "tier": "hoithoai", "lang": "vi", "text": " ".join(w[0] for w in ww), "words": ww, "turns": tt,
                          "word_spk": gan_nguoi(ww, tt), "so_nguoi_noi": int(st[0]), "doi_luot_moi_phut": round(st[2], 2),
                          "ti_le_noi_chong": round(st[3], 4), "asr": X["asr"], "seg_model": X["seg"], "loc_flags": L["flags"],
                          "loc_cuts_per_hour": L["cuts_per_hour"], "loc_n_digital_silence": L["n_digital_silence"], "lufs_approx": L["lufs_approx"],
                          "bw_p90": L["bw_p90"], "conf_call": L["conf_call"]})
        if rej:
            loai.append((rid, "", "khuc_bi_bo:" + json.dumps(rej)))
    with open(f"{S}/hosts.jsonl", "w", encoding="utf-8") as f:
        for h in hosts:
            f.write(json.dumps(h, ensure_ascii=False) + "\n")
    with open(f"{S}/loai.tsv", "w", encoding="utf-8") as f:
        f.write("id\tkhuc\tly_do\n" + "".join("\t".join(r) + "\n" for r in loai))
    per = {h["person"] for h in hosts}
    print(f"{len(hosts)} khuc / {len({h['video_id'] for h in hosts})} ban ghi / {len(per)} nguoi; "
          f"{sum(h['dur'] for h in hosts) / 3600:.2f} h; >= 300 s: {sum(h['dur'] >= 300 for h in hosts)}")


def selftest():
    w = [["a", 0, 1], ["b", 1.2, 2], ["c", 2.1, 3]]
    assert gan_nguoi(w, [["A", 0, 2.05], ["B", 1.9, 3]]) == ["A", None, "B"]
    n3, n10, doi, ch = do_khuc([["A", 0, 30], ["B", 30, 60]], 0, 60)
    assert (n3, n10, doi, ch) == (2, 2, 1.0, 0.0), (n3, n10, doi, ch)
    assert khe_tu(w) == [1.1]
    print("xay_host selftest dat")


if __name__ == "__main__":
    selftest() if sys.argv[1:2] == ["selftest"] else main()
