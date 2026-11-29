# -*- coding: utf-8 -*-
"""cao_vi_hoithoai: gan co meta.tam_loai (KHONG xoa) tu 4 nguon, tinh lai tu dau moi lan chay (chi dung co do chinh script nay gan):
 (a) meta/kiem_pho_claude.tsv: Claude xem pho tung tep (nghi / sai) -> chinh tep do;
 (b) meta/kiem_pho_host.tsv: tep that cua host bi nghi vet cat / nhac -> moi ban ghi tren host do (vet cat) hoac tep that do (nhac);
 (c) luat: ghep co cho dan nam trong khoang lang > 1,0 s giua hai tu (khong con la 'giua luot noi');
 (d) meta/kiem_may.jsonl: kiem may (ASR + ECAPA + bo loc) khong dat;
 (e) meta/nhac_nen.jsonl: tep that co diem nhac nen >= 5.
Ghi them meta.kiem_may / meta.kiem_pho de doc lai.  python -X utf8 -B experts/P4/cao_1113/cao_vi_hoithoai/gan_co.py <manifest.json> [...]"""
import csv
import json
import os
import sys

S = __import__("os").environ.get("CVH_S", "/data/work/longvnm/local/VoiceAudit_longvnm/data/scrape/cao_vi_hoithoai")   # CONTEXT #277: CVH_S = goc khac (vd cao_vi_hoithoai_dz)


def tsv(p, k):
    return {r[k]: r for r in csv.DictReader(open(p, encoding="utf-8"), delimiter="\t")} if os.path.exists(p) else {}


def main():
    pho, host = tsv(f"{S}/meta/kiem_pho_claude.tsv", "id"), tsv(f"{S}/meta/kiem_pho_host.tsv", "host_file")
    bghi = tsv(f"{S}/meta/kiem_pho_banghi.tsv", "video_id")     # nghi vet cat o muc BAN GHI (moi khuc, moi ban ghi sua + that)
    may = {}
    if os.path.exists(f"{S}/meta/kiem_may.jsonl"):
        may = {d["id"]: d for d in map(json.loads, open(f"{S}/meta/kiem_may.jsonl", encoding="utf-8"))}
    H = {h["file"]: h for h in map(json.loads, open(f"{S}/hosts.jsonl", encoding="utf-8"))}
    NH = {}
    if os.path.exists(f"{S}/meta/nhac_nen.jsonl"):     # (e) nhac_nen.py: diem_nhac >= 5 (hieu chinh 14 khuc da xem pho) -> tep that nghi nhac nen
        NH = {d["file"]: d for d in map(json.loads, open(f"{S}/meta/nhac_nen.jsonl", encoding="utf-8"))}
    for mf in sys.argv[1:]:
        recs = json.load(open(mf, encoding="utf-8"))
        n = 0
        for r in recs:
            m = r["meta"]
            if m.get("tam_loai_nguon") == "gan_co":
                m.pop("tam_loai", None)
                m.pop("tam_loai_nguon", None)
            ly = []
            if r["id"] in pho:
                m["kiem_pho"] = {"ket_luan": pho[r["id"]]["ket_luan"], "ghi_chu": pho[r["id"]]["ghi_chu"]}
                if pho[r["id"]]["ket_luan"] in ("nghi", "sai"):
                    ly.append(f"kiem_pho_claude_{pho[r['id']]['ket_luan']}: {pho[r['id']]['ghi_chu']}")
            hh = host.get(m["host_file"])
            if hh and (not m["edits"] or "vet cat" in hh["ghi_chu"]):   # nghi vet cat: ca host; nghi nhac / khac: chi tep that
                ly.append(f"host_nghi: {hh['ghi_chu']}")
            if m.get("recording") in bghi:
                ly.append(f"ban_ghi_nghi: {bghi[m['recording']]['ghi_chu']}")
            nh = NH.get(m["host_file"], {})
            if nh.get("diem_nhac") is not None:
                m["diem_nhac_nen"] = nh["diem_nhac"]
                if not m["edits"] and nh["diem_nhac"] >= 5.0:
                    ly.append(f"nghi_nhac_nen_may (diem {nh['diem_nhac']})")
            for e in m["edits"]:
                if e["op"] != "xoa_loi":
                    W = H[m["host_file"]]["words"]
                    g = [w2[1] - w1[2] for w1, w2 in zip(W, W[1:]) if w1[2] <= e["start"] + 1e-3 and w2[1] >= e["start"] - 1e-3]
                    if g and min(g) > 1.0:
                        ly.append(f"cho_dan_trong_khoang_lang_{min(g):.1f}s")
            if r["id"] in may:
                d = may[r["id"]]
                m["kiem_may"] = {k: d[k] for k in d if k not in ("id", "bo", "asr_sua", "asr_cho", "asr_luot_xoa")}
                if not d["dat"]:
                    ly.append("kiem_may: " + "; ".join(d["ly_do"]))
            ly = list(dict.fromkeys(ly))
            if ly and not m.get("tam_loai"):
                m["tam_loai"] = " | ".join(ly)
                m["tam_loai_nguon"] = "gan_co"
                n += 1
        json.dump(recs, open(mf, "w", encoding="utf-8"), ensure_ascii=False)
        print(mf, f"{n} / {len(recs)} ban ghi tam_loai")


if __name__ == "__main__":
    main()
