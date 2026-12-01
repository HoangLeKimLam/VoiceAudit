# -*- coding: utf-8 -*-
"""Đối chiếu kết quả nghe mù của Gemini (nghe sơ bộ) với khoá hàng 19 / 24. Chỉ đọc."""
import collections
import json
import sys

sys.stdout.reconfigure(encoding="utf-8")
G = r"F:/CODING/Voiceaudit_ai002/gemini/"
R = r"D:/VoiceAudit/.tmp_v6/results/"


def doc_kq(p):
    return {x["stt"]: x for x in (json.loads(l) for l in open(p, encoding="utf-8") if l.strip()) if "stt" in x}


def nhom(n):
    return None if n is None else "1" if n == 1 else "2-4" if n <= 4 else ">4"


kq = doc_kq(G + "KQ_NGHE19_3011.jsonl")
khoa = json.load(open(R + "nghe19_khoa_3011.json", encoding="utf-8"))
print("== HÀNG 19:", len(kq), "dòng nghe /", len(khoa), "khoá")
bang = collections.defaultdict(list)
for k in khoa:
    g = kq.get(k["stt"], {})
    gs = g.get("so_giong")
    bang[k["nhom"]].append((k, g, gs))
for nh, xs in bang.items():
    dung_nhan = sum(1 for k, g, gs in xs if gs == k["so_nguoi_nhan"])
    dung_bin = sum(1 for k, g, gs in xs if nhom(gs) == nhom(k["so_nguoi_nhan"]))
    hop_spk = sum(1 for k, g, gs in xs if gs == k["spkgh_dem"])
    print(f"nhóm {nh}: n={len(xs)} · Gemini = nhãn {dung_nhan} · cùng ô hợp đồng với nhãn {dung_bin} · Gemini = SPKgh {hop_spk}")
print()
for k in khoa:
    g = kq.get(k["stt"], {})
    print(f"{k['stt']:>2} {k['nhom']:<9} {k['goc'].split('/')[-1]:<28} nhãn {k['so_nguoi_nhan']} SPKgh {k['spkgh_dem']} "
          f"Gemini {g.get('so_giong')} ({g.get('tu_tin')}, 2ng/lượt={g.get('co_luot_hai_nguoi')}) {('LOI ' + g['loi']) if g.get('loi') else ''}"
          f" | {str(g.get('ghi_them', ''))[:110]}")

kq24 = doc_kq(G + "KQ_NGHE24_3011.jsonl")
khoa24 = json.load(open(R + "nghe24_khoa_3011.json", encoding="utf-8"))
print("\n== HÀNG 24:", len(kq24), "dòng nghe; khoá kiểu", type(khoa24).__name__)
for k in (khoa24 if isinstance(khoa24, list) else [dict(v, stt=s) for s, v in khoa24.items()]):
    g = kq24.get(k.get("stt"), {})
    print({kk: vv for kk, vv in k.items()}, "| Gemini", g.get("so_giong"), g.get("tu_tin"), str(g.get("ghi_them", ""))[:120])
