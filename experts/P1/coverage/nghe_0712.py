# -*- coding: utf-8 -*-
"""Gói nghe mù cho Gemini 07/12 (NHAT_KY_P1 2.141). Kết quả Gemini chỉ là «nghe sơ bộ».
  A · hàng 16 (gemini/nghe16_0712/a###.wav): 5 tệp thật p1_tunhien_v1 bị L16m chặn (q3011_that_k1moiEF)
      + đối chứng âm: mỗi mục tiêu 1 tệp L16m KHÔNG chặn (cùng ngôn ngữ, độ dài 0,5–2×, khác video)
      + đối chứng dương: 1 loai.nhac_co_hat, 1 loai.nhac_khong_loi của p1_loai_v1 (nhãn từ nguồn).
  B · hàng 19 (gemini/nghe19b_0712/b###.wav): 6 tệp nghe19_3011 đề nghị nghe lại ở 2.75
      + mỗi mục tiêu 1 đối chứng nhóm doi_chung cùng số người nhãn (nghe19_khoa_3011.json).
CHÉP (không chuyển), xáo, seed 712. Khoá ở RES/nghe16_khoa_0712.json, RES/nghe19b_khoa_0712.json (ngoài gemini/: nghe mù).
Chạy không đối số = chỉ in danh sách để kiểm; `chep` = kiểm rồi mới chép (bài học 24/11).
"""
from __future__ import annotations

import csv
import json
import os
import random
import shutil
import sys

import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import uv_3011 as V  # noqa: E402

GEM = r"F:\CODING\Voiceaudit_ai002\gemini"
T, L, N = (os.path.join(V.V6, d) for d in ("p1_tunhien_v1", "p1_loai_v1", "p1_nguoi_v1"))
MUC19 = ("n002", "n006", "n012", "n020", "n021", "n036")


def _vid(f: str) -> str:
    return os.path.basename(f)[len("p1n_vi_"):].rsplit("_", 1)[0]       # p1n_vi_<video>_<k>.wav → <video>


def _giay(p: str) -> float:
    return round(sf.info(p).duration, 1)


def goi16(rng: random.Random) -> list:
    R = [json.loads(x) for x in open(os.path.join(V.RES, "q3011_that_k1moiEF.jsonl"), encoding="utf-8") if x.strip()]
    muc = [r["file"] for r in R if r["mong_doi"] == "accept" and any("EfficientAT" in x for x in r["reasons"])]
    assert len(muc) == 5, muc
    bo = {_vid(f) for f in muc}
    am = [r["file"] for r in R if r["mong_doi"] == "accept" and r["decision"] != "04" and _vid(r["file"]) not in bo]
    D = {f: _giay(os.path.join(T, f)) for f in am + muc}
    ds = [{"nguon": os.path.join(T, f), "goc": f, "nhom": "muc_tieu"} for f in muc]
    for f in muc:
        c = [g for g in am if g[:2] == f[:2] and 0.5 <= D[g] / D[f] <= 2 and _vid(g) not in bo]
        g = rng.choice(c)
        bo.add(_vid(g))
        ds.append({"nguon": os.path.join(T, g), "goc": g, "nhom": "doi_chung_am", "ung_vien": len(c)})
    C = json.load(open(os.path.join(L, "cases.json"), encoding="utf-8"))
    for ca in ("loai.nhac_co_hat", "loai.nhac_khong_loi"):
        g = rng.choice(sorted(c["file"] for c in C if c["ca"] == ca))
        ds.append({"nguon": os.path.join(L, g), "goc": g, "nhom": "doi_chung_duong", "ca": ca})
    return ds


def goi19(rng: random.Random) -> list:
    K = json.load(open(os.path.join(V.RES, "nghe19_khoa_3011.json"), encoding="utf-8"))
    muc = [e for e in K if e["tep"][:4] in MUC19]
    assert len(muc) == len(MUC19), muc
    dc = [e for e in K if e["nhom"] == "doi_chung"]
    ds, da = [], set()
    for e in muc:
        ds.append({"nguon": os.path.join(N, e["goc"]), "goc": e["goc"], "nhom": "muc_tieu", "tep_3011": e["tep"], "so_nguoi_nhan": e["so_nguoi_nhan"]})
    for e in muc:
        g = rng.choice([x for x in dc if x["so_nguoi_nhan"] == e["so_nguoi_nhan"] and x["goc"] not in da])
        da.add(g["goc"])
        ds.append({"nguon": os.path.join(N, g["goc"]), "goc": g["goc"], "nhom": "doi_chung", "tep_3011": g["tep"], "so_nguoi_nhan": g["so_nguoi_nhan"]})
    return ds


DL19 = os.path.join(N, "_kiem", "do_doc_lap_pyannote_2911.jsonl")
K1B = os.path.join(V.V6, "p1_k1bosung_v1")


def goi19c(rng: random.Random) -> list:
    """C · hàng 19 (2.146): 44 khúc nguồn bị cờ pyannote «≥ 2 người ≥ 1 s» + 22 khúc không cờ (kể cả mốc 0,5 s) + 6 câu FLEURS một người đọc.
    LUẬT CHỐT TRƯỚC khi nghe: khúc «≥ 2 người» (chặt) = so_nguoi_chinh ≥ 2; (rộng) = chinh + xen ≥ 2. Huấn nghe ca vênh:
    cờ mà Gemini chặt = 1; không cờ mà Gemini chặt ≥ 2; co_loi_ro = false. Nhãn khúc cuối = Huấn nếu nghe, không thì Gemini ≡ pyannote.
    Độ tin Gemini báo trên FLEURS (đúng = 1) và 2 khúc Huấn đã xác nhận 2 người (2.145)."""
    D = [json.loads(x) for x in open(DL19, encoding="utf-8") if x.strip()]
    P = [json.loads(x) for x in open(os.path.join(N, "provenance.jsonl"), encoding="utf-8") if x.strip()]
    khoa = lambda s, a, b: (s, round(a, 2), round(b, 2))                  # noqa: E731
    dung = {}
    for p in P:
        for l in p["tham_so"]["luot"]:
            dung.setdefault(khoa(l["src_id"], l["src_start_s"], l["dur_s"]), []).append(p["id"])
    xn = {("p1n2_en_pupWDkpGSZQ_1", 0.68, 16.0), ("p1n2_vi_B5r1lpq1hLE_1", 211.4, 16.0)}
    co = [d for d in D if d["co_2_nguoi_1s"]]
    assert len(co) == 44 and xn <= {khoa(d["src_id"], d["src_start_s"], d["dur_s"]) for d in co}, len(co)
    khong = rng.sample(sorted((d for d in D if not d["co_2_nguoi_0_5s"]), key=lambda d: (d["src_id"], d["src_start_s"], d["dur_s"])), 22)

    def muc(d: dict, nhom: str) -> dict:
        k = khoa(d["src_id"], d["src_start_s"], d["dur_s"])
        return {"nguon": os.path.join(V.V6, "p1_tunhien_v2", d["src_id"][5:7], d["src_id"] + ".wav"), "cat": [d["src_start_s"], d["dur_s"]],
                "goc": f"{d['src_id']}@{d['src_start_s']}+{d['dur_s']}", "nhom": "co_xac_nhan" if k in xn else nhom,
                "phu_s": d["phu_s"], "chong_s": d["chong_s"], "dung_trong": dung.get(k, [])}
    ds = [muc(d, "co") for d in co] + [muc(d, "khong") for d in khong]
    C = json.load(open(os.path.join(K1B, "cases.json"), encoding="utf-8"))
    for lg in ("vi", "en"):
        for f in rng.sample(sorted(c["file"] for c in C if c["ca"] == f"ngonngu.{lg}"), 3):
            ds.append({"nguon": os.path.join(K1B, f), "goc": f, "nhom": "fleurs"})
    return ds


def _ghi_khuc(src: str, cat: list, dst: str) -> None:
    """Cắt [bắt đầu, dài] giây, chuẩn RMS −23 dBFS (đỉnh ≤ 0,99), ghi WAV cùng tần số mẫu nguồn."""
    sr = sf.info(src).samplerate
    y, _ = sf.read(src, start=int(round(cat[0] * sr)), frames=int(round(cat[1] * sr)), dtype="float32", always_2d=True)
    y = y.mean(1)
    rms = float((y ** 2).mean() ** 0.5)
    assert rms > 0, f"khúc rỗng {src} {cat}"
    y = y * (10 ** (-23 / 20) / rms)
    y = y * min(1.0, 0.99 / float(abs(y).max()))
    sf.write(dst, y, sr, subtype="PCM_16")


def chep(ds: list, goi: str, tien_to: str, ds_csv: str, khoa: str, that: bool) -> None:
    rng = random.Random(712)
    ds = rng.sample(ds, len(ds))                                         # bản mới đã xáo, không sửa ds
    assert len({d["goc"] for d in ds}) == len(ds), "trùng tệp / khúc trong danh sách"
    assert all(os.path.exists(d["nguon"]) for d in ds)
    out = os.path.join(GEM, goi)
    assert not os.path.exists(out) and not os.path.exists(os.path.join(GEM, ds_csv)), f"đã có {out}; không ghi đè"
    K = [{"stt": i, "tep": f"{tien_to}{i:03d}.wav", "giay": round(d["cat"][1], 1) if d.get("cat") else _giay(d["nguon"]),
          **{k: v for k, v in d.items() if k != "nguon"}} for i, d in enumerate(ds, 1)]
    for k in K:
        print(f"  {k['tep']}  {k['giay']:6.1f}s  {k['nhom']:16s} {k['goc']}")
    print(f"  {goi}: {len(K)} tệp, {sum(k['giay'] for k in K) / 60:.1f} phút")
    if not that:
        return
    os.makedirs(out)
    for d, k in zip(ds, K):
        if d.get("cat"):
            _ghi_khuc(d["nguon"], d["cat"], os.path.join(out, k["tep"]))
        else:
            shutil.copy2(d["nguon"], os.path.join(out, k["tep"]))
    with open(os.path.join(GEM, ds_csv), "w", encoding="utf-8", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=["stt", "tep", "giay"])
        w.writeheader()
        w.writerows({"stt": k["stt"], "tep": f"gemini/{goi}/{k['tep']}", "giay": k["giay"]} for k in K)
    json.dump(K, open(os.path.join(V.RES, khoa), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("  đã chép; khoá ở", os.path.join(V.RES, khoa))


def _kq(ten: str) -> dict:
    R = [json.loads(x) for x in open(os.path.join(GEM, ten), encoding="utf-8") if x.strip()]
    return {int(r["stt"]): r for r in R if "stt" in r}


def _o(n: float) -> str:
    return "1" if n <= 1 else "2-4" if n <= 4 else ">4"


def loai_a(r: dict) -> str:
    """LUẬT CHỐT TRƯỚC (2.143), viết trước khi mở KQ: N = nội dung chính hát / nhạc không lời; LN = lời (hoặc xen kẽ) có nhạc / hát ở đâu đó;
    L = lời sạch (không nhạc dưới lời, không giây hát, không giây chỉ nhạc)."""
    if r["noi_dung_chinh"] in ("hat", "nhac_khong_loi"):
        return "N"
    sach = r.get("nhac_duoi_loi") == "khong" and float(r.get("giay_hat") or 0) == 0 and float(r.get("giay_chi_nhac") or 0) == 0
    return "L" if sach and r["noi_dung_chinh"] == "loi_noi" else "LN"


def doi_chieu() -> None:
    """Gói A: đối chứng dương phải N, đối chứng âm không được N; mục tiêu đếm N / LN / L.
    Gói B: ô hợp đồng (1 | 2-4 | >4) của so_nguoi_chinh so với nhãn dựng; báo thêm ô của chinh + xen, và ô lượt 1 (KQ_NGHE19_3011.so_giong).
    Không sửa mong_doi; kết quả in ra (chuyển vào RES/DOI_CHIEU_NGHE_0712.txt)."""
    A, KA = _kq("KQ_NGHE16_0712.jsonl"), json.load(open(os.path.join(V.RES, "nghe16_khoa_0712.json"), encoding="utf-8"))
    print("== Gói A · hàng 16 ==")
    for e in sorted(KA, key=lambda e: (e["nhom"], e["goc"])):
        r = A[e["stt"]]
        print(f"  {e['tep']} {e['nhom']:16s} {loai_a(r):2s} {r['noi_dung_chinh']:14s} lời {r.get('giay_loi')} hát {r.get('giay_hat')} "
              f"chỉ nhạc {r.get('giay_chi_nhac')} dưới lời {r.get('nhac_duoi_loi')} tin {r.get('tu_tin')} · {e['goc']}\n      {r.get('ghi_them', '')}")
    for nhom in ("doi_chung_duong", "doi_chung_am", "muc_tieu"):
        c = [loai_a(A[e["stt"]]) for e in KA if e["nhom"] == nhom]
        print(f"  {nhom}: N {c.count('N')} · LN {c.count('LN')} · L {c.count('L')} / {len(c)}")
    B, KB = _kq("KQ_NGHE19B_0712.jsonl"), json.load(open(os.path.join(V.RES, "nghe19b_khoa_0712.json"), encoding="utf-8"))
    P1 = _kq("KQ_NGHE19_3011.jsonl")
    print("== Gói B · hàng 19 ==")
    dem = {"doi_chung": [0, 0, 0], "muc_tieu": [0, 0, 0]}
    for e in sorted(KB, key=lambda e: (e["nhom"], e["tep_3011"])):
        r, nhan = B[e["stt"]], e["so_nguoi_nhan"]
        c, x = int(r["so_nguoi_chinh"]), int(r.get("so_giong_xen") or 0)
        l1 = P1[int(e["tep_3011"][1:4])]["so_giong"]
        dem[e["nhom"]][0] += _o(c) == _o(nhan)
        dem[e["nhom"]][1] += _o(c) == _o(l1)
        dem[e["nhom"]][2] += 1
        print(f"  {e['tep']} ({e['tep_3011']}) {e['nhom']:9s} nhãn {nhan} [{_o(nhan)}] · chính {c} [{_o(c)}] · chính+xen {c + x} [{_o(c + x)}] · "
              f"lượt 1: {l1} [{_o(l1)}] · lượt {r.get('so_luot')} cùng người «{r.get('luot_cung_nguoi')}» tin {r.get('tu_tin')} · {e['goc']}\n      {r.get('ghi_them', '')}")
    for nhom, (k1, k2, n) in dem.items():
        print(f"  {nhom}: ô(chính) khớp nhãn {k1}/{n} · khớp ô lượt 1 {k2}/{n}")


def doi_chieu19c() -> list:
    """Gói C theo LUẬT CHỐT TRƯỚC (docstring goi19c). Trả danh sách tệp vênh cho Huấn nghe (không gồm FLEURS / co_xac_nhan)."""
    G, K = _kq("KQ_NGHE19C_0712.jsonl"), json.load(open(os.path.join(V.RES, "nghe19c_khoa_0712.json"), encoding="utf-8"))
    assert set(G) == {k["stt"] for k in K}, "thiếu / thừa dòng KQ"
    dem, venh = {}, []
    for k in K:
        r = G[k["stt"]]
        c, x, ro = int(r["so_nguoi_chinh"]), int(r.get("so_giong_xen") or 0), bool(r["co_loi_ro"])
        d = dem.setdefault(k["nhom"], {"n": 0, "chat2": 0, "rong2": 0, "khong_ro": 0})
        d["n"] += 1
        d["chat2"] += c >= 2
        d["rong2"] += c + x >= 2
        d["khong_ro"] += not ro
        ly = [s for s, ok in (("cờ mà Gemini 1 người", k["nhom"] == "co" and c < 2), ("không cờ mà Gemini ≥ 2", k["nhom"] == "khong" and c >= 2),
                              ("Gemini: không có lời rõ", not ro)) if ok]
        if ly and k["nhom"] in ("co", "khong"):
            venh.append({**k, "ly_do": ly, "gemini": r})
    for nhom, d in sorted(dem.items()):
        print(f"  {nhom:12s} n {d['n']:2d} · Gemini chặt ≥ 2: {d['chat2']:2d} · rộng ≥ 2: {d['rong2']:2d} · không lời rõ: {d['khong_ro']}")
    print(f"  vênh cho Huấn nghe: {len(venh)} khúc")
    for v in venh:
        r = v["gemini"]
        print(f"   {v['tep']} {v['nhom']:5s} {'; '.join(v['ly_do'])} · chính {r['so_nguoi_chinh']} xen {r.get('so_giong_xen')} rõ {r['co_loi_ro']} "
              f"tin {r.get('tu_tin')} · {v['goc']} (dùng trong {len(v.get('dung_trong', []))} tệp)\n       {r.get('ghi_them', '')}")
    return venh


XN19C = os.path.join(N, "_kiem", "xac_nhan_khuc_19c_0712.jsonl")


def ghi19c(huan: str) -> None:
    """Tệp xác nhận cấp khúc (không sửa cases.json). Nhãn khúc = Huấn nếu nghe; nếu không = Gemini ≡ pyannote (luật goi19c).
    huan: chuỗi «c001:1c c004:1k …» (số người nói cụm ≥ 3 từ: 1 / 2 / 3+; c / k = có / không giọng chen)."""
    assert not os.path.exists(XN19C), f"đã có {XN19C}; không ghi đè"
    H = {}
    for t in huan.split():
        c, v = t.split(":")
        H[c + ".wav"] = (3 if v.startswith("3+") else int(v[0]), v[-1] == "c")
    venh = {v["tep"] for v in doi_chieu19c()}
    assert set(H) == venh, (sorted(set(H) ^ venh))
    G, K = _kq("KQ_NGHE19C_0712.jsonl"), json.load(open(os.path.join(V.RES, "nghe19c_khoa_0712.json"), encoding="utf-8"))
    with open(XN19C, "w", encoding="utf-8") as fo:
        for k in K:
            if k["nhom"] == "fleurs":
                continue
            r = G[k["stt"]]
            if k["tep"] in H:
                n, xen, nguon = H[k["tep"]][0], H[k["tep"]][1], "Huấn nghe tay 07/12"
            elif k["nhom"] == "co_xac_nhan":
                n, xen, nguon = 2, False, "Huấn nghe tay 07/12 (2.145)"
            else:
                n, xen, nguon = int(r["so_nguoi_chinh"]), int(r.get("so_giong_xen") or 0) > 0, "Gemini ≡ pyannote (không nghe tay)"
            src, rest = k["goc"].split("@")
            a, d = rest.split("+")
            fo.write(json.dumps({"src_id": src, "src_start_s": float(a), "dur_s": float(d), "tep_nghe": f"gemini/nghe19c_0712/{k['tep']}",
                                 "co_pyannote": k["nhom"] != "khong", "so_nguoi_ro": n, "co_giong_chen": xen, "nguon_nhan": nguon,
                                 "gemini": {x: r.get(x) for x in ("so_nguoi_chinh", "so_giong_xen", "co_loi_ro", "tu_tin")},
                                 "dung_trong": k.get("dung_trong", []), "nhat_ky": "NHAT_KY_P1 2.149"}, ensure_ascii=False) + "\n")
    print("đã ghi", XN19C)


def nhan19(che_do: str) -> dict:
    """{file: so_nguoi} theo cách đếm: 'nhom' = nhãn dựng; 'chat' / 'rong' = nhãn dựng + 1 cho mỗi nguồn có khúc đã xác nhận ≥ 2 người
    nói rõ ('rong': hoặc có giọng chen), − nguồn không có người nói (vi_0050, XN 2.145). Khúc chưa kiểm giữ theo nhãn dựng."""
    P = {p["id"]: p for p in map(json.loads, open(os.path.join(N, "provenance.jsonl"), encoding="utf-8"))}
    out = {f"nguoi/{i}.wav": p["so_nguoi"] for i, p in P.items()}
    if che_do == "nhom":
        return out
    W = {(w["src_id"], round(w["src_start_s"], 2), round(w["dur_s"], 2)): w for w in map(json.loads, open(XN19C, encoding="utf-8"))}
    for i, p in P.items():
        them = set()
        for l in p["tham_so"]["luot"]:
            w = W.get((l["src_id"], round(l["src_start_s"], 2), round(l["dur_s"], 2)))
            if w and (w["so_nguoi_ro"] >= 2 or (che_do == "rong" and w["co_giong_chen"])):
                them.add(l["src_id"])
        out[f"nguoi/{i}.wav"] += len(them) - (1 if i == "p1ng1_nguoi_vi_0050" else 0)
    return out


def cham19b() -> None:
    """Hàng 19 trên p1_nguoi_v1, ba cách đếm (nhóm / P1 chặt / P1 rộng); ô hợp đồng: 1 → accept, 2–4 → canh_bao, ≥ 5 → 04."""
    C = json.load(open(os.path.join(N, "cases.json"), encoding="utf-8"))
    o = lambda n: "accept" if n <= 1 else "canh_bao" if n <= 4 else "04"     # noqa: E731
    bo = {cd: nhan19(cd) for cd in ("nhom", "chat", "rong")}
    for cd in ("chat", "rong"):
        doi = [c["file"] for c in C if o(bo[cd][c["file"]]) != c["mong_doi"]]
        print(f"  {cd}: {sum(bo[cd][c['file']] != bo['nhom'][c['file']] for c in C)} tệp đổi số người, {len(doi)} tệp đổi ô hợp đồng")
    print("| bộ đếm | cách | nhận (1) | cảnh báo (2–4) | 04 (> 4) | tổng |\n|---|---|---|---|---|---|")
    for uv in UV19:
        R = {r["file"]: r for r in map(json.loads, open(os.path.join(V.RES, f"q3011_p1_nguoi_v1_{uv}.jsonl"), encoding="utf-8"))}
        if any(c["file"] not in R for c in C):
            continue
        for cd in ("nhom", "chat", "rong"):
            g = {x: [0, 0] for x in ("accept", "canh_bao", "04")}
            for c in C:
                c2 = {**c, "mong_doi": o(bo[cd][c["file"]])}
                k = V.cham_bo(c2, R[c["file"]])
                if k is not None:
                    g[c2["mong_doi"]][0] += k
                    g[c2["mong_doi"]][1] += 1
            ka, n = sum(v[0] for v in g.values()), sum(v[1] for v in g.values())
            print(f"| {uv} | {cd} | " + " | ".join(f"{a}/{m}" for a, m in g.values()) + f" | {ka}/{n} = {100 * ka / n:.1f} % |")


XN = os.path.join(N, "_kiem", "xac_nhan_nghe_tay_0712.jsonl")
UV19 = ("k1moi", "SPKgh2_1.5_0.75_1", "SPKgh_1.5_0.75_1", "SPKsw_wes_1.5_0.75_2", "SPKecapa_0.7", "SPKwes_0.75")


def cham19() -> None:
    """Hàng 19 trên p1_nguoi_v1, hai cách đếm: nhóm = nhãn dựng (mong_doi gốc); P1 = thay nhãn các tệp Huấn nghe tay (XN).
    Không sửa cases.json; chấm bằng uv_3011.cham_bo trên kết quả đã có (q3011_p1_nguoi_v1_<uv>.jsonl)."""
    C = json.load(open(os.path.join(N, "cases.json"), encoding="utf-8"))
    xn = {r["file"]: r for r in map(json.loads, open(XN, encoding="utf-8"))}
    assert set(xn) <= {c["file"] for c in C}, set(xn)
    C2 = [{**c, "mong_doi": xn[c["file"]]["mong_doi_nghe_tay"]} if c["file"] in xn else c for c in C]
    print("| bộ đếm | cách | nhận (1 người) | cảnh báo (2–4) | 04 (> 4) | tổng |\n|---|---|---|---|---|---|")
    for uv in UV19:
        p = os.path.join(V.RES, f"q3011_p1_nguoi_v1_{uv}.jsonl")
        R = {r["file"]: r for r in map(json.loads, open(p, encoding="utf-8"))}
        thieu = [c["file"] for c in C if c["file"] not in R]
        if thieu:                                                         # lượt chạy dở: không chấm phần thiếu
            print(f"| {uv} | — | thiếu {len(thieu)}/{len(C)} tệp (lượt chạy dở), bỏ | | | |")
            continue
        for cach, cs in (("nhóm", C), ("P1", C2)):
            g = {o: [0, 0] for o in ("accept", "canh_bao", "04")}
            for c in cs:
                k = V.cham_bo(c, R[c["file"]])
                if k is not None:
                    g[c["mong_doi"]][0] += k
                    g[c["mong_doi"]][1] += 1
            o = " | ".join(f"{a}/{n}" for a, n in g.values())
            ka, n = sum(v[0] for v in g.values()), sum(v[1] for v in g.values())
            print(f"| {uv} | {cach} | {o} | {ka}/{n} = {100 * ka / n:.1f} % |")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:] == ["doi_chieu"]:
        doi_chieu()
        sys.exit(0)
    if sys.argv[1:] == ["cham19"]:
        cham19()
        sys.exit(0)
    if sys.argv[1:] == ["doi_chieu19c"]:
        doi_chieu19c()
        sys.exit(0)
    if sys.argv[1:2] == ["ghi19c"]:
        ghi19c(" ".join(sys.argv[2:]))
        sys.exit(0)
    if sys.argv[1:] == ["cham19b"]:
        cham19b()
        sys.exit(0)
    if sys.argv[1:2] in (["xem19c"], ["chep19c"]):                       # gói C (2.146): xem danh sách trước, rồi mới cắt / ghi
        chep(goi19c(random.Random(7121)), "nghe19c_0712", "c", "DS_NGHE19C_0712.csv", "nghe19c_khoa_0712.json", sys.argv[1] == "chep19c")
        sys.exit(0)
    that = sys.argv[1:] == ["chep"]
    a, b = goi16(random.Random(712)), goi19(random.Random(712))         # dựng cả hai trước, lỗi thì chưa chép gì
    chep(a, "nghe16_0712", "a", "DS_NGHE16_0712.csv", "nghe16_khoa_0712.json", that)
    chep(b, "nghe19b_0712", "b", "DS_NGHE19B_0712.csv", "nghe19b_khoa_0712.json", that)
