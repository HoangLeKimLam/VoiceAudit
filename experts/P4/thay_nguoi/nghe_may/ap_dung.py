# -*- coding: utf-8 -*-
"""nghe_may: ap cau hoi DA HIEU CHINH (cham.json) len bo A, gop voi kiem may + Claude xem pho, gan co (KHONG xoa).
  .venv/bin/python -X utf8 -B experts/P4/thay_nguoi/nghe_may/ap_dung.py [--ghi]
Khong --ghi: chi in bang + ghi experts/P4/cache/thay_nguoi_nghe_may/ap_dung.{json,md}.
--ghi: ghi muc «Nghe may» vao README tung bo; CHI khi co co moi moi sao luu manifest.json -> manifest.json.truoc_nghe_may_1115
(mot lan) va noi «nghe_may: <ly do>» vao meta.tam_loai. Bang tung ban ghi: ap_dung_ban_ghi.tsv.
Luat co (theo nguon = host_file trong mot bo, lan sang moi ban ghi cung nguon), chi voi cau xep «dung_de_gan_co»:
  >= 2 cua so VA >= 40 % cua so cua nguon vuot nguong co (dac hieu >= 95 % tren hieu chinh).
  spk chi xet nguon khai so_nguoi_noi = 1."""
import argparse
import json
import os
import shutil
import sys
from collections import defaultdict

import numpy as np

BASE = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, BASE)
import v6.common as C  # noqa: E402

OUT = os.path.join(BASE, "experts/P4/cache/thay_nguoi_nghe_may")
KHOA = {"music": "M:music", "music_ast": "M:music_ast", "spk": "K:spk", "spk_wavlm": "K:spk_wavlm", "tts": "T:tts",
        "tts_spoof": "T:tts_spoof", "splice": "D:splice", "splice_loc": "D:splice_loc", "sense": "D:sense"}
TEN = {"music": "audio-LLM", "music_ast": "AST AudioSet", "spk": "audio-LLM", "spk_wavlm": "WavLM-SV", "tts": "audio-LLM",
       "tts_spoof": "XLS-R chong gia mao", "splice": "audio-LLM", "splice_loc": "bo loc vet cat", "sense": "audio-LLM"}
# ho cau hoi -> ly do co; moi (ho, ngon ngu) chi dung MOT bo do: bo «dung_de_gan_co» co AUC cao nhat
HO = {"nhac_nen": ("music", "music_ast"), "nghi_nhieu_nguoi": ("spk", "spk_wavlm"), "nghi_giong_may": ("tts", "tts_spoof")}
LY_DO = {q: ld for ld, qs in HO.items() for q in qs}
LS = "yt:UCqaZQy8Eh5vhgMkj9KZRaew"


def man(ds):
    return json.load(open(os.path.join(BASE, "data_labels/v6", ds, "manifest.json"), encoding="utf-8"))


def pho_va_may():
    """id -> (pho, may) tu cac bang co san (Claude xem pho; kiem may)."""
    out = {}
    for l in open(os.path.join(BASE, "data_labels/v6/p4_cao_vi_dai/kiem_tong.tsv"), encoding="utf-8").read().splitlines()[1:]:
        x = l.split("\t")
        out[x[0]] = (x[1], x[2])
    return out


def tom_lang(k, nguon):
    return nguon[k]["lang"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ghi", action="store_true")
    a = ap.parse_args()
    cham = json.load(open(os.path.join(OUT, "cham.json"), encoding="utf-8"))
    # tin[q] = tap ngon ngu ma cau q «dung_de_gan_co"; nguong theo ngon ngu (dac hieu 95 % tren am tinh cung ngon ngu)
    tin = {q: sorted(lg for lg in ("vi", "en") if cham[k].get("xep_" + lg) == "dung_de_gan_co") for q, k in KHOA.items() if k in cham}
    thr = {(q, lg): cham[k][lg]["nguong_co"] for q, k in KHOA.items() if k in cham for lg in ("vi", "en") if lg in cham[k]}
    muc = [json.loads(l) for l in open(os.path.join(OUT, "muc.jsonl"), encoding="utf-8")]
    muc = [m for m in muc if m["bo"] == "A"]
    tl = defaultdict(dict)
    for l in open(os.path.join(OUT, "tra_loi.jsonl"), encoding="utf-8"):
        d = json.loads(l)
        tl[d["id"]][d["q"]] = d
    for f in ("chuyen_gia.jsonl", "loc_cat.jsonl"):   # bo do chuyen dung
        if os.path.exists(os.path.join(OUT, f)):
            for l in open(os.path.join(OUT, f), encoding="utf-8"):
                d = json.loads(l)
                tl[d["id"]][d["q"]] = {"s": d["s"], "p2": d["s"]}
    # moi (ho cau hoi, ngon ngu): chi dung MOT bo do — bo «dung_de_gan_co» co AUC cao nhat tren hieu chinh
    for lg in ("vi", "en"):
        for qs in HO.values():
            am = [q for q in qs if lg in tin.get(q, [])]
            best = max(am, key=lambda q: cham[KHOA[q]][lg]["auc"]) if am else None
            for q in qs:
                if lg in tin.get(q, []) and q != best:
                    tin[q].remove(lg)
    sc = lambda d, q: d["p2"] if q.startswith("spk") else d["s"]

    # gom theo nguon
    nguon = defaultdict(lambda: {"cs": [], "nhom": set(), "rids": set()})
    for m in muc:
        k = (m["ds"], m["host_file"])
        nguon[k]["cs"].append(m)
        nguon[k]["nhom"].add(m["nhom"])
        nguon[k]["rids"].add(m["rid"])
        nguon[k]["person"] = m["person"]
        nguon[k]["lang"] = m["lang"]
    mans = {ds: man(ds) for ds in sorted({k[0] for k in nguon})}
    snn = {(ds, r["meta"].get("host_file")): r["meta"].get("so_nguoi_noi") for ds, rs in mans.items() for r in rs}
    tom = {}
    for k, v in nguon.items():
        t = {}
        for q in KHOA:
            xs = [(m, tl[m["id"]][q]) for m in v["cs"] if q in tl.get(m["id"], {})]
            if not xs:
                continue
            vuot = sum(sc(d, q) > thr[(q, v["lang"])] for _, d in xs) if (q, v["lang"]) in thr else 0
            t[q] = {"n": len(xs), "vuot": int(vuot), "tb": round(float(np.mean([sc(d, q) for _, d in xs])), 3)}
            if q in ("splice", "splice_loc", "sense"):
                for loai in ("sua", "ngau_nhien", "so0"):
                    ss = [sc(d, q) for m, d in xs if m["loai_cs"] == loai]
                    if ss:
                        t[q]["tb_" + loai] = round(float(np.mean(ss)), 3)
        co = []
        for q, lydo in LY_DO.items():
            if q not in t or tom_lang(k, nguon) not in tin.get(q, []):
                continue
            if q.startswith("spk") and snn.get(k) not in (1, None):
                continue
            if LY_DO[q] == "nhac_nen" and any("nhac" in rid for rid in v["rids"]):
                continue   # bo sinh co chu dich tron nhac nen (vd p4_sau_sua nen_nhac): nhac la dieu kien, khong phai loi
            if t[q]["vuot"] >= 2 and t[q]["vuot"] >= 0.4 * t[q]["n"]:
                co.append(f"nghe_may: {lydo} ({TEN[q]}, {t[q]['vuot']}/{t[q]['n']} cua so)")
        tom[k] = {"ds": k[0], "host_file": k[1], "nhom": sorted(v["nhom"]), "person": v["person"], "lang": v["lang"],
                  "so_nguoi_noi": snn.get(k), "cau": t, "co": co, "rids": sorted(v["rids"])}

    # app_zoom: vi tri chuoi so 0 so voi moc tu ASR (so0_zoom.py)
    z = {(o["ds"], o["host_file"]): o for o in json.load(open(os.path.join(OUT, "so0_zoom.json"), encoding="utf-8"))}
    for k, t in tom.items():
        if k in z:
            t["so0"] = z[k]

    # gop voi pho / kiem may
    pm = pho_va_may()
    for t in tom.values():
        for rid in t["rids"]:
            r = next((r for r in mans[t["ds"]] if r["id"] == rid), None)
            kp = (r["meta"].get("kiem_pho") or {}) if r else {}
            t.setdefault("pho", {})[rid] = kp.get("ket_luan") or (pm.get(rid, ("", ""))[0])
            t.setdefault("tam_cu", {})[rid] = (r["meta"].get("tam_loai") if r else None)

    json.dump({"tin": tin, "nguong": {f"{q}|{lg}": v for (q, lg), v in thr.items()}, "nguon": list(tom.values())}, open(os.path.join(OUT, "ap_dung.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    n_co = sum(bool(t["co"]) for t in tom.values())
    print("cau tin duoc (theo ngon ngu):", tin, "| nguong:", {f"{q}|{lg}": round(v, 3) for (q, lg), v in thr.items()})
    print(len(tom), "nguon;", n_co, "nguon co co nghe_may")

    # bang gop tung ban ghi trong danh sach nghe: pho (Claude) + co cu (kiem may) + bo do chuyen dung + audio-LLM
    with open(os.path.join(OUT, "ap_dung_ban_ghi.tsv"), "w", encoding="utf-8") as f:
        cot = ["music_ast", "spk_wavlm", "tts_spoof", "tts", "spk"]
        f.write("bo\tid\tnhom\tngon_ngu\tso_nguoi_khai\tpho_claude\tco_cu(kiem_may/pho)\t" + "\t".join(f"{q}(vuot/n)" for q in cot)
                + "\tsplice_llm(tb sua / ngau nhien)\tco_nghe_may\n")
        for t in tom.values():
            for rid in t["rids"]:
                sp = t["cau"].get("splice", {})
                f.write("\t".join([t["ds"], rid, ",".join(t["nhom"]), t["lang"] or "", str(t["so_nguoi_noi"]), t["pho"].get(rid) or "",
                                   (t["tam_cu"].get(rid) or "")[:120]]
                                  + [f"{t['cau'][q]['vuot']}/{t['cau'][q]['n']}" if q in t["cau"] else "" for q in cot]
                                  + [f"{sp.get('tb_sua', '')} / {sp.get('tb_ngau_nhien', '')}", "; ".join(t["co"])]) + "\n")

    if a.ghi:
        for ds in mans:
            idx = {(ds, t["host_file"]): t for t in tom.values() if t["ds"] == ds}
            n = 0
            if any(t["co"] for t in idx.values()):   # chi dong vao manifest khi co co moi
                rs = man(ds)   # doc lai ngay truoc khi ghi (agent khac co the vua sua)
                mp = os.path.join(BASE, "data_labels/v6", ds, "manifest.json")
                bk = mp + ".truoc_nghe_may_1115"
                if not os.path.exists(bk):
                    shutil.copy2(mp, bk)
                for r in rs:
                    t = idx.get((ds, r["meta"].get("host_file")))
                    for c in (t["co"] if t else []):
                        old = r["meta"].get("tam_loai")
                        if not old or c not in old:
                            r["meta"]["tam_loai"] = (old + "; " + c) if old else c
                            n += 1
                json.dump(rs, open(mp, "w", encoding="utf-8"), ensure_ascii=False)
            print(ds, "them co:", n)
            the(ds, [t for t in tom.values() if t["ds"] == ds], n, cham, tin)

TIEU_DE = "## Nghe máy — không phải tai người"


def the(ds, ts, n_ban_ghi, cham, tin):
    """ghi / thay muc «Nghe may» trong data_labels/v6/<ds>/README.md."""
    f = lambda x: f"{x[0]:.2f} [{x[1]:.2f}–{x[2]:.2f}]"
    dong = [TIEU_DE, "",
            "**Đây KHÔNG phải nghe tay người** (PHU_DU_LIEU_5_LANE §2.5 mục 6 thay bằng «nghe máy», quyết định 3 của "
            "`lanes/P4/thay_nguoi_1115/BRIEF.md`). Mỗi câu hỏi của người nghe được hỏi bằng **bộ đo chuyên dụng** chạy cục bộ "
            "(nhạc nền: AST AudioSet; giọng máy: XLS-R chống giả mạo Gustking (Apache-2.0); số người: WavLM-base-plus-sv; vết cắt: bộ lọc "
            "vết cắt `cao_en_dai/kiem.su_kien`) và bằng audio-LLM Qwen2.5-Omni-3B (Qwen Research License, chỉ để đo; nf4), trên cửa sổ 6 s "
            "(±3 s quanh mỗi chỗ sửa + cửa sổ ngẫu nhiên cách chỗ sửa ≥ 10 s). Âm thanh không rời máy. Chi tiết: "
            "`lanes/P4/thay_nguoi_1115/BAO_nghe_may.md`, mã `experts/P4/thay_nguoi/nghe_may/`.", "",
            "Độ tin của từng câu hỏi (hiệu chỉnh trên dữ liệu biết chắc nhãn; AUC [KTC 95 % bootstrap theo người]):", ""]
    for q, k in KHOA.items():
        if k not in cham:
            continue
        v = cham[k]
        parts = "; ".join(f"{lg} AUC {v[lg]['auc']:.2f} [{v[lg]['auc_lo']:.2f}–{v[lg]['auc_hi']:.2f}]" for lg in ("vi", "en") if lg in v)
        dac = "; ".join(f"{lg} {f(v[lg]['ngoai_dac'])}" for lg in ("vi", "en") if lg in v)
        dong.append(f"- `{q}` ({k}{', bộ đo: ' + TEN[q]}): {parts}; "
                    f"đặc hiệu giữ-ngoài {dac} → **{v['xep']}** (vi: {v.get('xep_vi', '-')}, en: {v.get('xep_en', '-')})")
    dong += ["", f"Bộ này: nghe máy {len(ts)} nguồn ({sum(len(t['rids']) for t in ts)} bản ghi trong danh sách nghe / nhóm áp dụng). "
             f"Chỉ câu «dung_de_gan_co» (theo ngôn ngữ) được gắn cờ: {', '.join(q + ' (' + '/'.join(v) + ')' for q, v in tin.items() if v) or 'không câu nào'}.",
             f"Cờ mới `tam_loai` tiền tố `nghe_may:` (lan sang mọi bản ghi cùng nguồn, không xoá): **{n_ban_ghi} bản ghi**, "
             f"{sum(bool(t['co']) for t in ts)} nguồn."]
    for t in ts:
        if t["co"]:
            dong.append(f"  - `{t['host_file']}`: {'; '.join(t['co'])}")
    yeu = [q for q, v in tin.items() if not v]
    dong += ["", f"Chỗ yếu: các câu {', '.join('`' + q + '`' for q in yeu) or '(không)'} đã đo và **không đủ tin** để gắn cờ (xem bảng); "
             "nếu `splice` nằm trong số đó thì máy không thay được tai người ở câu quan trọng nhất của nghe tay (chỗ sửa có lộ không). "
             "Hiệu chỉnh làm trên cửa sổ ngắn natvi / naten + nhạc MUSAN trộn + TTS chung, khác miền với tệp cào dài. "
             "Kết quả từng bản ghi (gộp phổ Claude + cờ kiểm máy cũ + bộ đo chuyên dụng + audio-LLM): "
             "`experts/P4/cache/thay_nguoi_nghe_may/ap_dung_ban_ghi.tsv`.", ""]
    p = os.path.join(BASE, "data_labels/v6", ds, "README.md")
    s = open(p, encoding="utf-8").read() if os.path.exists(p) else f"# {ds}\n\n(Thẻ bộ chính do agent tạo bộ viết; mục dưới do agent nghe_may thêm 15/11.)\n\n"
    if TIEU_DE in s:
        i = s.index(TIEU_DE)
        j = s.find("\n## ", i + len(TIEU_DE))
        s = s[:i] + "\n".join(dong) + ("\n" + s[j + 1:] if j >= 0 else "")
    else:
        s = s.rstrip("\n") + "\n\n" + "\n".join(dong)
    open(p, "w", encoding="utf-8").write(s)


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
