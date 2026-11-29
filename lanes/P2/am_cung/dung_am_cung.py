# -*- coding: utf-8 -*-
"""P2 — BO AM CUNG: tep THAT (nhan 01) cua ghi am cao ma he thong hien tai bao nham, kem dong bao (chuyen gia, vi tri, diem / nguong),
de P3 / P4 / P5 hoc tranh vu oan. Doc ket qua e2e da chay tren tep that cua scrapevi / scrapeen (xem lanes/P2/lanh_tinh/chay_gpu.py).

  python lanes/P2/am_cung/dung_am_cung.py [--tag _p2_scrape_gpu] [--phien-ban v1]
  python lanes/P2/am_cung/dung_am_cung.py selftest
Ra: data_labels/v6/p2xamcung/{manifest.json, nguyen_ban/*.wav}  (bo H1 tu chua: am thanh ca tep)
    experts/P2/am_cung_<phien ban>/{manifest.json, card.json, README.md}
Kiem: python -m v6.data.kiem_bo data_labels/v6/p2xamcung/manifest.json --moi ; python -m v6.data.lockbox check <manifest>

LUAT DUNG (ghi trong the): du lieu cao la TAP KIEM THU cua ca nhom. Mo hinh fold k CHI hoc ban ghi co meta.am_cung.fold != k
(fold = detect.person_fold theo nhom kenh). Sau khi hoc, so tren scrape* phai cham bang dinh tuyen fold."""
from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import sys
from collections import Counter

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, BASE)
RES = os.path.join(BASE, ".tmp_v6", "results")
SETS = ("scrapevi", "scrapeen")
TEN_BO = "p2xamcung"
LANE = {"den": "P3", "voi": "P3", "nen": "P3", "giong": "P3", "ghep": "P4", "xoa": "P4", "spl": "P4", "ttsr": "P5", "ttsf": "P5"}
KEEP_META = ("host_file", "speaker", "person", "source", "lang", "recording", "group", "scrape", "fold", "orig_text", "expected_text")
C04 = ("04", "tu_choi")


def dong_cua_ho_so(ho: dict) -> list[dict]:
    """Cac dong thao tac trong ho so -> dang gon cua bo am cung."""
    out = []
    for t in ho["output_chinh"].get("thao_tac", []):
        d = t.get("diem") or {}
        cg = d.get("chuyen_gia")
        ca_tep = t.get("pham_vi") != "một đoạn"
        out.append({"chuyen_gia": cg, "lane": LANE.get(str(cg), "?"), "level2": t.get("nhan_cap2"), "pham_vi": "ca_tep" if ca_tep else "doan",
                    "start": None if ca_tep else t.get("bat_dau_s"), "end": None if ca_tep else t.get("ket_thuc_s"),
                    "diem": d.get("diem"), "nguong": d.get("nguong"), "muc_do": t.get("muc_do")})
    return out


def ban_ghi(idx: int, e: dict, meta01: dict, row: dict, dong: list[dict], fold: int, wav_rel: str, phien_ban: str, bo_goc: str, cau_hinh: str) -> dict:
    """Ban ghi H1 nhan 01. meta01: meta sau khi ap quyet dinh khu on ung dung (apply_app_ns)."""
    meta = {k: meta01[k] for k in KEEP_META if k in meta01}
    meta.update({"level1": ["01_nguyen_ban"], "level2": [], "edits": [], "kenh": "goc",
                 "am_cung": {"phien_ban": phien_ban, "goc": e["id"], "bo_goc": bo_goc, "kieu_goc": e["kind"], "fold": fold, "nhan_he_thong": row["got"],
                             "dong": dong, "lane": sorted({d["lane"] for d in dong}), "cau_hinh_cham": cau_hinh}})
    if meta01.get("app_ns"):
        meta["kenh_meta"] = {"khu_on_ung_dung": "WebRTC NS muc <= 2 ca tep (gia lap, quyet dinh 4 / 18: nhan 01)"}
    return {"id": f"p2x_amcung_{idx:04d}", "kind": "nguyen_ban", "cfg": "goc", "src": e["id"], "wav": wav_rel, "meta": meta}


def the_bo(recs: list[dict], phien_ban: str, tag: str, n_that: dict, cau_hinh: str) -> tuple[dict, str]:
    """(card.json, README.md)."""
    ac = [r["meta"]["am_cung"] for r in recs]
    theo_cg = Counter(d["chuyen_gia"] for a in ac for d in a["dong"])
    theo_lane = Counter(ln for a in ac for ln in a["lane"])
    theo_fold = Counter((r["meta"]["lang"], a["fold"]) for r, a in zip(recs, ac))
    theo_nhom = Counter(r["meta"]["person"] for r in recs)
    card = {"ten": f"am_cung_{phien_ban}", "lane": "P2", "ngay": datetime.date.today().isoformat(), "bo_du_lieu": f"data_labels/v6/{TEN_BO}/manifest.json",
            "nguon": "tệp thật (nhãn 01) của scrapevi / scrapeen — bản cào kênh không chuyên, giấy phép mở; chỉ là «01 có khả năng»",
            "e2e_tag": f"e2e_v9F{tag}", "cau_hinh_cham": cau_hinh, "n_ban_ghi": len(recs), "n_tep_that_da_cham": n_that,
            "theo_ngon_ngu": dict(Counter(r["meta"]["lang"] for r in recs)), "theo_chuyen_gia": dict(theo_cg), "theo_lane": dict(theo_lane),
            "theo_nhan_he_thong": dict(Counter(a["nhan_he_thong"] for a in ac)), "theo_fold": {f"{lg}_f{f}": n for (lg, f), n in sorted(theo_fold.items())},
            "n_nhom_kenh": len(theo_nhom), "fold": "detect.person_fold = crc32(meta.person) % 5, meta.person = nhom kenh",
            "luat_dung": "mo hinh fold k chi hoc ban ghi am_cung.fold != k; so tren scrape* sau do phai cham bang dinh tuyen fold"}
    L = [f"# Bộ âm cứng {phien_ban} (P2)", "",
         f"Tệp thật (nhãn 01) của ghi âm cào mà hệ thống hiện tại báo nhầm, kèm dòng báo. Ngày {card['ngay']}. Mã: `lanes/P2/am_cung/dung_am_cung.py`.", "",
         "## Dùng thế nào", "",
         f"- Dữ liệu: `data_labels/v6/{TEN_BO}/manifest.json` (H1) + `nguyen_ban/*.wav` (cả tệp, 16 kHz mono). Mọi bản ghi nhãn 01, `edits = []`.",
         "- `meta.am_cung.dong[]`: mỗi dòng báo nhầm — `chuyen_gia` (den, voi, nen, giong, ghep, xoa…), `lane`, `level2`, `pham_vi` (`doan` có `start` / `end` giây; `ca_tep`), `diem`, `nguong`.",
         "- `meta.am_cung.lane`: lane nào nên học tệp này. `meta.am_cung.fold`: fold người nói theo nhóm kênh.",
         "- **Luật:** dữ liệu cào là tập kiểm thử của cả nhóm. Mô hình fold k chỉ học bản ghi có `am_cung.fold != k`; sau khi học, số trên `scrape*` phải chấm bằng định tuyến fold.", "",
         "## Từ đâu ra", "",
         f"- Nguồn: {card['nguon']}.",
         f"- Chấm: `e2e_test` điểm F, có ngưỡng theo độ dài, định tuyến fold; kết quả `{card['e2e_tag']}`. Tệp thật đã chấm: {n_that}.",
         f"- **Cấu hình chấm: {cau_hinh}.** GPU fp32 và int8 trên CPU cho nhãn khác nhau trên một phần tệp (`lanes/DE_XUAT/2611_P2_int8-vs-fp32.md`); bộ này chỉ được chấm ở cấu hình ghi trên.",
         "- Các fold không có bản ghi: fold 0 (kênh cào fold 0 là tập khoá, đã gỡ khỏi gói) và những fold không có nhóm kênh nào của ngôn ngữ đó.",
         "- Lấy mọi tệp thật có ít nhất một dòng thao tác trong hồ sơ (kể cả tệp cuối cùng ra 04).", "",
         "## Thống kê", "",
         f"- {len(recs)} bản ghi · {dict(card['theo_ngon_ngu'])} · {card['n_nhom_kenh']} nhóm kênh · nhãn hệ thống gán: {card['theo_nhan_he_thong']}",
         f"- Theo chuyên gia (số dòng): {dict(theo_cg.most_common())}",
         f"- Theo lane (số tệp): {dict(theo_lane.most_common())}",
         f"- Theo fold: {card['theo_fold']}",
         f"- Nhóm kênh nhiều tệp nhất: {dict(theo_nhom.most_common(6))}", "",
         "## Giới hạn", "",
         "- Nhãn 01 của bản cào không chắc chắn: một số tệp có thể đã qua hậu kỳ thật. Chưa nghe kiểm từng tệp.",
         "- Chỉ có tệp nổ ở điểm vận hành F; tệp sát ngưỡng chưa đưa vào.",
         "- Tệp `kieu_goc` khác `nguyen_ban` là bản đã qua khử ồn đơn sơ của ứng dụng (WebRTC NS mức ≤ 2, giả lập) — nhãn 01 theo quyết định 18."]
    return card, "\n".join(L) + "\n"


def selftest() -> None:
    ho = {"output_chinh": {"thao_tac": [
        {"nhan_cap2": "02_giong_cuc_bo", "pham_vi": "một đoạn", "bat_dau_s": 1.0, "ket_thuc_s": 2.0, "muc_do": "đáng ngờ", "diem": {"chuyen_gia": "voi", "diem": 0.9, "nguong": 0.7}},
        {"nhan_cap2": "02_nen_toan_cuc", "pham_vi": "cả tệp", "bat_dau_s": 0.0, "ket_thuc_s": 9.0, "diem": {"chuyen_gia": "nen", "diem": 0.95, "nguong": 0.9}}]}}
    d = dong_cua_ho_so(ho)
    assert d[0]["lane"] == "P3" and d[0]["pham_vi"] == "doan" and d[0]["start"] == 1.0 and d[1]["pham_vi"] == "ca_tep" and d[1]["start"] is None
    e = {"id": "v6scrapevi_x_1", "kind": "nen_toan_cuc"}
    m = {"person": "yt:k", "speaker": "yt:k", "source": "yt", "lang": "vi", "fold": 2, "app_ns": True, "level2": ["02_nen_toan_cuc"], "edits": [{"x": 1}], "k1": {}}
    r = ban_ghi(7, e, m, {"got": "02"}, d, 3, "../v6/p2xamcung/nguyen_ban/a.wav", "v1", "scrapevi", "gpu")
    assert r["id"] == "p2x_amcung_0007" and r["meta"]["level2"] == [] and r["meta"]["edits"] == [] and r["meta"]["am_cung"]["fold"] == 3
    assert r["meta"]["am_cung"]["lane"] == ["P3"] and "kenh_meta" in r["meta"] and "k1" not in r["meta"] and r["src"] == e["id"]
    card, md = the_bo([r], "v1", "_t", {"vi": 10}, "gpu")
    assert card["n_ban_ghi"] == 1 and card["theo_chuyen_gia"] == {"voi": 1, "nen": 1} and "Luật" in md
    print("selftest dat")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="dung", choices=("dung", "selftest"))
    ap.add_argument("--tag", default="_p2_scrape_gpu")
    ap.add_argument("--phien-ban", default="v1")
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        selftest()
        return 0
    from v6 import common as C
    from v6.boundary import detect as D
    from v6.fusion.common_fx import apply_app_ns
    d = json.load(open(os.path.join(RES, f"e2e_v9F{a.tag}.json"), encoding="utf-8"))
    cau_hinh = d["meta"].get("thiet_bi") or "CPU int8 (cau hinh phat hanh)"
    rows = {r["id"]: r for r in d["rows"]}
    out_root = os.path.join(BASE, ".tmp_v6", "e2e9", f"e2e_v9F{a.tag}_s0of1")
    wav_dir = os.path.join(BASE, "data_labels", "v6", TEN_BO, "nguyen_ban")
    if os.path.isdir(wav_dir):
        shutil.rmtree(wav_dir)
    os.makedirs(wav_dir)
    recs, n_that = [], Counter()
    for s in SETS:
        for e in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            r = rows.get(e["id"])
            if r is None or r.get("exp") != "01" or r.get("k1") in C04:
                continue
            n_that[s[-2:]] += 1
            hp = os.path.join(out_root, e["id"], "ho_so.json")
            dong = dong_cua_ho_so(json.load(open(hp, encoding="utf-8"))) if os.path.exists(hp) else []
            if not dong:
                continue
            m01 = apply_app_ns(e["meta"])
            rid = f"p2x_amcung_{len(recs):04d}"
            dst = os.path.join(wav_dir, rid + ".wav")
            shutil.copyfile(C.abs_wav(e["wav"]), dst)
            recs.append(ban_ghi(len(recs), e, m01, r, dong, D.person_fold(e["meta"]), C.rel_v4(dst), a.phien_ban, s, cau_hinh))
    mf = os.path.join(BASE, "data_labels", "v6", TEN_BO, "manifest.json")
    json.dump(recs, open(mf, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    card, md = the_bo(recs, a.phien_ban, a.tag, dict(n_that), cau_hinh)
    ex = os.path.join(BASE, "experts", "P2", f"am_cung_{a.phien_ban}")
    os.makedirs(ex, exist_ok=True)
    json.dump(recs, open(os.path.join(ex, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(card, open(os.path.join(ex, "card.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    open(os.path.join(ex, "README.md"), "w", encoding="utf-8").write(md)
    shutil.copyfile(os.path.join(ex, "README.md"), os.path.join(BASE, "data_labels", "v6", TEN_BO, "README.md"))
    sys.stdout.reconfigure(encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
