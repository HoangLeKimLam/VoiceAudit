# -*- coding: utf-8 -*-
"""P2 — viet THE BO data_labels/v6/p2x_caovi/README.md tu so lieu that (manifest, thong_ke.json, trang thai cao, danh sach kenh).
Khong tinh lai gi ve am thanh; chi doc va dem. Chay hai lenh kiem bat buoc (kiem_bo --moi, lockbox check) va chep ket qua vao the.

  python lanes/P2/cao/the_bo.py            (ghi README.md)
  python lanes/P2/cao/the_bo.py selftest"""
from __future__ import annotations

import collections
import csv
import glob
import json
import os
import subprocess
import sys
from typing import Any, Mapping

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
BO = os.path.join(BASE, "data_labels", "v6", "p2x_caovi")
DS = os.path.join(BASE, "lanes", "P2", "cao", "kenh_chon_*.tsv")


def doc_kenh(pattern: str = DS) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for p in sorted(glob.glob(pattern)):
        with open(p, encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                if r.get("channel_id"):
                    out[r["channel_id"]] = {**r, "dot": os.path.basename(p)}
    return out


def ly_do_vang(cid: str, st: Mapping[str, Any]) -> str:
    """Vi sao kenh da chon khong co tep trong bo (ham thuan tren trang thai da doc). Tra ly do o buoc SOM NHAT ma kenh rot het."""
    gi = {i: x for i, x in st["gated"].items() if x.get("channel_id") == cid}
    g = list(gi.values())
    if not g:
        return "không lấy được danh sách video"
    ok = [i for i, x in gi.items() if x.get("ok")]
    if not ok:
        c = collections.Counter(r for x in g for r in (x.get("reasons") or ["?"]))
        return "không video nào qua cổng (" + ", ".join(f"{k} {v}" for k, v in c.most_common(2)) + ")"
    f = [i for i in ok if (st["fetched"].get(i) or {}).get("ok")]
    if not f:
        return "có video qua cổng nhưng không nằm trong kế hoạch tải (quá dài / có cờ loại) hoặc tải lỗi"
    p = [i for i in f if (st["probed"].get(i) or {}).get("ok")]
    if not p:
        c = collections.Counter(r for i in f for r in ((st["probed"].get(i) or {}).get("reasons") or ["chưa kiểm định dạng"]))
        return "tệp tải về bị loại ở kiểm định dạng (" + ", ".join(f"{k} {v}" for k, v in c.most_common(2)) + ")"
    fl = [i for i in p if (st["filtered"].get(i) or {}).get("ok")]
    if not fl:
        c = collections.Counter(r for i in p for r in ((st["filtered"].get(i) or {}).get("reasons") or ["chưa lọc"]))
        return "bị bộ lọc nội dung loại (" + ", ".join(f"{k} {v}" for k, v in c.most_common(2)) + ")"
    if any(i in st["trung"] for i in fl) and all(i in st["trung"] for i in fl):
        return "trùng nội dung với tệp đã có"
    return "không đoạn nào qua lọc host (ít từ / lệch ngôn ngữ / thiếu đoạn lời đủ dài)"


def chay(args: list[str]) -> tuple[int, str]:
    r = subprocess.run([sys.executable, *args], cwd=BASE, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       stdin=subprocess.DEVNULL, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    dong = [x for x in (r.stdout + r.stderr).splitlines() if x.strip() and "warn" not in x.lower()]
    return r.returncode, "\n".join(dong[-12:])


def bang_kenh(tk: Mapping[str, Any], kenh: Mapping[str, dict]) -> list[str]:
    cid2 = {}
    for nhom, g in tk["nhom"].items():
        for c in g["kenh"]:
            cid2[c] = (nhom, g)
    dong = ["| Kênh | Mã kênh | Đăng ký (27/11) | Loại | Nhóm | Fold | Tệp | Video | Lý do chọn |", "|---|---|---|---|---|---|---|---|---|"]
    for c, (nhom, g) in sorted(cid2.items(), key=lambda x: (x[1][1]["fold_nguoi_noi"], x[1][0], x[0])):
        k = kenh.get(c, {})
        rieng = "" if nhom == f"yt:{c}" else f"`{nhom}`"
        dong.append(f"| {k.get('channel_name', '?')} | `{c}` | {k.get('dang_ky', '?')} | {k.get('pool', '?')} | {rieng or 'riêng'} | "
                    f"{g['fold_nguoi_noi']} | {g['tep']} | {len(g['video'])} | {k.get('notes', '')} |")
    return dong


def selftest() -> None:
    st = {"gated": {"a": {"channel_id": "K", "ok": False, "reasons": ["license_not_cc"]},
                    "b": {"channel_id": "L", "ok": True}, "c": {"channel_id": "M", "ok": True}, "d": {"channel_id": "N", "ok": True}},
          "fetched": {"c": {"ok": True}, "d": {"ok": True}}, "probed": {"c": {"ok": False, "reasons": ["bitrate_lt_64k"]}, "d": {"ok": True}},
          "filtered": {"d": {"ok": False, "reasons": ["too_many_cuts"]}}, "trung": {}}
    assert ly_do_vang("Z", st).startswith("không lấy được")
    assert "license_not_cc" in ly_do_vang("K", st)
    assert "kế hoạch tải" in ly_do_vang("L", st)
    assert "bitrate_lt_64k" in ly_do_vang("M", st)
    assert "too_many_cuts" in ly_do_vang("N", st)
    tk = {"nhom": {"yt:K": {"kenh": ["K"], "fold_nguoi_noi": 2, "tep": 3, "video": ["v"]}}}
    b = bang_kenh(tk, {"K": {"channel_name": "Ten", "dang_ky": "120", "pool": "lecture", "notes": "ly do"}})
    assert len(b) == 3 and "| Ten | `K` | 120 | lecture | riêng | 2 | 3 | 1 | ly do |" == b[2]
    print("selftest dat")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:] == ["selftest"]:
        selftest()
        return 0
    import chi_kenh_moi as M
    from v6.scrape import gate as G
    from v6.scrape import util as U
    with open(os.path.join(BO, "thong_ke.json"), encoding="utf-8") as fh:
        tk = json.load(fh)
    with open(os.path.join(U.META, "p2x_qc_dedup.json"), encoding="utf-8") as fh:
        dd = json.load(fh)
    with open(os.path.join(U.SCRAPE, "p2x_hosts_vi", "hosts_stats.json"), encoding="utf-8") as fh:
        hs = json.load(fh)
    kenh = doc_kenh()
    M.thu_hep(set(kenh))
    st = {"gated": G.current(), "fetched": U.latest_by(U.read_jsonl(U.FETCHED)), "probed": U.latest_by(U.read_jsonl(U.PROBED)),
          "filtered": U.latest_by(U.read_jsonl(U.FILTERED)), "trung": dd.get("bo") or {}}
    co = {c for g in tk["nhom"].values() for c in g["kenh"]}
    vang = {c: ly_do_vang(c, st) for c in sorted(set(kenh) - co)}
    tai = [r for r in st["fetched"].values() if r.get("channel_id") in kenh and r.get("ok")]
    rc1, out1 = chay(["-m", "v6.data.kiem_bo", os.path.join(BO, "manifest.json"), "--moi"])
    rc2, out2 = chay(["-m", "v6.data.lockbox", "check", os.path.join(BO, "manifest.json")])
    ver = sorted({str(r.get("downloader")) for r in tai})
    L = [
        "# p2x_caovi — ghi âm thật tiếng Việt cào thêm (chỉ bản gốc, nhãn 01 «có khả năng»)", "",
        f"**Ai làm:** P2 (Nhật) · **Ngày:** 27–29/11/2026 · **Số tệp:** {tk['so_tep']} · **Nhóm kênh (người nói):** {tk['so_nhom']} · "
        f"**Video:** {tk['so_video']} · **Thời lượng:** {tk['gio']} giờ", "",
        "## Dùng để làm gì", "",
        "Mở rộng phần ghi âm thật tiếng Việt ngoài đời (bộ `scrapevi` chỉ có 8 nhóm kênh) để đo vu oan trên bản ghi thật, làm kho phân vị "
        "tệp thật và làm nguồn âm cứng. Bộ này **không thay** `scrapevi`: mã tệp khác (`p2x_caovi_nguyen_ban_NNNN`), thư mục khác, "
        "không có bản sửa (02 / 03).", "",
        "## Nguồn và giấy phép", "",
        f"- YouTube, chỉ kênh **không chuyên** (dưới 10 nghìn người đăng ký lúc chọn, chủ kênh tự ghi, người lớn nói tự nhiên); "
        f"{len(kenh)} kênh được chọn, {len(co)} kênh có tệp trong bộ.",
        "- Giấy phép kiểm **từng video** bằng cổng của chuỗi cào: "
        + "; ".join(f"{k}: {v} tệp" for k, v in tk["giay_phep"].items()) + ".",
        "- Không cookie, không đăng nhập; chỉ tải luồng âm thanh gốc (Opus / AAC), không mã hoá lại.",
        "- Đã loại trước khi tải: kênh thuộc tập khoá (`crc32('yt:<kênh>') % 5 == 0`), kênh trên 10 nghìn đăng ký, kênh chính thức của "
        "tổ chức lớn / đài truyền hình, tôn giáo, trẻ em, lớp phổ thông, nhạc, truyện đọc, kênh đăng lại của người khác.",
        "- Không nhái giọng người trong dữ liệu cào; chỉ dùng nội bộ, không phát tán.", "",
        "## Cách làm", "",
        "Đi đúng chuỗi cào `v6/scrape` (không sửa mã chuỗi), giới hạn về các kênh mới bằng lớp bọc ở `lanes/P2/cao/`:", "",
        "| Bước | Lệnh | Ghi chú |", "|---|---|---|",
        "| Tìm kênh | `discover search` (16 truy vấn CC) → `lanes/P2/cao/goi_y_kenh.py` | lý do chọn từng kênh: `lanes/P2/cao/kenh_chon_2711a.tsv`, `kenh_chon_2711b.tsv` |",
        "| Khám phá | `lanes/P2/cao/kham_pha.sh 6` | tối đa 6 video / kênh, ưu tiên video đã thấy trong tìm kiếm CC |",
        f"| Tải | `lanes/P2/cao/tai.sh 2 3 10800`; lượt bổ sung 29/11 cho kênh chưa có tệp qua lọc: "
        f"`P2_CHI_KENH=lanes/P2/cao/kenh_thieu_2811.txt RATE=1M RETRY=1 tai.sh 4 5 10800` | tối đa 2 video / kênh (lượt bổ sung 4), "
        f"mỗi video ≤ 3 giờ; {len(tai)} tệp; {', '.join(ver)} |",
        "| Kiểm định dạng, lọc nội dung | `v6.scrape.probe`, `v6.scrape.filter` | lời nói, băng thông, nhạc, số người nói, vết cắt |",
        "| Cắt đoạn | `v6.scrape.segment --max-std 30 --max-long 3` | đoạn 5–20 giây và 30–120 giây |",
        "| Nhận dạng lời, ngôn ngữ | `v6.scrape.align`, `v6.scrape.lid` (GPU, fp32) | wav2vec2 tiếng Việt; Whisper-small, ngưỡng 0,9 |",
        "| Gom giọng nói | `v6.scrape.spk_cluster` (GPU) → `data/scrape/meta/p2x_spk_groups.json` | trên mọi kênh tiếng Việt, cũ lẫn mới |",
        "| Trùng lặp | `lanes/P2/cao/dung_bo.py trung_lap` | giữa video mới, với host `scrapevi` và host tự nhiên |",
        f"| Host | `lanes/P2/cao/dung_bo.py host` | cùng hàm lọc `hosts.build_rows`; ≤ {hs.get('max_hours_group')} giờ / nhóm |",
        "| Bộ | `lanes/P2/cao/dung_bo.py bo --per-video 6 --seed 0` | tối đa 6 tệp / video, cắt nguyên đoạn, không xử lý |", "",
        f"Host chuẩn: {hs['std']['n']} đoạn, {hs['std']['hours']} giờ, {hs['std']['groups']} nhóm (`data/scrape/p2x_hosts_vi/hosts.jsonl`). "
        f"Host dài 30–120 giây: {hs['long']['n']} đoạn, {hs['long']['hours']} giờ, {hs['long']['groups']} nhóm "
        "(`data/scrape/p2x_hosts_long_vi/hosts.jsonl`). Tệp wav của host nằm chung thư mục với host cũ: `data/scrape/hosts_vi/yt/`, "
        "`data/scrape/hosts_long_vi/yt/`.", "",
        f"Đoạn bị loại ở bước host chuẩn: {hs['std']['dropped'] or 'không'}. Video bị bỏ vì trùng: {len(dd.get('bo') or {})}. "
        f"Kênh mới bị gộp do trùng giọng: {len(hs.get('spk') or {})}.", "",
        "## Số tệp theo fold", "",
        "Nhóm = kênh (`meta.person = yt:<mã kênh>`), trừ khi bước gom giọng gộp kênh. Fold hệ thống dùng khi chấm là "
        "`crc32(meta.person) % 5`; fold 0 không có vì kênh fold 0 là tập khoá.", "",
        "| Fold người nói | " + " | ".join(str(k) for k in tk["tep_theo_fold_nguoi_noi"]) + " |",
        "|---|" + "---|" * len(tk["tep_theo_fold_nguoi_noi"]),
        "| Số tệp | " + " | ".join(str(v) for v in tk["tep_theo_fold_nguoi_noi"].values()) + " |",
        "| Số nhóm | " + " | ".join(str(tk["nhom_theo_fold_nguoi_noi"].get(k, 0)) for k in tk["tep_theo_fold_nguoi_noi"]) + " |", "",
        "Loại bản ghi (bộ lọc tự gán): " + ", ".join(f"{k} {v}" for k, v in sorted(tk["pool"].items(), key=lambda x: -x[1])) + ".", "",
        "## Luật dùng", "",
        "- Đây là dữ liệu cào: **tập kiểm thử của cả nhóm**. Muốn dùng để học / làm âm cứng thì chia theo fold nhóm kênh ở trên; "
        "mô hình fold k chỉ học phần fold ≠ k.",
        "- Nhãn 01 là «có khả năng»: không có đáp án chắc chắn rằng chủ kênh chưa chỉnh sửa. Bộ lọc vết cắt của chuỗi bắt đúng 0,90 "
        "nhưng chỉ bắt được 0,10.",
        "- Gỡ tệp = chuyển vào `_quarantine`, không xoá.", "",
        "## Đã kiểm", "",
        f"- `python -m v6.data.kiem_bo data_labels/v6/p2x_caovi/manifest.json --moi` → mã thoát {rc1}", "", "```", out1, "```", "",
        f"- `python -m v6.data.lockbox check data_labels/v6/p2x_caovi/manifest.json` → mã thoát {rc2}", "", "```", out2, "```", "",
        "- **Chưa nghe tay.** Chưa có người nghe mẫu xác nhận «chưa biên tập».",
        "- Kiểm trùng lặp với tệp gốc cũ **không làm được trên máy này** (gói P2 không kèm tệp gốc và đường bao của video cũ); "
        "chỉ đối chiếu được với các đoạn host cũ còn wav.", "",
        "## Điều nhóm trưởng cần biết", "",
        "- Các kênh mới đã nằm trong `data/scrape/channels_whitelist.tsv` và các tệp trạng thái chung. Nếu chạy lại "
        "`v6.scrape.hosts` / `v6.scrape.build_sets`, chúng sẽ bị gộp vào `scrapevi` và trùng với bộ này — chọn một trong hai.",
        "- Một số kênh là kênh công ty / trung tâm nhỏ (dưới 10 nghìn đăng ký) đăng bản ghi hội thảo thô; ghi chú «kenh cong ty» / "
        "«chinh don vi» trong bảng dưới. Nhóm trưởng có quyền gạch.", "",
        "## Kênh có tệp trong bộ", "", *bang_kenh(tk, kenh), "",
        f"## Kênh đã chọn nhưng không có tệp ({len(vang)})", "", "| Kênh | Mã kênh | Vì sao |", "|---|---|---|",
        *[f"| {kenh[c].get('channel_name', '?')} | `{c}` | {why} |" for c, why in vang.items()], "",
    ]
    with open(os.path.join(BO, "README.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L))
    print(f"the bo -> {os.path.join(BO, 'README.md')}; kiem_bo rc={rc1}, lockbox rc={rc2}; {len(co)} kenh co tep, {len(vang)} kenh vang")
    return 0 if rc1 == 0 and rc2 == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
