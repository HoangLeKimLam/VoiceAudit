# -*- coding: utf-8 -*-
"""Hàng 20 · dữ liệu vòng 2 (Huấn duyệt 12/12 «Duyệt cả 3 phần»; NHAT_KY_P1 2.173). Dùng lại NGUYÊN VĂN bộ dựng ovft_data_3011
(cách trộn, nhãn mặt nạ VAD năng lượng, lọc, F0 pyin, kiểm độc lập); chỉ đổi nguồn / đích / seed / tiền tố và giới hạn số cặp test.

LUẬT CHỐT TRƯỚC (viết trước khi chạy bất cứ thứ gì trên dữ liệu mới):
  * Nguồn: p1_tunhien_v1 (YouTube CC BY, kênh không chuyên, nhãn «01 có khả năng»). Loại kênh đã dùng: p1_noichong_v2/goc.json (30 kênh),
    p1_k1bosung_v1, p1_noichong_v3/goc.json và mọi kênh của p1_tunhien_v2 (hai bộ sau: 0 kênh trùng, giữ làm chốt chặn).
  * Fold theo kênh zlib.crc32('yt:'+channel_id) % 5 (fold 0 = tập khoá, không có trong nguồn): fold 1 → học · fold 2 → dev · fold 3-4 → test.
  * Học: data/p1_train/noichong_ft_v2/train, N_TRAIN = 4 000, seed 1212, id `nft2_tr_*`; công thức trộn giữ như 3011
    (vi 60 % / en 40 %, 70 % cặp cùng giới, đích 10 % = 0 / 90 % ~ U(1, 50) %, cửa sổ ngẫu nhiên 12 s có ≥ 3 s lời).
  * Dev: noichong_ft_v2/dev, id `nft2_dv_*`; cặp cùng giới offset 0 và 1, 6 mức 0 / 5 / 8 / 12 / 20 / 40 %, lọc như 3011
    (nguồn ≥ 4 s lời; mọi mức trong ±2,5 điểm %).
  * Test: data_labels/v6/p1_noichong_v4, tiền tố p1nc4; cặp cùng giới offset 0, cùng lọc; SAU lọc giữ tối đa CAP_TEST = 20 cặp mỗi ngôn ngữ
    theo thứ tự crc32('<kênh a>|<kênh b>') (tất định, không nhìn số đo nào của mô hình). Kênh fold 3-4 không được chọn KHÔNG dùng vào đâu
    (để dành cho bộ test sau). Thiếu cặp thì lấy hết và báo, không nới lọc.
  * Kiểm: `kiem` (dựng lại từ nguồn: toàn bộ test, mẫu 60 / split học-dev), kiem_bo --moi + --tat-ca, lockbox check, README; kiểm phân bố
    tỉ lệ chồng đo theo ô (min / trung vị / max), số tệp / ô ≥ 40, số người nói ≥ 5, có cả vi lẫn en.

  .venv/Scripts/python.exe experts/P1/coverage/ovft_data_1212.py selftest | f0 | train | dev | test | readme | readme_test | kiem [test]
"""
from __future__ import annotations

import collections
import datetime
import json
import os
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ovft_data_3011 as O  # noqa: E402

V6 = os.path.join(O.ROOT, "data_labels", "v6")
O.SRC_BO = os.path.join(V6, "p1_tunhien_v1")
O.OUT_TR = os.path.join(O.ROOT, "data", "p1_train", "noichong_ft_v2")
O.BO_TEST, O.PRE_TEST = "p1_noichong_v4", "p1nc4"
O.OUT_TEST = os.path.join(V6, O.BO_TEST)
O.N_TRAIN, O.SEED = 4000, 1212
O.LOG = os.path.join(O.ROOT, ".tmp_v6", "results", "q1212_ovft.log")
O.TEN_SRC, O.ID_TR, O.SALT = "p1_tunhien_v1", "nft2", "v4"
CAP_TEST = 20

_kenh_goc, _cap_goc = O.kenh_nguon, O.cap_cho


def kenh_nguon() -> dict:
    them = {g["channel_id"] for g in json.load(open(os.path.join(V6, "p1_noichong_v3", "goc.json"), encoding="utf-8"))}
    them |= {m["meta"]["channel_id"] for m in json.load(open(os.path.join(V6, "p1_tunhien_v2", "manifest.json"), encoding="utf-8"))}
    out = _kenh_goc()
    O.log(f"loại thêm (v3 / tunhien_v2): {len(set(out) & them)} kênh trùng")
    return {ch: e for ch, e in out.items() if ch not in them}


def gioi_han(cps: list, n: int) -> list:
    return sorted(cps, key=lambda p: zlib.crc32(f"{p[0]}|{p[1]}".encode()))[:n]


def cap_cho(nguon: dict, f0: dict, phan: str) -> dict:
    out = _cap_goc(nguon, f0, phan)
    if phan != "test":
        return out
    giu = {l: gioi_han(v, CAP_TEST) for l, v in out.items()}
    O.log(f"test: giữ tối đa {CAP_TEST} cặp / ngôn ngữ: {{{', '.join(f'{l}: {len(giu[l])}/{len(v)}' for l, v in out.items())}}}")
    return giu


def the_bo_test() -> None:
    cs, cell = O.thong_ke_test()
    ng = len({x for t in cell.values() for x in t["nguoi"]})
    L = [f"# Thẻ bộ `{O.BO_TEST}`", "",
         "- **Là gì:** bộ TEST mới cho hàng Nói chồng ≤ 10 % (hàng 20, vòng 2; NHAT_KY 2.173): hai kênh YouTube khác nhau, cùng ngôn ngữ, **cặp cùng giới** "
         f"(cùng phía ngưỡng F0 trung vị {O.GEN_HZ:g} Hz, ΔF0 nhỏ). **Chưa mở: chỉ chấm một lần**, sau khi Huấn duyệt cách chọn trên dev. Thay `p1_noichong_v3` (đã mở 11/12).",
         f"- **Ngày dựng:** {datetime.date.today().isoformat()} · **Ai làm:** Huấn (P1) duyệt dựng 12/12; mã `experts/P1/coverage/ovft_data_1212.py` "
         "(gọi `ovft_data_3011.py`) do Claude Code viết.",
         f"- **Cách làm:** `ovft_data_1212.py test` (seed {O.SEED}). Nguồn: `p1_tunhien_v1`, kênh fold 3-4 (`zlib.crc32(base) % 5`, base = `yt:<channel_id>`), "
         "bỏ kênh đã dùng ở `p1_noichong_v2` (30 kênh) / `p1_k1bosung_v1` / `p1_noichong_v3` / `p1_tunhien_v2`. Mỗi kênh một đoạn giữa 12 s (`_nguon/`; "
         "tệp ≥ 12 s chọn tất định theo crc32). Hai nguồn cùng RMS −23 dBFS, trộn như `bo_sung_hang.py` (`tim_lech`). Cùng một cặp ở cả 6 mức. "
         f"**Lọc chốt trước khi chạy mô hình nào:** mỗi nguồn ≥ {O.MIN_LOI_S:g} s lời theo VAD năng lượng; giữ cặp chỉ khi MỌI mức đo trong ±{100 * O.TOL_PP:g} "
         f"điểm % so với đích; sau lọc giữ tối đa {CAP_TEST} cặp / ngôn ngữ theo crc32(`kênh a|kênh b`). Kênh fold 3-4 không được chọn để dành cho bộ test sau.",
         "- **Nguồn + giấy phép:** YouTube Creative Commons Attribution, kênh không chuyên (thẻ `p1_tunhien_v1`). Từng tệp: `provenance.jsonl`.",
         "- **Nguồn nhãn:** tỉ lệ chồng = |A∧B| / |A∨B| là **số đo** trên mặt nạ `k1.speech_mask` (VAD năng lượng, khác phương pháp với mô hình dò) của từng nguồn "
         "trước khi trộn; ghi ở `provenance.jsonl: do_lai.noi_chong_pct_do` và `cases.json: noi_chong_pct_do`. "
         "`mong_doi` = accept khi đo ≤ 10 %, cảnh báo «nói chồng» khi đo > 10 %; không có ca biên (`ca_bien` = false). "
         "Phép đo độc lập (luật P1 §3.6): dựng lại từ tệp nguồn, `ovft_data_1212.py kiem test`.",
         "- **Cờ:** mọi bản ghi `ngoai_pham_vi` (chỉ thử K1, không học / chấm hệ thống).",
         "- **Hạn chế:** lời tự nhiên nhưng hai người không thật sự hội thoại (trộn nhân tạo); nền hai bản ghi cộng lại; mỗi nguồn là đoạn giữa 12 s; "
         "giới tính là proxy F0 (không có nhãn thật); VAD năng lượng có thể tính tiếng thở / nền là lời; chưa nghe tay; `so_nguoi_noi` của nguồn = null. "
         "Nhãn kênh khác nhau không bảo đảm khác người thật.",
         f"- **Số tệp:** {len(cs)} · **số kênh (người nói):** {ng}", "",
         "| ca | đáp án | số tệp | vi | en | số người nói | đo chồng min / trung vị / max (%) |", "|---|---|---|---|---|---|---|"]
    for (ca, md), t in sorted(cell.items(), key=lambda kv: (int(kv[0][0].split(".")[1][:-3]), kv[0][1])):
        v = sorted(t["do"])
        L.append(f"| {ca} | {md} | {t['n']} | {t['vi']} | {t['en']} | {len(t['nguoi'])} | {v[0]:.1f} / {v[len(v) // 2]:.1f} / {v[-1]:.1f} |")
    L += ["", "- **Đã kiểm:** *(điền sau)*"]
    open(os.path.join(O.OUT_TEST, "README.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")


def the_bo_train(man_tr: list, man_dv: list, nguon: dict, f0: dict) -> None:
    def dem(man):
        c = collections.Counter((m["lang"], m["loai_cap"]) for m in man)
        kenh = {l: len({k for m in man if m["lang"] == l for k in (m["kenh_a"], m["kenh_b"])}) for l in ("vi", "en")}
        return dict(c), kenh
    ct, kt = dem(man_tr)
    cd, kd = dem(man_dv)
    L = ["# Thẻ bộ `noichong_ft_v2` (dữ liệu học đầu dò nói chồng, vòng 2)", "",
         "- **Là gì:** hỗn hợp hai người nói để học đầu dò nói chồng của K1 (hàng 20; NHAT_KY 2.173). Dùng CÙNG `noichong_ft_v1` (35 kênh từ `p1_tunhien_v2`). "
         "**KHÔNG nằm trong `data_labels`** (không phải bộ chấm; không nộp).",
         f"- **Ngày dựng:** {datetime.date.today().isoformat()} · mã `experts/P1/coverage/ovft_data_1212.py` (seed {O.SEED}), Claude Code theo lệnh Huấn 12/12.",
         "- **Nguồn + giấy phép:** `p1_tunhien_v1` (YouTube, Creative Commons Attribution, kênh không chuyên), bỏ 30 kênh của `p1_noichong_v2` và kênh `p1_k1bosung_v1`. "
         "Chia theo kênh `zlib.crc32('yt:'+channel_id) % 5`: fold 1 học · fold 2 dev · fold 3-4 dành cho `p1_noichong_v4` (fold 0 = tập khoá, không có trong nguồn).",
         "- **Cách trộn:** giống hệt `noichong_ft_v1` (xem thẻ bộ đó): hai kênh khác nhau cùng ngôn ngữ, RMS −23 dBFS mỗi nguồn, B lệch cho tỉ lệ chồng "
         "(|A∧B|/|A∨B| trên mặt nạ `k1.speech_mask`) gần đích nhất. Học: cửa sổ ngẫu nhiên 12 s (≥ 3 s lời), đích 10 % = 0, 90 % ~ U(1, 50) %, 70 % cặp cùng giới. "
         f"Dev: đoạn giữa 12 s, cặp cùng giới (offset 0 và 1), mức 0 / 5 / 8 / 12 / 20 / 40 %, lọc nguồn ≥ {O.MIN_LOI_S:g} s lời và mọi mức ±{100 * O.TOL_PP:g} điểm %.",
         f"- **Giới tính:** proxy F0 trung vị pyin (`f0_kenh.json`), ngưỡng {O.GEN_HZ:g} Hz; không có nhãn thật.",
         "- **Nhãn:** RTTM hai người (`train.rttm`, `dev.rttm`) = các khoảng mặt nạ `k1.speech_mask` từng nguồn. Đo độc lập: `ovft_data_1212.py kiem`.",
         "- **Hạn chế:** nhãn từ VAD năng lượng (nhiễu: tiếng thở, nền); trộn nhân tạo; chưa nghe tay; `so_nguoi_noi` của nguồn = null.",
         f"- **Số hỗn hợp:** học {len(man_tr)} · dev {len(man_dv)}.",
         f"- **Kênh dùng:** học vi {kt['vi']}, en {kt['en']} · dev vi {kd['vi']}, en {kd['en']}.",
         f"- **Cặp học:** {ct} · **cặp dev:** {cd}", ""]
    open(os.path.join(O.OUT_TR, "README.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")


def selftest() -> None:
    cps = [("a", "b"), ("c", "d"), ("e", "f")]
    assert gioi_han(cps, 2) == gioi_han(list(reversed(cps)), 2) and len(gioi_han(cps, 2)) == 2 and set(gioi_han(cps, 9)) == set(cps)
    assert O.SRC_BO.endswith("p1_tunhien_v1") and O.OUT_TEST.endswith("p1_noichong_v4") and O.ID_TR == "nft2"
    O.selftest()
    print("ovft_data_1212 selftest dat")


O.kenh_nguon, O.cap_cho, O.the_bo_test, O.the_bo_train = kenh_nguon, cap_cho, the_bo_test, the_bo_train

if __name__ == "__main__":
    if sys.argv[1:2] == ["selftest"]:
        sys.stdout.reconfigure(encoding="utf-8")
        selftest()
    else:
        O.main()
