# Bộ âm cứng v1 (P2)

Tệp thật (nhãn 01) của ghi âm cào mà hệ thống hiện tại báo nhầm, kèm dòng báo. Ngày 2026-11-26. Mã: `lanes/P2/am_cung/dung_am_cung.py`.

## Dùng thế nào

- Dữ liệu: `data_labels/v6/p2xamcung/manifest.json` (H1) + `nguyen_ban/*.wav` (cả tệp, 16 kHz mono). Mọi bản ghi nhãn 01, `edits = []`.
- `meta.am_cung.dong[]`: mỗi dòng báo nhầm — `chuyen_gia` (den, voi, nen, giong, ghep, xoa…), `lane`, `level2`, `pham_vi` (`doan` có `start` / `end` giây; `ca_tep`), `diem`, `nguong`.
- `meta.am_cung.lane`: lane nào nên học tệp này. `meta.am_cung.fold`: fold người nói theo nhóm kênh.
- **Luật:** dữ liệu cào là tập kiểm thử của cả nhóm. Mô hình fold k chỉ học bản ghi có `am_cung.fold != k`; sau khi học, số trên `scrape*` phải chấm bằng định tuyến fold.

## Từ đâu ra

- Nguồn: tệp thật (nhãn 01) của scrapevi / scrapeen — bản cào kênh không chuyên, giấy phép mở; chỉ là «01 có khả năng».
- Chấm: `e2e_test` điểm F, có ngưỡng theo độ dài, định tuyến fold; kết quả `e2e_v9F_p2_scrape_gpu`. Tệp thật đã chấm: {'vi': 305, 'en': 317}.
- **Cấu hình chấm: GPU fp32 (lanes/P2/lanh_tinh/chay_gpu.py), khác cấu hình phát hành int8 trên CPU.** GPU fp32 và int8 trên CPU cho nhãn khác nhau trên một phần tệp (`lanes/DE_XUAT/2611_P2_int8-vs-fp32.md`); bộ này chỉ được chấm ở cấu hình ghi trên.
- Các fold không có bản ghi: fold 0 (kênh cào fold 0 là tập khoá, đã gỡ khỏi gói) và những fold không có nhóm kênh nào của ngôn ngữ đó.
- Lấy mọi tệp thật có ít nhất một dòng thao tác trong hồ sơ (kể cả tệp cuối cùng ra 04).

## Thống kê

- 82 bản ghi · {'vi': 39, 'en': 43} · 23 nhóm kênh · nhãn hệ thống gán: {'02': 74, '03': 8}
- Theo chuyên gia (số dòng): {'voi': 32, 'giong': 27, 'den': 21, 'ghep': 6, 'nen': 3, 'xoa': 2}
- Theo lane (số tệp): {'P3': 75, 'P4': 8}
- Theo fold: {'en_f1': 14, 'en_f2': 8, 'en_f3': 16, 'en_f4': 5, 'vi_f2': 14, 'vi_f3': 14, 'vi_f4': 11}
- Nhóm kênh nhiều tệp nhất: {'yt:UCW1dR990N24-wbq2yrM4dqg': 10, 'yt:UCz7HiR3m06mO8r8hiAjfqYQ': 8, 'yt:UCCo3QfNjXnHSjBJVM70OgAQ': 7, 'yt:UC95egG4Say-HvNrlJT_yCXg': 7, 'yt:UCXvJu0l6eQlA0mlnY6smEIA': 5, 'yt:UCEfG-y0cHtoAV6RVe9vntSA': 5}

## Giới hạn

- Nhãn 01 của bản cào không chắc chắn: một số tệp có thể đã qua hậu kỳ thật. Chưa nghe kiểm từng tệp.
- Chỉ có tệp nổ ở điểm vận hành F; tệp sát ngưỡng chưa đưa vào.
- Tệp `kieu_goc` khác `nguyen_ban` là bản đã qua khử ồn đơn sơ của ứng dụng (WebRTC NS mức ≤ 2, giả lập) — nhãn 01 theo quyết định 18.
