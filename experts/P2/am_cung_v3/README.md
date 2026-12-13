# Bộ âm cứng v3 (P2)

Tệp thật (nhãn 01) của ghi âm ngoài đời mà hệ thống báo nhầm hoặc chấm sát ngưỡng, kèm dòng báo, kênh sát ngưỡng, fold và vector. Ngày 2026-12-13. Mã: `lanes/P2/am_cung/dung_am_cung_v3.py`.

## Dùng thế nào

- Dữ liệu: `data_labels/v6/p2xamcung3/manifest.json` (H1) + `nguyen_ban/*.wav` (cả tệp, 16 kHz mono). Mọi bản ghi nhãn 01, `edits = []`.
- Vector: `data_labels/v6/p2xamcung3/vector_gop.npz (ids, src, X (N, 6144) = XLS-R gop tang 8 / 12 / 16, co_vector)`.
- `meta.am_cung.loai`: `no` (hệ thống báo nhầm) hoặc `sat_nguong`.
- `meta.am_cung.dong[]` (chỉ loại `no`): `chuyen_gia`, `lane`, `level2`, `pham_vi` (`doan` có `start` / `end` giây; `ca_tep`), `diem`.
- `meta.am_cung.sat_nguong[]`: `chuyen_gia`, `lane`, `diem`, `nguong_F`, `nguong_sat`; kênh đoạn có thêm `kenh_am`, `t_dinh_s` (khung điểm cao nhất).
- `meta.am_cung.nhan_he_thong`: nhãn theo `sp` (ngưỡng sản phẩm hiện có), `tn_hc` (ngưỡng tự nhiên sau câu 7), `max_hc`, `gop_hc` (ngưỡng có tính tệp thật ngoài đời).
- **Luật:** mô hình fold k chỉ học bản ghi am_cung.fold != k; số trên scrape* / p2x_caovi / p2x_caoen sau đó phải chấm bằng định tuyến fold; không học, không chọn ngưỡng trên nhóm giữ riêng.

## Định nghĩa

- **no:** bị gán 02 / 03 ở điểm F theo ngưỡng tự nhiên tính lại sau câu 7 (tn_hc) hoặc theo ngưỡng sản phẩm hiện có (sp).
- **sat_nguong:** không nổ, nhưng điểm một kênh (quy về độ dài tham chiếu như lencal) ≥ ngưỡng tự nhiên ở ngân sách gấp đôi F (f03 0,02 · freg 0,06 · fh 0,01).
- Bỏ ra: 10 nhóm kênh vi + 12 nhóm kênh en giữ riêng (tập đo chung, lanes/P2/nguong_gop/GIU_RIENG.md); p2x_caoen: nhóm có crc32('giu_rieng:<nhom>') % 3 == 0 (cùng luật, chờ P0 chốt đưa bộ vào giu_rieng.BO_GIU); tệp K1 04.
- Cấu hình chấm: GPU fp32; nhãn và điểm giải mã lại từ scores.npz bằng lanes/P2/nguong_gop (khớp nhãn e2e 3 380 / 3 381 tệp); p2x_caoen giải mã lại bằng cùng ngưỡng lưu trong .tmp_v6/cache/p2_nguong_gop.pkl (kiểm: giải mã lại tệp cũ khớp pkl 100 %). Số nộp int8 trên CPU chưa chạy.

## Thống kê

- 319 bản ghi trên {'en': 348, 'vi': 512} tệp thật được xét · nhóm kênh {'vi': 25, 'en': 33}
- Theo (ngôn ngữ, loại): {'vi_sat_nguong': 130, 'en_sat_nguong': 90, 'en_no': 50, 'vi_no': 49}
- Theo bộ gốc: {'p2x_caoen': 74, 'scrapeen': 66, 'p2x_caovi': 52, 'scrapevi': 127}
- Chuyên gia của dòng nổ: {'voi': 36, 'giong': 32, 'den': 16, 'nen': 13, 'ghep': 9, 'xoa': 2}
- Chuyên gia sát ngưỡng: {'den': 91, 'nen': 90, 'giong': 88, 'voi': 64, 'ghep': 13, 'xoa': 10}
- Theo lane (số tệp): {'P3': 302, 'P4': 23}
- Theo fold: {'en_f1': 45, 'en_f2': 25, 'en_f3': 37, 'en_f4': 33, 'vi_f1': 8, 'vi_f2': 70, 'vi_f3': 42, 'vi_f4': 59}
- Nhãn hệ thống: sp {'02': 88, '03': 10, '01': 120, '04': 101} · tn_hc {'02': 86, '03': 11, '01': 121, '04': 101} · max_hc {'02': 70, '03': 10, '01': 134, '04': 105}
- Thiếu vector: 0 bản ghi (`co_vector = False`).
- So với v2: 245 / 245 tệp v2 còn trong v3; 0 tệp không còn; 74 tệp mới, theo bộ gốc {'p2x_caoen': 74}.

## Giới hạn

- Nhãn 01 của bản cào không chắc chắn: một số tệp có thể đã qua hậu kỳ thật. Chưa nghe kiểm từng tệp.
- Điểm GPU fp32; cấu hình phát hành int8 trên CPU đổi nhãn khoảng 7 % tệp ngoài đời (`lanes/P2/nguong_gop/SO_INT8_FP32.md`).
- Tệp `kieu_goc` khác `nguyen_ban` là bản qua khử ồn đơn sơ cả tệp của ứng dụng (WebRTC NS mức ≤ 2, giả lập): nhãn 01.
