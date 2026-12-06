# Bộ âm cứng v2 (P2)

Tệp thật (nhãn 01) của ghi âm ngoài đời mà hệ thống báo nhầm hoặc chấm sát ngưỡng, kèm dòng báo, kênh sát ngưỡng, fold và vector. Ngày 2026-12-03. Mã: `lanes/P2/am_cung/dung_am_cung_v2.py`.

## Dùng thế nào

- Dữ liệu: `data_labels/v6/p2xamcung2/manifest.json` (H1) + `nguyen_ban/*.wav` (cả tệp, 16 kHz mono). Mọi bản ghi nhãn 01, `edits = []`.
- Vector: `data_labels/v6/p2xamcung2/vector_gop.npz (ids, src, X (N, 6144) = XLS-R gop tang 8 / 12 / 16, co_vector)`.
- `meta.am_cung.loai`: `no` (hệ thống báo nhầm) hoặc `sat_nguong`.
- `meta.am_cung.dong[]` (chỉ loại `no`): `chuyen_gia`, `lane`, `level2`, `pham_vi` (`doan` có `start` / `end` giây; `ca_tep`), `diem`.
- `meta.am_cung.sat_nguong[]`: `chuyen_gia`, `lane`, `diem`, `nguong_F`, `nguong_sat`; kênh đoạn có thêm `kenh_am`, `t_dinh_s` (khung điểm cao nhất).
- `meta.am_cung.nhan_he_thong`: nhãn theo `sp` (ngưỡng sản phẩm hiện có), `tn_hc` (ngưỡng tự nhiên sau câu 7), `max_hc`, `gop_hc` (ngưỡng có tính tệp thật ngoài đời).
- **Luật:** mô hình fold k chỉ học bản ghi am_cung.fold != k; số trên scrape* / p2x_caovi sau đó phải chấm bằng định tuyến fold; không học, không chọn ngưỡng trên nhóm giữ riêng.

## Định nghĩa

- **no:** bị gán 02 / 03 ở điểm F theo ngưỡng tự nhiên tính lại sau câu 7 (tn_hc) hoặc theo ngưỡng sản phẩm hiện có (sp).
- **sat_nguong:** không nổ, nhưng điểm một kênh (quy về độ dài tham chiếu như lencal) ≥ ngưỡng tự nhiên ở ngân sách gấp đôi F (f03 0,02 · freg 0,06 · fh 0,01).
- Bỏ ra: 10 nhóm kênh vi + 12 nhóm kênh en giữ riêng (tập đo chung, lanes/P2/nguong_gop/GIU_RIENG.md); tệp K1 04.
- Cấu hình chấm: GPU fp32; nhãn và điểm giải mã lại từ scores.npz bằng lanes/P2/nguong_gop (khớp nhãn e2e 3 380 / 3 381 tệp). Số nộp int8 trên CPU chưa chạy.

## Thống kê

- 245 bản ghi trên {'en': 157, 'vi': 512} tệp thật được xét · nhóm kênh {'vi': 25, 'en': 11}
- Theo (ngôn ngữ, loại): {'vi_sat_nguong': 130, 'vi_no': 49, 'en_sat_nguong': 40, 'en_no': 26}
- Theo bộ gốc: {'scrapeen': 66, 'p2x_caovi': 52, 'scrapevi': 127}
- Chuyên gia của dòng nổ: {'giong': 29, 'voi': 23, 'den': 15, 'nen': 7, 'ghep': 5, 'xoa': 1}
- Chuyên gia sát ngưỡng: {'giong': 77, 'den': 73, 'nen': 71, 'voi': 40, 'ghep': 7, 'xoa': 4}
- Theo lane (số tệp): {'P3': 236, 'P4': 11}
- Theo fold: {'en_f1': 18, 'en_f2': 10, 'en_f3': 31, 'en_f4': 7, 'vi_f1': 8, 'vi_f2': 70, 'vi_f3': 42, 'vi_f4': 59}
- Nhãn hệ thống: sp {'03': 6, '02': 69, '01': 86, '04': 84} · tn_hc {'03': 6, '02': 67, '01': 88, '04': 84} · max_hc {'03': 5, '02': 60, '04': 87, '01': 93}
- Thiếu vector: 0 bản ghi (`co_vector = False`).
- So với v1: 65 / 82 tệp v1 còn trong v2; 17 tệp không còn (nhóm giữ riêng hoặc không còn nổ sau câu 7); 180 tệp mới.

## Giới hạn

- Nhãn 01 của bản cào không chắc chắn: một số tệp có thể đã qua hậu kỳ thật. Chưa nghe kiểm từng tệp.
- Điểm GPU fp32; cấu hình phát hành int8 trên CPU đổi nhãn khoảng 7 % tệp ngoài đời (`lanes/P2/nguong_gop/SO_INT8_FP32.md`).
- Tệp `kieu_goc` khác `nguyen_ban` là bản qua khử ồn đơn sơ cả tệp của ứng dụng (WebRTC NS mức ≤ 2, giả lập): nhãn 01.
