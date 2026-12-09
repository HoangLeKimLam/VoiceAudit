# Đề xuất P3 — 22/11/2026: nhãn cũ của `benign/ns3` và trường còn thiếu trong manifest 02

- **Lane / người đề xuất:** P3
- **Muốn đổi gì:** (1) đổi nhãn 60 tệp `data_labels/v6/benign` cấu hình `ns3` (WebRTC NS mức 3) từ 01 sang `02_nen_toan_cuc` cho đúng quyết định 18 (20/10); (2) bổ sung trường còn thiếu trong manifest natvi / naten cho các tệp 02.
- **Vì sao:**
  1. `meta.app_ns_relabel` của 60 tệp này ghi «DECISIONS mục 4 (08/10): khử ồn mặc định của ứng dụng = nhãn 01», đổi ngày 10/10. Quyết định 18 (20/10) và `lanes/PHU_DU_LIEU_5_LANE.md` mục 1.8 chốt WebRTC mức 3 = 02. Lần đổi nhãn 20/10 (971 tệp N7 của natvi / naten) không chạm bộ `benign`, nên 60 tệp `ns3` còn nhãn 01 trong khi 60 tệp `ns2` đúng là 01. Mọi lane học `benign` làm âm cứng sẽ học ngược nhãn.
  2. `PHU_DU_LIEU_5_LANE.md` mục 1.7 và `lanes/P3/DU_LIEU.md` mục 2 đòi ghi công cụ và tham số. Hiện: 400 tệp `giong_cuc_bo` mỗi ngôn ngữ không có `f0_shift_st` / `tool` (chỉ mã họ V1–V6); 312 / 330 đoạn `nen_cuc_bo` chỉ có mã họ N1–N5, không có `tool`. Không có các trường này thì không chia được ô «dịch 2 / 3 / 4 nửa cung», «công cụ đã thấy / giữ kín».
- **Số đo:** P3 đã bỏ 60 tệp `ns3` khỏi tập học (không sửa nhãn): TPR đầu `nen` không đổi, vu oan `nen` vi 0,22 → 0,43 % (+2 tệp) — `lanes/P3/BAO_CAO_2211.md` mục 3. Bảng phủ: `experts/P3/p3_v2/phu_du_lieu_p3.md`.
- **Ghép thử:** không áp dụng (đề xuất dữ liệu).
- **Ảnh hưởng tới lane khác:** lane nào dùng `benign` (P2 âm cứng, P0 học baseline `--with-benign`) cần chạy lại khi đổi nhãn. Bổ sung trường manifest không đổi nhãn.
- **Cách quay lại nếu không ổn:** giữ bản manifest trước khi sửa (như `.tmp_v6/docbak/manifest_truoc_n7_2010/` của lần đổi 20/10).
- **P0 duyệt:**

## Bổ sung (22/11, chiều): số đo thang WebRTC NS trên thư viện thật — cho «thang hai bậc TẠM» của quyết định 18
- Đo trên bộ mới `p3nen` của P3 (`aec_audio_processing` 1.0.1 = WebRTC APM, 400 bản gốc có ồn 10–25 dB): sàn nhiễu hạ trung vị **6 / 12 / 17 / 20 dB** ở mức 0 / 1 / 2 / 3; tiếng nói gần như không đổi (≤ 1 dB).
- Bộ phân loại chỉ dùng đặc trưng vật lý: **NS3 > NS2 trên cùng bản ghi 98 % (vi) / 94 % (en)**, nhưng giữa các bản ghi khác nhau AUC chỉ 0,67 / 0,64 → ở ngân sách 0,25 %, khử ồn cả tệp WebRTC mức 3 gần như không bắt được (1–3 %) mà không có bản tham chiếu. Chi tiết: `lanes/P3/BAO_CAO_2211.md` mục 6, `experts/P3/p3_v3/p3nen_do.md`.
- Đề nghị P0 cân nhắc khi chốt thang: hoặc giữ NS3 = 02 và chấp nhận chỉ tiêu khử ồn cả tệp không đo riêng được phần NS3, hoặc tách chỉ tiêu theo công cụ. P3 không tự đổi nhãn hay chỉ tiêu.
