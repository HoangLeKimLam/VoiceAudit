# 1211 · P2 · Chỗ cắm cổng 01 trong `ghep_thu`, chỉ tiêu cổng 01, và các câu hỏi sau phiên đầu

Số liệu và cách đo: `lanes/P2/BAO_CAO_1211.md` mục 3. Mọi số là thăm dò trên OOF natvi / naten ở ngân sách 3 %, không dùng tập chấm.

## Đề xuất 1 — Thêm chỗ cắm cổng 01 vào `ghep_thu`

- **Lane / người đề xuất:** P2 / Nhật
- **Muốn đổi gì:** `v6/product/ghep_thu.py` (tệp của P0) nhận thêm một đầu cả tệp làm cổng 01, ví dụ `--gate <gói H3>`, và in Req 1–4 trước / sau khi cắm.
- **Vì sao:** đích của P2 là «Req 4 hệ thống trước / sau khi cắm cổng (ghép thử)», nhưng `ghep_thu` hiện chỉ có `--col` và `--head`. P2 đang mô phỏng bằng kịch bản riêng (`lanes/P2/tham_do/tham_do_cong01.py`), nên số của P2 và của P0 có thể không cùng thước.
- **Luật cắm P2 đang mô phỏng (xin xác nhận hoặc sửa):** ngưỡng cổng = phân vị 90 % điểm cổng của tệp thật cùng ngôn ngữ ở các fold khác; tệp dưới ngưỡng và đang bị gán 02 / 03 → bỏ mọi dòng, nhãn 01; tệp nhãn 04 giữ nguyên.
- **Ghép thử:** chưa có (đây chính là thứ còn thiếu). Số mô phỏng với cổng baseline «max 6 kênh + 3 đầu»: vi Req 4 7,0 → 3,7 %, Req 2 0,388 → 0,244; en Req 4 3,8 → 1,5 %, Req 2 0,552 → 0,422.
- **Ảnh hưởng tới lane khác:** không đổi hành vi khi không truyền `--gate`.
- **Cách quay lại nếu không ổn:** bỏ tuỳ chọn.
- **P0 duyệt:**

## Đề xuất 2 — Làm rõ chỉ tiêu cổng 01 (AUC ≥ 0,98, Req 2 tụt ≤ 5 điểm)

- **Lane / người đề xuất:** P2 / Nhật
- **Muốn đổi gì:** xin định nghĩa chính xác của AUC ≥ 0,98 (phân biệt lớp nào với lớp nào, trên tập nào); nếu là «mọi tệp sửa so với tệp thật» trên natvi / naten thì đề nghị báo thêm theo mức che giấu (vụng / thường / kỹ) và coi 0,98 là đích dài hạn.
- **Vì sao:** bốn cổng thăm dò đạt AUC 0,71–0,78 (vi) và 0,81–0,89 (en); bản tốt nhất làm Req 2 tụt 7,5 điểm (vi) và 4,7 điểm (en). Số cũ của nhóm trưởng cũng ở mức 0,79–0,85 (`lanes/P2/Y_TUONG.md` mục 4). Cổng ở cấp tệp khó tách tốt hơn chính các kênh mà Req 2 mới đạt 0,39 / 0,55.
- **Ghép thử:** chưa có (phụ thuộc đề xuất 1).
- **Ảnh hưởng tới lane khác:** không.
- **Cách quay lại nếu không ổn:** giữ chỉ tiêu cũ.
- **P0 duyệt:**

## Báo để P0 biết — nguồn VSS trong natvi

- Tệp 01 gốc tiếng Việt: vu oan 42/800 = 5,2 %; riêng VSS 31/296 = 10,5 %; **bỏ VSS còn 11/504 = 2,2 %**.
- 293/296 tệp thật VSS thuộc một `person` (`vss:nguyenkhangofficial`), và 1992/2020 tệp VSS của natvi nằm ở fold 0. Mô hình fold 0 gần như không học tệp VSS nào; fold 0 chiếm khoảng 56 % natvi.
- 26/31 ca do kênh xoá lời; rải ở 24/112 tập của chương trình.
- Hệ thống tiếng Việt khi bỏ VSS: Req 4 4,9 %, Req 2 0,352 (có VSS: 7,0 % và 0,388).
- Câu hỏi: VSS có nằm trong phạm vi không (chương trình phỏng vấn có hậu kỳ)? Nếu giữ, P0 có muốn chia fold VSS theo tập / khách mời thay vì theo kênh không? P2 không tự đổi cách chia fold.

## Xin P0 cấp

1. Mã baseline bộ lành tính và luật: `v6/coverage/build_benign.py`, `v6/coverage/eval_benign.py`, `v6/boundary/rules.py` (đã tự đề xuất hướng xong).
2. Âm thanh của 296 tệp thật VSS trong natvi (hoặc ít nhất 31 tệp bị vu oan + 31 tệp đối chứng) để nghe kiểm vết cắt dựng. Danh sách id: chạy `lanes/P2/tham_do/vu_oan_theo_nguon.py`.
3. `scores.npz` từng tệp của lượt e2e trên `scrapevi` / `scrapeen` (lane L), để tách cơ chế vu oan mà không phải chạy lại e2e.

## Câu hỏi còn lại từ bước đọc tài liệu

1. Khử ồn AI bật **mặc định** trong ứng dụng gọi (không phải người dùng chủ động bật): 01 hay 02? Quyết định 18 phân theo «loại ứng dụng / công cụ», trường hợp này rơi vào cả hai.
2. `lanes/P2/CLAUDE.md` dùng chữ «qua cổng» theo hai nghĩa: sơ đồ mục 1 ghi «tệp qua cổng 01 thì không báo sửa», mục 2 ghi «tệp không qua sàng lọc → 01». P2 đang hiểu: điểm cổng dưới ngưỡng → 01.
3. Ghi âm cào tiếng Việt: tài liệu ghi 11 nhóm, gói P2 có 8 nhóm.
4. Bản đề xuất đã nộp ghi cứng «160 tệp VIVOS» cho kho tệp thật, trong khi đích của P2 là thay kho này — ghi nhận thế nào trong báo cáo cuối?
5. 75 dòng manifest không có tệp âm thanh, đều thuộc `nen_cuc_bo` — có phải nhóm tạm loại không?
6. Tài liệu ghi 212 tệp WebRTC chuyển sang 01 và vu oan tệp 01 gốc 5,3 % / 2,6 %; P2 đếm theo `meta.edits_khong_tinh` được 218 tệp (vi 139, en 79) và 5,2 % / 2,5 %. P0 đếm theo trường nào?

## Ghi chú cài đặt (Windows, không có trình biên dịch C++)

`requirements.txt` không cài thẳng được: `deepfense==0.2.2` yêu cầu torch ≤ 2.9 trong khi tệp ghim `torch==2.14.0+cpu`; `webrtcvad==2.0.10` và `Resemblyzer` phải biên dịch. Cách P2 đã cài: bỏ ba gói đó, cài `webrtcvad-wheels`, rồi `pip install --no-deps deepfense==0.2.2 Resemblyzer==0.1.4`. Mọi lệnh kiểm vẫn đạt. P2 không sửa `requirements.txt`.
