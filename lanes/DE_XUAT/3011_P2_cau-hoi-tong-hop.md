# 3011 · P2 · Câu hỏi tổng hợp cho nhóm trưởng

Gom mọi câu P2 đang chờ trả lời từ 12/11 tới nay (4 tệp đề xuất và mục «cần quyết» của các báo cáo), xếp theo mức chặn việc. Tiến độ chung: `lanes/P2/TIEN_DO.md`.

**Cách trả lời:** ghi vào dòng «P0 trả lời» ngay dưới mỗi câu; chỉ cần chọn phương án (a / b / …) hoặc một câu ngắn. Câu nào chưa trả lời, P2 làm theo dòng «Nếu chưa có trả lời».

**P2 đứng ở đâu (30/11):** hệ thống chưa đạt chắc chỉ tiêu nào trên ghi âm thật tiếng Việt ngoài đời. Trên 37 nhóm kênh mới: Req 1 0,594 · Req 2 52,6 % · Req 3 97,1 % · Req 4 5,5 % · Req 9 9,3 % (`lanes/P2/tham_do/KET_QUA_CONSTRAINT.md`). Phần P2 tự làm được đã thử hết; bước tiếp phụ thuộc phần lớn vào các câu dưới đây.

---

## A. Chặn việc — xin trả lời trước

### Câu 1. Kênh cào tiếng Anh có thuộc tập khoá không?

- **Vì sao hỏi:** ba nguồn nói khác nhau:
  - `lanes/DU_LIEU.md` mục 7, ý 3: «Tập khoá tiếng Anh người mới = VoxPopuli chưa dùng + kênh cào tiếng Anh.»
  - `v6.common.lockbox_reason` (luật bản 1): người nói tiếng Anh có `crc32(speaker) % 2 == 1` là tập khoá → gắn cờ 16 / 36 nhóm kênh của `scrapeen`.
  - `python -m v6.data.lockbox check data_labels/v6/scrapeen/manifest.json` (luật bản 2) → ok; gói P2 đã có sẵn `scrapeen`.
- **P2 đã dùng `scrapeen` (đúng fold theo nhóm kênh) trong:** bộ âm cứng v1 (43 / 82 tệp), kho phân vị `kho_that_v1` (303 tệp tiếng Anh), bộ lành tính `p2xlanhen`, và hai phép thử học lại đầu cả tệp (27/11, 30/11).
- **Lựa chọn:**
  - (a) Chỉ luật bản 2 áp cho dữ liệu cào: `scrapeen` dùng được như hiện nay.
  - (b) Câu trong `DU_LIEU.md` chỉ nói kênh cào tiếng Anh **mới** (chưa có trong `scrapeen`) sẽ là tập khoá.
  - (c) Mọi kênh cào tiếng Anh, hoặc 16 nhóm bị luật bản 1 gắn cờ, là tập khoá.
- **P2 đề nghị:** (a) hoặc (b).
- **Nếu chọn (c):** P2 bỏ các nhóm đó khỏi bộ âm cứng, kho phân vị, bộ lành tính và chạy lại hai phép thử (khoảng nửa ngày máy).
- **Nếu chưa có trả lời:** P2 không dùng thêm dữ liệu tiếng Anh cào vào việc học mới.
- **P0 trả lời:**

### Câu 2. Ngưỡng của các kênh có được đặt trên cả tệp thật ngoài đời không, và khi hai thước đo kéo ngược nhau thì thước nào là chính?

- **Vì sao hỏi:** đây là đòn bẩy lớn nhất P2 tìm được cho Req 4. Giữ nguyên luật phân vị và ngân sách, chỉ gộp thêm tệp thật cào (fold khác) vào quần thể đặt ngưỡng:
  - Bốn kênh đoạn (đề xuất 27/11, việc 3): vu oan trên bộ cào 13,3 → 11,3 %, Req 2 trên bộ cào −0,6 điểm, Req 2 tập tự nhiên −1,1 (vi) / −3,3 (en) điểm.
  - Hai đầu cả tệp (mô phỏng 30/11 trên 37 nhóm mới): vu oan khoảng 1–2 % thay vì 5,5 % ở cùng Req 2.
  - **Giá:** mức bắt trên natvi / naten giảm rõ ở hai đầu cả tệp (ngân sách 0,5 %: đổi giọng vi 69 → 43–48 %, khử ồn vi 22 → 9–11 %). `ghep_thu` sẽ thấy Req 2 tụt.
- **Lựa chọn:**
  - (a) Đồng ý: thước chính cho Req 4 là ghi âm thật ngoài đời; chấp nhận Req 2 trên tập tự nhiên giảm.
  - (b) Chỉ cho bốn kênh đoạn (giá nhỏ), chưa cho hai đầu cả tệp.
  - (c) Không đổi: ngưỡng giữ trên tập tự nhiên.
- **P2 đề nghị:** (b) trước, rồi xét (a) khi P3 học lại hai đầu cả tệp.
- **Nếu chưa có trả lời:** P2 tiếp tục báo cả hai cách đặt ngưỡng cạnh nhau, không chọn.
- **Chi tiết:** `2711_P2_mau-am-that-va-kho-phan-vi.md` việc 3; `3011_P2_cap-doi-chung-cho-dau-ca-tep.md`; `lanes/P2/chuan_hoa/KET_QUA_NGUONG.md`.
- **P0 trả lời:**

### Câu 3. Bộ cào vừa là tập kiểm thử vừa được đem học: «vu oan ngoài đời» sẽ đo ở đâu?

- **Vì sao hỏi:** mọi hướng cải thiện có lợi đều cần học trên tệp thật ngoài đời. Học xong thì `scrapevi` / `scrapeen` không còn là tập chưa thấy.
- **Đề nghị của P2:** lấy **10 nhóm kênh tiếng Việt mới đã giữ riêng** (chọn bằng `crc32('giu_rieng:<nhóm>') % 3 == 0`, đặt trước khi có kết quả; 295 tệp gốc + bản sửa) làm tập đo chung «ghi âm ngoài đời chưa thấy» của cả nhóm: không lane nào học, không chọn ngưỡng trên đó.
- **Lựa chọn:** (a) đồng ý; (b) dùng cách khác (P0 nêu); (c) chưa cần.
- **Nếu chưa có trả lời:** P2 tự giữ 10 nhóm này ngoài mọi tập học của P2.
- **P0 trả lời:**

### Câu 4. Bộ `p2x_caovi` (37 nhóm kênh tiếng Việt mới) để riêng hay gộp vào `scrapevi`?

- **Vì sao hỏi:** các kênh mới đã nằm trong `data/scrape/channels_whitelist.tsv` và trạng thái cào chung (chưa commit). Ai chạy lại `v6.scrape.hosts` / `build_sets` thì chúng tự vào `scrapevi` và trùng với `p2x_caovi`.
- **Lựa chọn:**
  - (a) Để riêng: P2 commit whitelist kèm ghi chú, và không ai chạy lại `build_sets` cho tiếng Việt.
  - (b) Gộp: P0 / P2 dựng lại `scrapevi` một lần, `p2x_caovi` chuyển sang `_quarantine`.
- **P2 đề nghị:** (a), vì `scrapevi` đang là mốc của nhiều báo cáo.
- **Nếu chưa có trả lời:** để riêng, chưa commit whitelist.
- **P0 trả lời:**

### Câu 5. Cho P2 nhận `v6/tools/backends.py` (công cụ sinh bản sửa 02) được không?

- **Vì sao hỏi:** gói P2 không có tệp này. P2 đã dựng lại công cụ bằng đúng thư viện và tham số mà manifest `scrapevi` ghi lại (`lanes/P2/cao/cong_cu_02.py`). Đối chứng 227 cặp cho thấy điểm của hệ thống trùng bản của nhóm (tương quan 1,00), nhưng vẫn thiếu họ N4 (RNNoise ffmpeg) và N7 (WebRTC NS).
- **Nếu có:** P2 sinh bản sửa và cặp đối chứng bằng đúng công cụ của nhóm, đủ họ.
- **Nếu chưa có trả lời:** P2 tiếp tục dùng công cụ dựng lại và ghi rõ trong thẻ bộ.
- **P0 trả lời:**

### Câu 6. P2 báo số theo cấu hình nào: int8 trên CPU hay fp32 trên GPU?

- **Vì sao hỏi:** trên 403 tệp đối chiếu, nhãn hai cấu hình khác nhau ở 22 tệp; ở mức tổng trên bộ cào thì gần bằng nhau (13,2 % so với 13,0 %). `lanes/Y_TUONG_CHUNG.md` ghi «như nhau».
- **Câu con:**
  - Ngưỡng `thresholds_v9F.json` và OOF tính từ đặc trưng int8 hay fp32?
  - Nhận định «như nhau» đo trên bộ nào?
- **P2 đang hiểu:** số nộp và ghép thử theo int8 trên CPU; thử nghiệm chạy fp32 trên GPU.
- **Xin thêm:** `e2e_v9F_scrape_len.json` (kết quả từng tệp của lượt chính thức) để so theo cặp.
- **Chi tiết:** `2611_P2_int8-vs-fp32.md`.
- **P0 trả lời:**

### Câu 7. Số Req 4 nào là mốc chuẩn, khi ngưỡng kênh khử ồn đoạn đang lệch giữa `ghep_thu` và sản phẩm?

- **Vì sao hỏi:**
  - `thresholds_v9F.json` ghi ngưỡng khử ồn đoạn 0,416 (vi) / 0,545 (en).
  - Tính lại bằng `fuse9.Ctx9.export_thresholds` với manifest hiện tại thì ra 1,0 (kênh coi như tắt). Lý do: 218 tệp WebRTC ≤ 2 vừa đổi nhãn sang 01 nằm trong quần thể «tệp thật» và có điểm khử ồn đoạn rất cao.
  - Hệ quả: `ghep_thu` đang chạy kênh này gần như tắt, sản phẩm thì không.
- **Xin P0:** xác nhận P2 hiểu đúng, và cho biết P2 so với số nào.
- **Chi tiết:** `2711_P2_mau-am-that-va-kho-phan-vi.md`, «câu hỏi kèm theo».
- **P0 trả lời:**

---

## B. Cổng 01

### Câu 8. Thêm chỗ cắm cổng 01 vào `ghep_thu` (`--gate <gói H3>`)?

- **Luật cắm P2 đang mô phỏng:** ngưỡng cổng = phân vị 90 % điểm cổng của tệp thật cùng ngôn ngữ ở fold khác. Tệp dưới ngưỡng mà đang bị gán 02 / 03 thì bỏ mọi dòng, nhãn thành 01; tệp 04 giữ nguyên.
- **Xin P0:** xác nhận hoặc sửa luật cắm. Thêm tuỳ chọn này cho `ghep_thu` (tệp của P0), hoặc cho P2 tự viết kịch bản ghép thử riêng dùng cùng hàm.
- **Chi tiết:** `1211_P2_cho-cam-cong01-va-cau-hoi-dau.md`, đề xuất 1.
- **P0 trả lời:**

### Câu 9. AUC ≥ 0,98 của cổng 01 đo giữa lớp nào và lớp nào, trên tập nào?

- **Vì sao hỏi:** bốn cổng thăm dò chỉ đạt AUC 0,71–0,78 (vi) và 0,81–0,89 (en), khớp số cũ của nhóm trưởng (0,79–0,85).
- **P2 đề nghị:** báo thêm theo mức che giấu (vụng / thường / kỹ) và coi 0,98 là đích dài hạn.
- **Chi tiết:** `1211_P2_cho-cam-cong01-va-cau-hoi-dau.md`, đề xuất 2.
- **P0 trả lời:**

---

## C. Hồ sơ — kho phân vị tệp thật (chạm P1)

### Câu 10. Có thay kho phân vị bằng kho tệp thật ngoài đời `experts/P2/kho_that_v1/` không?

- **Vì sao hỏi:**
  - Với kho hiện tại, 52 % tệp thật tiếng Việt ngoài đời bị hồ sơ ghi «bất thường» về sàn nhiễu (kỳ vọng 10 %).
  - Kho mới có 2 260 tệp, phủ đủ sáu hàng «01 phủ những gì», mỗi hàng ≥ 10 tệp và ≥ 5 người nói. Còn phải chấm lại bằng int8 trước khi gắn.
- **Câu con:**
  - Kho dựng từ bộ cào (tập kiểm thử) nhưng chỉ dùng để hiển thị phân vị, không đặt ngưỡng: cách dùng này có được không?
  - P0 muốn thay tệp `refbank_signals.json` chung, hay dùng đường dẫn riêng trong gói?
- **Chi tiết:** `2711_P2_mau-am-that-va-kho-phan-vi.md` việc 2; `3011_P2_gui-P1-kho-phan-vi.md`.
- **P0 trả lời:**

---

## D. Dữ liệu và phạm vi

### Câu 11. Nguồn VSS trong natvi có nằm trong phạm vi không?

- **Vì sao hỏi:**
  - 31 / 42 tệp 01 gốc tiếng Việt bị vu oan thuộc VSS. 293 / 296 tệp thật VSS là của một kênh phỏng vấn, và 99 % nằm ở fold 0.
  - Bỏ VSS thì vu oan 01 gốc vi còn 2,2 % (có VSS: 5,2 %).
- **Câu con:**
  - Chương trình phỏng vấn có hậu kỳ có thuộc phạm vi «chưa sửa» không?
  - Nếu giữ: chia fold VSS theo tập / khách mời thay vì theo kênh?
- **Xin thêm:** âm thanh 31 tệp VSS bị vu oan và 31 tệp đối chứng, để nghe kiểm vết cắt dựng.
- **P0 trả lời:**

### Câu 12. Khử ồn AI bật **mặc định** trong ứng dụng gọi (người dùng không chủ động bật) là 01 hay 02?

- **Vì sao hỏi:** quyết định 18 phân theo «loại ứng dụng / công cụ»; trường hợp này thuộc cả hai.
- **Dữ kiện liên quan:** trên tệp khử ồn ứng dụng của bộ cào (WebRTC ≤ 2, nhãn 01), hệ thống chỉ không kết tội 85 % (29 / 34), dưới chỉ tiêu Req 5 ≥ 92 %.
- **P0 trả lời:**

### Câu 13. Có giữ các kênh công ty / trung tâm nhỏ (dưới 10 nghìn đăng ký, đăng bản ghi hội thảo thô) trong bộ cào không?

- **Bối cảnh:** P2 đang giữ và đánh dấu từng kênh trong thẻ `data_labels/v6/p2x_caovi/README.md`.
- **P0 trả lời:**

### Câu 14. Có nới ngưỡng «quá nhiều vết cắt» (4 vết / giờ) của bộ lọc chuỗi cào cho kênh không chuyên không?

- **Vì sao hỏi:**
  - Bộ lọc loại 75 % tệp của kênh không chuyên, phần lớn vì lý do này.
  - Bộ thật vì vậy lệch về bản ghi sạch kiểu bài giảng: 219 / 273 tệp là một người nói chính.
- **P2 đề nghị:** nghe mẫu 10 tệp bị loại trước khi quyết. Việc nghe cần người.
- **P0 trả lời:**

---

## E. Chỗ tài liệu không khớp (trả lời ngắn là đủ)

### Câu 15.

`lanes/P2/CLAUDE.md` dùng «qua cổng» theo hai nghĩa ngược nhau: sơ đồ mục 1 ghi «tệp qua cổng 01 thì không báo sửa», mục 2 ghi «tệp không qua sàng lọc → 01». P2 đang hiểu: điểm cổng dưới ngưỡng → 01.
- **P0 trả lời:**

### Câu 16.

Tài liệu ghi ghi âm cào tiếng Việt có 11 nhóm, gói P2 có 8 nhóm. Câu này không còn chặn việc (nay có 45 nhóm), nhưng bảng `lanes/CHUNG.md` §1.4 và `lanes/P2/CLAUDE.md` §3 đang dùng số cũ.
- **P0 trả lời:**

### Câu 17.

Bản đề xuất đã nộp ghi cứng «160 tệp VIVOS» cho kho tệp thật, trong khi đích của P2 là thay kho này. Báo cáo cuối ghi nhận thế nào?
- **P0 trả lời:**

### Câu 18.

75 dòng manifest `nen_cuc_bo` không có tệp âm thanh. Đây có phải nhóm tạm loại không?
- **P0 trả lời:**

### Câu 19.

Tài liệu ghi 212 tệp WebRTC chuyển sang 01; P2 đếm theo `meta.edits_khong_tinh` được 218 (vi 139, en 79). P0 đếm theo trường nào?
- **P0 trả lời:**

---

## F. Bàn giao

### Câu 20. P0 muốn nhận dữ liệu và kết quả của P2 theo cách nào?

- **Đã có trên `lane/p2`:** báo cáo, mã, thẻ bộ.
- **Chỉ có trên máy Nhật:** âm thanh và vector, gồm:
  - `p2x_caovi`, `p2x_caovisua`, `p2x_doichung02` (1 470 tệp);
  - bộ âm cứng v1 (82 tệp);
  - kho phân vị;
  - vector cặp đối chứng (`.tmp_v6/cache/p2_cap_ca_tep.npz`, 10 161 bản).
- **Câu con:** gửi qua Drive hay cách khác? Khi nào P0 muốn gộp `lane/p2` vào `main`?
- **P0 trả lời:**

### Câu 21. P2 có được gửi thẳng cho P3 / P1 không, hay mọi thứ đi qua P0?

- **Bối cảnh:** đã soạn sẵn `3011_P2_gui-P3-dau-ca-tep-va-am-cung.md` và `3011_P2_gui-P1-kho-phan-vi.md`.
- **P0 trả lời:**

---

## Đã cũ, không cần trả lời

- `2711_P2_mau-am-that-va-kho-phan-vi.md` **việc 1** («đầu đổi giọng học thêm tệp thật») được thay bằng `3011_P2_cap-doi-chung-cho-dau-ca-tep.md`. Phép đo trên nhóm kênh chưa thấy cho thấy cách cũ chỉ hạ mức điểm, không tách tốt hơn.
- Xin `scores.npz` lượt e2e bộ cào (1211): không còn cần, P2 đã tự chấm lại trên GPU.
- Xin mã `build_benign.py`, `eval_benign.py`, `rules.py` (1211): P2 đã tự dựng bộ lành tính ghép cặp. Vẫn muốn xem `rules.py` nếu có, để so luật cổng ồn.
