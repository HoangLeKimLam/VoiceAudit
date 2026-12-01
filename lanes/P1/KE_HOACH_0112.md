# Kế hoạch trong ngày 01/12/2026: các hàng thiếu dữ liệu / nhãn, và phần còn lại của nhóm «gần đạt»

**Người viết:** Claude, soạn cho Huấn (P1). Luật chọn chốt trong `NHAT_KY_P1.md` mục 2.99 và mục sau.
**Đề xuất đổi hợp đồng** (hàng 12, 13, 14, 16 podcast, 17 trẻ em, 19, 20) nằm riêng ở `DE_XUAT_DOI_HOP_DONG_0112.md`.

---

## 1. Hàng 17 · Kiểu nói: lấp các ô còn thiếu (thì thầm vi / en; hát và la hét tiếng Việt)

**Hiện có:**
- hát và la hét tiếng Anh đã đạt trên test (16/16, 18/18; cảnh báo oan 2/758);
- cấu hình LR đóng băng trong `.tmp_v6/results/kieunoi17/chon.json`.

**Thiếu:** mọi ô tiếng Việt, ô thì thầm cả hai thứ tiếng. Phần «trẻ em» chuyển sang đề xuất tuyên bố giới hạn.

| bước | ai | việc | thời gian | xong khi |
|---|---|---|---|---|
| 1 | Huấn | Tuyển ≥ 5 người vi (nên có ≥ 5 người đọc được cả en), người lớn, có cả nam lẫn nữ. Cấp mã N01…, giữ phiếu đồng ý theo `KICH_BAN_TU_GHI_KIEU_NOI.md` | 30 phút | có danh sách mã |
| 2 | người ghi | Mỗi người ghi 8 tệp (2 đoạn × `thuong` / `thitham` / `hat` / `lahet`), thêm phần en nếu đọc được. Điện thoại, phòng yên tĩnh | 15 phút / người | Huấn nhận đủ tệp |
| 3 | Huấn | Nghe 6 tệp VocalSet `row_spoken` nghi nhãn sai (`.tmp_v6/results/kieunoi17/NGHI_NHAN_17.jsonl`; ca sĩ **đọc** chứ không hát) | 3 phút | ghi xác nhận ra tệp riêng; không sửa `mong_doi` |
| 4 | Huấn | Chốt trước khi chạy: ở ca `hat`, K1 chặn 04 (qua hàng 16) thì tính đúng hay sai cho hàng 17? Đề xuất: **tính đúng**, báo cả hai cách | 1 phút | ghi vào nhật ký |
| 5 | Claude | Đổi về WAV 16 kHz mono; dựng `p1_tughi_kieunoi_v1` (tiền tố id riêng); README; `kiem_bo --moi`, `kiem_bo --tat-ca`, `lockbox check` (khoá theo mã người) | 30 phút | cả ba ĐẠT |
| 6 | Gemini (phiên mới) → Huấn | Phép đo độc lập (luật 3.6): nghe mù một mẫu, trộn tệp `thuong` làm đối chứng. Huấn xác nhận | 30 phút | có tệp xác nhận |
| 7 | Claude | Chạy LR đóng băng + k1moi trên bộ mới, **mở một lần**. Cổng HĐ theo từng ô (vi hát, vi la hét, vi / en thì thầm ≥ 90 %), cảnh báo oan trên `thuong` ≤ 5 % | 20 phút | báo k/n + Wilson, cả hai cách đếm |

- **Mốc thời gian:** nếu tệp về trước 16:00 thì có kết quả khoảng 17:30.
- **Rủi ro biết trước:**
  - LR có thể đang học «phòng thu VocalSet» và nhạy với mức âm (2.81, 2.87). Bộ tự ghi bằng điện thoại sẽ lộ ra điều này. **Không chỉnh lại sau khi thấy số**: trượt thì ghi nhận, rồi sửa trên dev (chuẩn hoá mức trước EfficientAT) và cần bộ test khác.
  - Thì thầm: AudioSet có lớp «Whispering», nhưng LR chưa học ô này. Trượt ô thì thầm là kết quả có thể xảy ra.
- **Muốn cài cần quyết thêm:** EfficientAT đưa vào sản phẩm dạng ONNX (như Silero) hay thêm gói vào `.venv`.

## 2. Phần còn lại của nhóm «gần đạt»

### Hàng 21 · Phòng vang: **ĐẠT** (cổng HĐ trên test mới + bài kiểm dòng 61), đã cài vào `cond.py`
- `p1_vang_v7` (160 tệp, RIR thật BUT chưa dùng): bắt **66/66** (Wilson cận dưới 94,5 %), cảnh báo oan **1/94** = 1,1 %. Mã thật khớp mô phỏng 160/160 quyết định.
- **Bài kiểm dòng 61 (xong 13:25):**
  - T1.x không đi qua `cond.py`, nên không đổi.
  - e2e `e2e_v9F_p1_0112_condX2` so với `e2e_v9F_p1_2911_k1B4`: Req 9 en 3/242, vi 11/510 (**không đổi**); Req 12 494/494; Req 14 911/911. 911/911 tệp cùng `got` / `code` / `k1_stored`.
  - `test_ticket` 39/39, `test_pipeline_modes` 15/15, selftest đạt.
- Trên tệp thật dev, cảnh báo «phòng vang» tăng từ 1/656 lên 30/656 = 4,6 % (vẫn ≤ 5 %). Chưa có phép đo độc lập RT60 cho tệp thật; báo cả hai cách.

### Hàng 15 · Lượng tiếng nói: **trượt sau khi đo độc lập** (12:15), chuyển sang đề xuất
- Brouhaha ∧ whisper xác nhận ít lời rất ít trong số tệp bị chặn:
  - SILa_0.5 chặn oan (cách P1) 26, SILa_0.3 chặn oan 14, so với k1moi 8 → cả hai trượt cổng 2.99 A. Không cài Silero, không mở fold 3–4.
- Nguyên nhân và phương án ở `DE_XUAT_DOI_HOP_DONG_0112.md` §2.8.
  - Đề xuất A («04 khi hai VAD cùng < ngưỡng, một VAD thì cảnh báo») là sửa cách đo, P1 tự quyết được.
  - Nếu Huấn chọn A: chốt luật → chọn trên T1.x + tệp thật dev → mở fold 3–4 một lần. Khoảng 3–4 giờ máy; làm ngày 02/12.

### Hàng 16 · phần nhạc / hát (phần podcast chuyển sang đề xuất)
Muốn cài L16m cần:
- (a) sửa lỗi `_cua_so` (chỉ xem 10 s đầu), rồi học lại trên dev và chấm lại;
- (b) xác nhận 2 tệp thật cùng video `-ITsoNdPCt8` có nhạc thật (đang có trong gói nghe 15: tệp n002);
- (c) chọn cách đưa EfficientAT vào sản phẩm.

Không làm kịp hôm nay nếu còn hàng 15; đề xuất làm ngày 02/12.

## 3. Thứ tự đề xuất cho chiều nay

1. ~~Hàng 15 phần dev~~: xong lúc 12:15, trượt.
2. ~~e2e cho `cond.py` mới (hàng 21)~~: xong 13:25, Req 9 / 12 / 14 không đổi.
3. Trong lúc e2e chạy: Huấn tuyển người và ghi âm hàng 17 (không tốn máy).
4. Sau e2e: dựng và chấm bộ tự ghi hàng 17 khi có tệp. Huấn đọc `DE_XUAT_DOI_HOP_DONG_0112.md` và chọn phương án từng hàng.
