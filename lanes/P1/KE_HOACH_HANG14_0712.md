# Kế hoạch hàng 14 «Nền ≤ 10 % năng lượng» (07/12, chờ Huấn duyệt)

Hợp đồng giữ nguyên: nhạc / TV / loa / tiếng động > 10 % năng lượng → 04 «nền che tiếng nói». Không gộp với hàng 13 (P0 03/12).

## 0. Định nghĩa đo (giữ như v4 / v5)

- Nhãn = `nen_A_pct` = E_A(nền) / (E_A(lời) + E_A(nền)), năng lượng trọng số A trên toàn tệp (`dung_bo_v3`).
- Ca biên: 9 % ≤ nền ≤ 11 %, không chấm.

## 1. Bộ đo đưa vào sản phẩm

- **Đặc trưng:** 960 chiều của EfficientAT. K1 đã tính đặc trưng này cho hàng 16 / 17 (`vaudit/efat.dac_trung`), nên hàng 14 gần như không tốn thêm thời gian chạy (Req 15). Giấy phép MIT.
- **Ứng viên** (so trên dev; mỗi ứng viên báo chặn oan, thả sai và ca dựng):
  - **C1:** hồi quy logistic, nhãn nhị phân nền > 10 %.
  - **C2:** hồi quy ridge trên logit(nền %), rồi so với ngưỡng 10 %.
  - **C0:** DNSMOS BAK (đã trượt ở 2.88). Chỉ làm mốc so sánh.
- **Dữ liệu học / chọn:** `p1_dieukien_v4` fold 0–2 (đã có, nhãn từ tham số trộn), không sinh thêm.
  - Ca nền: 600 tệp `nen_nhac_loa`, nền 1–30 %.
  - Ca âm: `goc` 300 tệp.
  - Ca `snr_*` chỉ dùng nếu provenance có `nen_A_pct`; nếu không thì bỏ.
  - Chia theo người: train fold 0–1, chọn trên fold 2.
- **Luật chọn (chốt trước khi chạy):** lấy ứng viên và ngưỡng có **bắt** cao nhất trên ô nền > 11 % của fold 2, với điều kiện:
  - (a) chặn oan ô nền < 9 % và ô `goc` ≤ 2 %;
  - (b) chặn oan tệp thật dev (`p1_tunhien_v1` fold 0–2) ≤ 2 % ở **mỗi** ngôn ngữ, báo cả hai cách đếm (mục 2).
  - Không ứng viên nào qua thì dừng và báo; không nới điều kiện.

## 2. Phép đo độc lập: HTDemucs (chỉ nghiên cứu, 2.142)

- **Bước 0 (hiệu chuẩn):** chạy trên v4 fold 0–2 `nen_nhac_loa` (biết nhãn) và `goc`.
  - Đo: E_A(drums + bass + other) / E_A(mix) so với `nen_A_pct`.
  - Báo sai số, và độ khớp phía trên / dưới ngưỡng 10 % (bỏ ca biên).
  - Ngưỡng xác nhận chọn ở bước này, trên v4, không chọn trên tệp thật.
- **Dùng:** xác nhận «chặn đúng» theo cách đếm P1 trên tệp thật, **chỉ** với loại nền mà bước 0 cho khớp ≥ 90 %.
- **Giới hạn đã biết:** giọng TV / loa rơi vào `vocals`, nên không xác nhận được. Ô đó tính theo cách đếm nhóm, hoặc Huấn nghe.

## 3. Bộ test mới chưa mở `p1_nen_v1` (cần Huấn duyệt sinh dữ liệu)

- **Lời:** ghi âm thật CC BY từ kênh **chưa bộ nào dùng**. Ứng viên là `p1_tunhien_v2` fold 3–4; sẽ kiểm bằng `KENH_DA_DUNG` và lockbox trước khi dựng.
  - Lọc như `p1_v1`: sạch theo Brouhaha, nền DFN A ≤ 3 %, K1 nhận, 1 người.
  - Mỗi kênh tối đa 3 tệp.
- **Nền** (chưa dùng ở v4; v5 đã mở nên tránh đúng các clip v5 đã dùng):
  - nhạc không lời qua RIR (loa phát nhạc): FSD50K eval, các clip v5 chưa dùng;
  - tiếng động: FSD50K eval, sự kiện, bỏ nhãn giọng người;
  - TV / loa có giọng: lời MUSAN chưa dùng + nhạc −10 dB qua RIR (như `lam_nen("tv")`).
- **Mức nền A:**
  - âm (đáp án nhận): 2, 5, 8 %;
  - dương (đáp án 04): 12, 15, 20, 30 %;
  - biên: 9, 10, 11 % (`ca_bien`).
  - Mỗi ô (loại × mức) ≥ 12 tệp và ≥ 5 người, có cả vi lẫn en. Tổng khoảng 290 tệp.
- **Kiểm nhãn:** đo lại `nen_A_pct` trên tệp đầu ra (như `dung_bo_v4 kiem`), cộng HTDemucs trên ô nhạc / tiếng động làm phép đo độc lập (mục 4 luật).
  - Chạy `kiem_bo --moi`, `lockbox check`. Viết `README.md`. Tiền tố id riêng `p1nen1`.
- **Cổng chấm (HĐ):**
  - mỗi ô dương ≥ 90 %, Wilson gộp ≥ 80 %;
  - chặn oan ô âm ≤ 2 %;
  - cảnh báo oan ≤ 5 %.
  - Mở **một lần**, sau khi Huấn duyệt ứng viên chọn ở mục 1.

## 4. Cài vào K1

- Thêm đầu hàng 14 vào `vaudit/efat.py` (npz kèm sha256 trong `tai_mo_hinh_p1.py`), lý do `REASON` «nền che tiếng nói».
- Chạy bộ kiểm dòng 61:
  - bảng T1.x trước / sau;
  - Req 9 natvi / naten;
  - `test_ticket`, `selftest`, `test_pipeline_modes`;
  - so khớp mã thật với mô phỏng trên tệp thật;
  - đo Req 15.

## 5. Máy và rủi ro

- **Máy:** đặc trưng EfficientAT cho khoảng 3 600 tệp v4 fold 0–2 và khoảng 290 tệp test, cộng HTDemucs, tất cả trên GPU. Ước dưới 1 giờ.
- **Rủi ro:**
  - (1) ô TV / loa không có phép đo độc lập;
  - (2) đặc trưng EfficientAT có thể không giữ đủ thông tin mức năng lượng, như từng gặp với XLS-R (2.3 đề xuất 0112). Nếu C1 / C2 trượt ở bước chọn thì dừng và báo;
  - (3) hai tệp `-ITsoNdPCt8` (nhạc chiếm 60–71 %) nay bị L16m chặn với lý do «không phải lời nói». Sau khi cài hàng 14 sẽ kiểm xem lý do có chuyển sang «nền che» không.
