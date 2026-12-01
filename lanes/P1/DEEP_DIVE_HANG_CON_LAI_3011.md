# Deep-dive 30/11: vì sao các hàng Constraint còn trượt, và có mô hình nào làm được không

**Người đọc:** Huấn (P1). **Người soạn:** Claude, tối 30/11/2026.
**Cách làm:** mỗi hàng được truy nguyên bằng tệp thật và số thật (tracer độc lập cho hàng 12, 13, 20; Claude tự đào hàng 19; đối chiếu đề xuất B2–B4 của Gemini). Không đổi ngưỡng hợp đồng nào. Chi tiết và số: NHAT_KY 2.66–2.68.

## 1. Trả lời ngắn

Phần lớn các hàng **không trượt vì thiếu mô hình**. Nguyên nhân chia ba loại:

| Loại nguyên nhân | Hàng | Ý nghĩa |
|---|---|---|
| **Cách đo / định nghĩa / thiết kế phép kiểm** | 12, 13 | 12: «đoạn số 0» không còn tồn tại sau Opus. 13: mẫu số trộn tệp của hàng 14, và điểm X4 đổi theo số luồng CPU. Sửa cách đo / cách đếm, không cần mô hình mới. |
| **Giới hạn mô hình / thông tin** | 19, 20, 14 | Mô hình tốt nhất hiện có lệch đúng ở ranh giới hợp đồng. Cần mô hình hoặc dữ liệu huấn luyện khác loại, không phải chỉnh ngưỡng. |
| **Thiếu dữ liệu kiểm / hợp đồng không đòi dò** | 17, 23, 24 | 17: mô hình có, thiếu dữ liệu kiểm (vi, thì thầm, trẻ em). 23, 24: hợp đồng ghi «không tự kiểm được»; đạt = tuyên bố giới hạn có số đo hệ quả. |

## 2. Từng hàng

### Hàng 12 · Mất tín hiệu: **cách đo** (tracer: `.tmp_v6/results/trace12_3011/TRACE12.md`)
- Mốc `k1moi` 168/192. Lỗi dồn ở `matTH_0.3s_opus24k` 6/24; mp3, aac mỗi ca 21/24.
- **Cơ chế:** chế độ CELT của Opus có bộ lọc chặn DC khoảng 3 Hz, biến đoạn số 0 thành đuôi tắt dần (τ ≈ 53 ms) ở **mọi** bitrate. Chỉ 12/24 tệp Opus còn chuỗi |y| < 3e-5 dài > 0,1 s. Vậy **«đoạn số 0» không còn tồn tại sau Opus**. Về âm học thì vẫn là mất tín hiệu: ≥ 0,1 s ở mức ≤ −70 dBFS trong 24/24 tệp.
- Lỗi phụ ở cách đếm và thiết kế ca:
  - dung sai mốc 0,04 s chỉ bằng khoảng một khung codec;
  - một tệp trượt vì so số thực (`0.04000000000000004 > 0.04`);
  - nhãn không có phép đo độc lập phía đầu ra.
- **Có cách làm được, không cần mô hình:** lọc thông cao 80 Hz trước khi tìm đoạn mất.
  - Thăm dò trên ca đã mở, **không dùng để chọn**: opus bắt 24/24, đúng mốc 23/24.
  - Giá: báo oan 8/240 tệp sạch, mốc hiện tại 1/240.
- **Cần để làm thật:** bộ chọn mới và tệp thật nén lại để đếm báo oan. Gemini B2 đã phác bộ `p1_chon_matTH_v1`: 16 gốc `p1_tunhien_v2` dev × 12 ca. **Cần Huấn duyệt dựng dữ liệu.**

### Hàng 13 · SNR < 10 dB: **thiết kế phép kiểm + nhãn + độ bất định số học** (tracer: `.tmp_v6/results/trace13_3011/TRACE13.md`)
- X4 trên v5 (đã mở, «lạc quan»): bắt rõ 110/140 = 78,6 %, cổng cần 112. (a*) 0,9 %, đạt.
- **Điểm X4 phụ thuộc số luồng CPU.** Cùng ngưỡng 0,528, bắt rõ ra 107 (2 luồng), 110 (4 và 16 luồng), 111 (1 luồng). Điểm một tệp lệch tới 0,34. Phần thiếu 2 tệp nằm gọn trong nhiễu này. **Phải cố định tính toán trước khi cài**, nếu không, máy khác nhau cho quyết định khác nhau.
- **Mẫu số trộn hàng.** 20/140 tệp là `nen_nhac_loa` (lý do «nền che», tức hàng 14). Chỉ tính 120 tệp «ồn quá» thì được 97/120 = 80,8 % ở 16 luồng, nhưng 94/120 ở 2 luồng.
- **Nhãn lệch thước độc lập:** 20/30 tệp sót có Brouhaha đo ≥ 10 dB. X4 bắt 102/112 = 91 % các tệp mà cả nhãn lẫn Brouhaha cùng gọi là ồn.
- **Điểm yếu thật, nhỏ:** ồn ngắt quãng (`ngat_quang`) bắt 7/16, nền nhạc / loa 13/20. Có thể do vector gộp trung bình làm loãng ồn thay đổi theo thời gian; chưa kiểm.
- GTCRN / DFN3 phần dư: loại cho hàng 13. Ghép OR làm báo oan 39 %, và cả hai coi vang là ồn.
- Bước tiếp, chọn trên v4 dev:
  1. cố định số luồng hoặc làm bộ phân loại tất định, rồi dựng lại t;
  2. báo 3 cách đếm: 140 tệp; 120 tệp «ồn quá»; tệp được thước độc lập xác nhận. Đang chạy.

### Hàng 14 · Nền ≤ 10 % năng lượng: **định nghĩa + mô hình + bộ test**
- Trên v5 ca `nen_nhac_loa` (đã lộ): X4 bắt 33/74 = 44,6 %. E2 bắt 50/74 nhưng dựa trên Brouhaha nên không ship được.
- Khó ở định nghĩa: nền là TV / loa **có lời** thì SNR mù coi tiếng nói nền là tín hiệu. Vector XLS-R gộp trung bình còn làm mất thông tin mức.
- Mô hình khả dĩ:
  - **HTDemucs** (đã duyệt tải 2.62; giấy phép gốc chưa kiểm lại): tách nhạc / không phải lời, đo thẳng tỉ lệ năng lượng. Đúng nghĩa hợp đồng cho nền **nhạc**.
  - **DNSMOS P.835 BAK** (Gemini B4): điểm cảm nhận 1–5, phải hiệu chỉnh về mốc 10 % trên v4 dev.
  - Nền **TV / loa có lời**: chưa có mô hình mở nào được kiểm đo đúng «năng lượng nền». Cần tách nguồn tiếng nói rồi chọn nguồn chính; chưa kiểm giấy phép.
- Muốn có số sạch cần **bộ test mới**: v5 hàng nền đã lộ.

### Hàng 17 · Kiểu nói: **thiếu dữ liệu kiểm, không thiếu mô hình**
- Mô hình có: các lớp AudioSet Singing / Whispering / Shout / Yell / Child speech (AST đang chạy trong K1, EfficientAT mn10_as).
- Dữ liệu chỉ có `p1_kieunoi_en_v1` (195 tệp, tiếng Anh: hát VocalSet, la hét AVID, đối chứng). **Không có thì thầm, trẻ em, toàn bộ tiếng Việt** → phải tự ghi theo `KICH_BAN_TU_GHI_KIEU_NOI.md`.
- Đang chạy `k1moi` trên bộ tiếng Anh để có số mốc.

### Hàng 19 · Số người nói: **giới hạn thông tin của tệp ngắn + mô hình**
- SPKgh (WeSpeaker + CAM++ ghép, cửa sổ 1,5 s) mô phỏng trên bộ chọn được 134/156; mốc `k1moi` 58/156.
- Ma trận nhầm, thật → đếm:

  | thật | 1 | 2 | 3 | 4 | 5 | 6 | 7 | bị chặn trước |
  |---|---|---|---|---|---|---|---|---|
  | 1 | 23 | 4 | | | | | | 3 |
  | 2 | 2 | 17 | 11 | | | | | |
  | 3 | | 3 | 12 | 9 | | | | |
  | 4 | | | 5 | 12 | 7 | | | |
  | 5 | | | | 2 | 19 | 2 | 1 | |
  | 6 | | | | 4 | 7 | 8 | 5 | |

- **Cả 19 lỗi nằm đúng hai ranh giới hợp đồng:** 1|2 có 6 tệp, 4|5 có 13 tệp. Lỗi gần như đều là ±1. Đếm đúng tuyệt đối chỉ 58 %.
- Tệp 20 s có 5–6 người thì mỗi người chỉ có 3–4 cửa sổ 1,5 s. Gom cụm không phân biệt chắc được 4 với 5 người.
- Đã thử và loại:
  - pyannote community-1: 94/156, đếm thiếu ở 5–6 người;
  - NME-SC: 52/156;
  - cụm tối thiểu theo tỉ lệ: 127/156.
  - Sortformer tối đa 4 người, nên không dùng được cho ranh giới 4|5.
- **Lỗi mã** (Gemini B1, đã kiểm): thiếu cổng cắt đỉnh S1b, lệch chỉ số khung, cờ «đếm không tin cậy» bị tắt. Đã sửa thành `SPKgh2`, đang chạy trên Colab T4.
- Hướng tiếp không cần ngưỡng mới:
  1. nhúng theo **lượt nói** (cắt ở điểm đổi người của seg-3.0, đoạn 2–4 s) thay vì cửa sổ cố định;
  2. nghe mù khoảng 4 tệp «1 người» bị tách ở mọi ngưỡng (có thể sai nhãn). Cần Huấn mở phiên Gemini A **mới**.

### Hàng 20 · Nói chồng: **giới hạn mô hình** (tracer: `.tmp_v6/results/trace20_3011/TRACE20.md`)
- Nhãn đúng: |A∩B| / |A∪B| trên VAD của nguồn, khớp định nghĩa hợp đồng; dựng lại từ tệp nguồn sai ≤ 0,005 điểm %.
- seg-3.0 sai 8/216, Sortformer sai 6/216. **10/10 tệp sai là cặp cùng giới** (ΔF0 1,3–12,5 Hz). Hai mô hình sai tương quan (r 0,67–0,89).
- Ghép trung bình / max / min: vẫn 6–7 lỗi. Ba tệp en 20 % bị cả hai đo 2,8–8,9 %.
- Theo cổng T: `p1_noichong_v2` qua (Sortformer 119/120). `p1_k1bosung_v1` ca 20 % được 21/24 = 87,5 %, thiếu 1 tệp để chạm 90 %.
- Hướng: một bộ ước lượng có lỗi **độc lập** với diarization. Ví dụ tinh chỉnh seg-3.0 trên hỗn hợp **cùng giới** vi / en, cần dựng dữ liệu nên Huấn phải duyệt. Chọn trên dev; `p1_k1bosung_v1` đã mở.

### Hàng 23, 24 · Cách ghi, tốc độ phát: **hợp đồng không đòi dò**
- K1 xếp hai hàng vào `ALWAYS_UNCHECKED` («không tự kiểm được»). BANG_24 dòng 98: cải thiện là **đo hệ quả để tuyên bố giới hạn có số**.
- Không mô hình nào ước mù được tốc độ phát ±5 % từ giọng nói. Tốc độ nói và cao độ giữa người với người đã chênh hơn mức đó nhiều.
- Hàng 24: `p1_tocdo_v1`. `k1moi` đổi quyết định 5/96 trong ±5 %, cả 5 từ một nguồn: resemblyzer chập chờn «nhiều người». SPKgh (mã lỗi) đổi 15/96. Sẽ đo lại với `SPKgh2`.
- Hàng 23: `p1_cachghi_v1` (100 tệp, đã có). Đang chạy `k1moi` để đo hệ quả ở tầng K1. Hệ quả chính (báo nhầm 02 / 03) nằm ở Product.

> **Cập nhật 01/12 01:30:** kết quả cả đêm và điểm theo cổng HĐ (15/24) nằm ở `lanes/P1/BAO_CAO_0112.md`. Mục 3–4 dưới đây là số lúc ~22:50, giữ nguyên để đối chiếu.

## 3. Điểm lúc ~22:50 và đổi cách đếm

| Cách đếm | Điểm |
|---|---|
| Chính thức (BANG_24 28/11, đúng quyết định) | 13/24: hàng 1–11, 18, 22 |
| Cổng T (2.65), K1 đang cài | 12/24: hàng 5 trượt ở ca `mp3_vbr_q9` (71 %) |
| Cổng T + ứng viên M12b (5), SIL (15), X2-RT60 (21), chưa cài, còn kiểm tệp thật | 15/24; thêm L16m (16) thì 16/24 |

- **Hàng 12, cách đếm P1** (`dem_lai12_3011.py`; luật đặt sau khi thấy số nên báo cả hai cách): `k1moi` từ 168 lên **175/192**. Ca mp3 và aac lên 24/24. **Chỉ còn ca Opus 7/24 chặn**, vẫn trượt.

## 4. Huấn đã quyết (~22:44): duyệt cả 4 hướng (NHAT_KY 2.69, luật chốt trước)
1. **Hàng 12:** hợp đồng có tính Opus không? Hay định nghĩa lại theo âm học, ví dụ «≥ 0,1 s ở mức ≤ X dBFS và thấp hơn lời kề bên ≥ 40 dB»? Có duyệt dựng `p1_chon_matTH_v1` không?
2. **Hàng 20:** có duyệt dựng hỗn hợp cùng giới để tinh chỉnh không?
3. **Hàng 23, 24:** có tính «đạt» khi tuyên bố giới hạn kèm số đo hệ quả không?
4. **Hàng 17:** có tuyển người tự ghi vi / thì thầm không?
5. **Hàng 19:** mở phiên Gemini A mới để nghe mù.
