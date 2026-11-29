# Hướng tiếp cho P4 sau brief 13/11 (Fable, 13/11/2026 08:00)

Chỉ đề xuất: không chạy job, không spawn agent. Trước khi viết, tôi đã đọc `N1112_H32.md`, `N1113_C4H6.md` (vừa có sáng nay), `N1011_K10_NGUONG.md`, và grep các ghi chú cũ để chắc hướng mới chưa từng thử. Xác suất ghi «ước» là phán đoán.

## 0. Số mới sáng nay và ý nghĩa

**Hàng đợi đã rỗng.**

**C4 + H6 gộp** (`N1113_C4H6.md`): hai phần không phá nhau.

| thước | 7a vi | 7b vi | Req 10 ghép vi | Req 10 xoá vi | seed ≥ 0,80 |
|---|---|---|---|---|---|
| tách | 0,802 | 0,428 | 0,683 | 0,309 | 2/3 |
| cuối | **0,789** | 0,421 | 0,662 | 0,302 | 1/3 |

**H32** (thân int8 + đầu FT-4v fp32; `N1112_H32.md`, so với bản int8 toàn bộ, cùng cấu hình 1 seed):

| chỉ tiêu | int8 | H32 | fp |
|---|---|---|---|
| 7a vi | 0,788 | **0,793** (seed −0,004 / +0,008 / +0,009) | 0,798 |
| 7b vi | 0,383 | **0,360** | 0,375 |
| 7b en | 0,544 | **≈ 0,50** | 0,524 |

- H32 lấy lại khoảng nửa phần 7a vi mất vì int8, nhưng làm 7b tụt.
- Nhiều khả năng một phần chênh lệch này là **giả tạo**. Bảng ứng viên của các thành viên dựng trên đỉnh của nền fp. Khi nền đổi (int8 hoặc H32), khoảng 7 % đỉnh ≥ 0,1 không khớp bảng, nên không được thành viên chấm lại. Cột xoá phụ thuộc X0 nhiều nhất nên lệch nhiều nhất.
- Vì vậy chưa nên chọn int8 hay fp32 theo các số này (xem F3).

## 1. Chẩn đoán: điểm nghẽn của 7a vi là đuôi tệp thật, không phải thứ hạng ứng viên

Mọi cải tiến mô hình gần đây đều nâng AUC ứng viên rõ rệt nhưng gần như không chuyển thành 7a:

| cải tiến | lãi ở mức ứng viên (fold 0 hoặc OOF) | lãi 7a vi @ 0,5 % |
|---|---|---|
| đầu BAM cho whisper (M2) | AUC +0,026, AUC đuôi +0,05 | +0,002 |
| trung bình 3 seed thành viên (bag3 / C4) | AUC ≈ +0,005 | +0,004 |
| ZB (Zipformer sạch + tăng cường) | — | +0,004 |
| FT-4v v5a / v5b | AUC +0,006 / +0,009, đuôi +0,02 | chưa chấm (trượt cổng AUC) |

Lý do nằm ở cách đặt ngưỡng. Ngưỡng là phân vị 99,5 % của **điểm max mỗi tệp thật**. Với khoảng 456 tệp thật ở 4 fold còn lại:
- thước cuối («higher») lấy đúng **điểm của tệp thật cao thứ 3**;
- thước hiện hành nội suy giữa tệp thứ 3 và thứ 4.

`N1112_H3_B0.md` cho thấy 8 tệp thật cao nhất có điểm ghép **0,965–0,998**, và gần như cùng một nhóm tệp ở cả 3 seed: vox:id00037 (3 tệp), celeb:id00903 / 00945 / 00961 / 00962, vsasv:id00008. k10 trước đây cũng thấy top-10 trùng 5–7/10 giữa 6 mô hình khác nhau. Vậy đây là sự kiện âm học thật trong tệp, không phải nhiễu mô hình. Giả thuyết chính: vết cắt hậu kỳ của video.

**Hệ quả 1: có trần do nhãn.** Nếu các tệp đó chứa vết cắt thật, thì detector càng tốt, điểm của chúng càng tiến về 1, và ngưỡng càng cao. Thành viên mạnh hơn nâng mối ghép thật, nhưng cũng nâng luôn mấy tệp này. Đó là lý do AUC tăng mà 7a đứng yên.

**Hệ quả 2: đổi thước đo ở bước 0.** AUC ứng viên không phải thước đúng. Từ nay cổng bước 0 nên là **TPR tại điểm vận hành**: tỉ lệ mép ghép thật có điểm vượt tệp thật cao thứ 3 của các fold khác. Đo nhanh bằng `Danh` ở thước cuối, mỗi lần 3 giây.

**Hệ quả 3: bỏ một số hướng.** Không còn trần tốc độ, nhưng không nên tiêu vào backbone lớn hơn, nhiều seed hơn hay TTA. Ba thứ đó đều chỉ cải thiện thứ hạng chung, là thứ đã chứng tỏ không chuyển thành 7a.

## 2. Các hướng, xếp theo giá trị ÷ chi phí

| # | hướng | nhắm vào | chi phí | P(qua cổng), ước |
|---|---|---|---|---|
| **F1** | Thành viên **ngữ cảnh rộng** (cửa sổ 4–8 s thay 1,2 s) + loss đẩy đuôi | 7a vi, Req 10 ghép, sửa tay, một phần xoá | GPU 1–5 giờ tổng | 30 % |
| **F2** | Gửi bộ nghe H3 cho P0 (đã sẵn) | 7a vi +0,02 (trần), Req 10 ghép vi | 0 | 60 % P0 xác nhận ≥ nửa |
| **F3** | Chốt nền chính thức + **dựng lại bảng ứng viên và điểm thành viên trên chính nền đó** | số chính thức đúng; lấy lại phần mất do lệch bảng | GPU chỉ suy luận 1–2 giờ | 70 % lấy lại ≥ 0,003 7a và phần lớn 7b |
| F4 | Trung bình 3 seed **nền** FT-4v, có căn đỉnh | 7a vi +0,003…0,006 | 0 GPU | 35 % |
| F5 | Bộ nhận kênh học được (thay tầng «băng hẹp» đã trượt) | ô kênh gọi / app | CPU + GPU nhỏ | 45 %, nhưng không lật được chỉ tiêu (xem mục 3) |

### F1 — Thành viên ngữ cảnh rộng (hướng mới chính)
**Vì sao giờ mới làm được.** Cửa sổ ±0,6 s (whisper) và ±1,0 s (Zipformer) được chọn vì trần RTF. Trần đã bỏ. Tôi grep thì chưa thấy đợt nào thử cửa sổ > 2 s hay loss theo đuôi.

**Cơ chế: ba thứ mà cửa sổ 1,2 s không thể thấy.**
1. **Đoạn chèn thì «quay lại», vết cắt cảnh thì không.**
   - Thao tác ghép trong phạm vi là chèn hoặc thay một đoạn ≤ 5 s. Sau đoạn chèn, âm thanh trở lại bản gốc.
   - Vết cắt hậu kỳ trong tệp thật là một mối nối đơn, sau đó mức âm và cảnh đổi hẳn. Đo được: nhảy mức 6,9 dB so với 2,9 dB ở mối ghép; đỉnh đơn, cô lập.
   - Thành viên thấy 4–8 s có thể học phân biệt hai loại này. Trong tập học đã có sẵn tệp thật chứa vết cắt như vậy, gắn nhãn âm.
   - Đây là cách duy nhất **tự P4** hạ được đuôi tệp thật mà không cần P0 sửa nhãn, và nó chuyển được sang tập khoá.
2. **Thấy cả hai mép cùng lúc.** Req 10 đòi cả hai mép lệch ≤ 0,5 s, và 2,9 % thao tác đang bị nhầm loại ghép ↔ xoá.
3. **Thấy đoạn lạ khác phiên ghi.** 65–78 % ca sửa tay lấy đoạn chèn từ bản ghi khác. Tín hiệu «lệch phiên ghi» chỉ lộ ra khi so đoạn chèn với phần còn lại của tệp.

**Thiết kế** (chép `a1.py` / `a2z.py` sang tệp mới, không sửa mã cũ). Mỗi biến thể chỉ đổi một thứ:
- **F1a:** whisper A1, `WIN` 0,6 → 2,0 (cửa sổ 4 s). Loss giữ BCE.
- **F1b:** như F1a với `WIN` 4,0 (8 s; tệp ngắn hơn thì lấy cả tệp).
- **F1c:** bản tốt hơn trong hai bản trên + **loss đẩy đuôi**: BCE + 0,5 × trung bình trên các dương của softplus(điểm âm tệp thật cao nhất trong ngân hàng 64 mẫu − điểm dương). Hệ số 0,5 và cỡ ngân hàng 64 đặt trước, không dò.
- **F1d:** Zipformer với `WIN` 1,0 → 3,0, chỉ làm nếu F1a hoặc F1b qua.
- **F1e** (cho sửa tay): bản qua cổng + học thêm `p4_hoc_r4` (1 160 tệp, đã qua `kiem_bo` và `lockbox`).

**Chi phí.** whisper khoảng 3 phút / fold ở 1,2 s, nên 4 s khoảng 10 phút và 8 s khoảng 20 phút mỗi fold. Cả F1a + F1b đủ 5 fold khoảng 2,5 giờ GPU, cộng thời gian tính lại mel trên CPU. Vì rẻ nên bỏ bước fold 0, chạy thẳng 5 fold.

**Cổng** (đặt trước; so với REF 1 seed, cùng 3 seed nền, **ở thước cuối**):
- 7a vi TB ≥ +0,005 và không seed nào < −0,003;
- vu oan ghép tổng ≤ +1;
- 7b vi ≥ −0,01;
- Req 10 ghép vi / en ≥ −0,005.

Qua cổng thì mới làm bag3 của bản rộng. Báo kèm số tệp trong 8 tệp đuôi có điểm giảm, để kiểm cơ chế 1.

**Rủi ro.**
- Ngữ cảnh rộng dễ overfit: khoảng 23 nghìn ứng viên mỗi fold.
- Số tệp thật có vết cắt làm mẫu âm chỉ khoảng vài chục.
- Nếu giả thuyết «vết cắt hậu kỳ» sai thì cơ chế 1 không có tác dụng.

### F2 — Gửi bộ nghe H3 cho P0
- Vẫn là đòn bẩy lớn nhất cho 7a vi: trần +0,024 ở thước hiện hành. Chưa đo ở thước cuối; ở đó ngưỡng đúng bằng một tệp, nên trần có thể lớn hơn.
- Mục 1 cho thêm một lý lẽ để nói với P0: đây không chỉ là chuyện của P4. **Mọi lane có kênh phát hiện mối nối đều bị cùng một trần**, và trần đó siết lại khi mô hình tốt lên.
- Gói đã sẵn: `gui_P0_1211_phan3_nghe_duoi.tar.gz`, khoá `gui_P0_1211_KHOA2_gui_rieng.tar.gz`. Long đang giữ lại chưa gửi.
- F1 và F2 không loại nhau. F1 qua thì không cần F2. F2 được P0 xác nhận thì 7a vi gần như chắc đạt.

### F3 — Chốt nền chính thức, rồi dựng lại ứng viên trên chính nền đó
- Lúc chạy thật, thành viên chấm đỉnh của nền thật (int8 hoặc H32), không phải đỉnh fp như lúc dựng bảng. Vì vậy số int8 và H32 hiện tại đều đang chịu thiệt do lệch bảng, và so sánh 7b giữa chúng không tin được.
- **Đề nghị chọn H32 làm nền chính thức** (đầu FT-4v fp32 trên `hidden_states[0]` int8 của `ctx`). Lý do: nó gần cấu hình phát triển nhất, tức mọi cổng đã đo ở fp gần đúng với nó. Chi phí ước RTF 0,13 khi kèm C4.
- Không đề nghị tự chạy lại cả phần CNN ở fp32: RTF riêng P4 khoảng 0,22, quá nặng so với 0,6 của cả hệ thống.
- **Việc cần làm (GPU chỉ suy luận):** trên nền H32 của 3 seed, dựng lại bảng ứng viên, chấm lại whisper / Zipformer / X0 / X1 trên đỉnh mới, tính lại hằng số gộp, rồi `ghep_thu`.
- **Kỳ vọng:** 7a vi tiến về số fp (0,798 cho 1 seed; C4 khoảng 0,80), và 7b trở lại ít nhất mức fp.
- Đây là việc bắt buộc trước khi đóng gói, nên làm trước cả F1.

### F4 — Trung bình 3 seed nền, có căn đỉnh
- k10 từng trộn logit khung của 2 seed nền và **lỗ −0,018**. Nhưng đó là trung bình thẳng theo khung trên điểm verify vốn rất nhọn: đỉnh hai seed lệch nhau 1 khung là triệt tiêu nhau.
- Bản đúng: với mỗi đỉnh của seed A, lấy max của seed B trong ±2 khung rồi mới trung bình logit.
- Bước 0 chỉ cần CPU: ba cặp (s0+s1, s0+s2, s1+s2) so với TB ba bản đơn, đo bằng `Danh` ở thước cuối. Cổng: Δ 7a vi TB ≥ +0,004 và cả ba cặp đều dương.
- Giá phải trả:
  - RTF nền ×3;
  - mất 3 seed làm lần lặp cho các cổng sau.
  - Vì vậy chỉ dùng như lớp cuối cùng trước khi đóng gói.

### F5 — Bộ nhận kênh
H5 trượt vì bộ ước quá thô: 29 % tệp dev rơi vào tầng «hẹp». Có thể thay bằng bộ phân loại nhỏ trên log-mel, học trên tệp thật ± giả lập kênh (dữ liệu vô hạn, nhãn tự có). **Nhưng chưa nên làm**: xem mục 3, chỉ tiêu nhóm điều kiện không lật được nếu nhóm vang còn đo như hiện nay.

## 3. Từng chỉ tiêu: làm tiếp hay báo bằng bằng chứng

| chỉ tiêu | khuyến nghị | lý do |
|---|---|---|
| **7a vi** | **Dồn sức vào đây.** F3 → F1 → (F4); F2 nếu Long đồng ý gửi | Còn thiếu khoảng 0,011 ở thước cuối. Ước P(đạt) khoảng 35 % nếu chỉ F1 + F3 + F4, khoảng 70 % nếu thêm F2. |
| **Req 10 ghép vi** | Báo bằng bằng chứng; hưởng phụ từ F1 / F2 | Cần recall 0,85 (tương đương 7a 0,87). Ước tới 0,70–0,72. |
| **7b, Req 10 xoá** | **Dừng đốt GPU.** Giữ H6. Báo trần. | Nguồn đề cử dày **không** phải điểm nghẽn: Req 10 xoá đang 0,31 trong khi trần phủ ứng viên 0,71–0,78, tức verify chỉ cứu được khoảng 40 % mốc có ứng viên. Điểm nghẽn là phân biệt một mối nối đơn cùng bản ghi. Thử thêm duy nhất: một biến thể cửa sổ rộng cho thành viên xoá, làm kèm F1d nếu F1 qua. |
| **Sửa tay** | Chỉ F1e; báo kèm KTC | Khó tới 60 % cho vi (ước 10 %). Thêm ca chỉ làm hẹp KTC, không làm tăng tỉ lệ. |
| **Nhóm điều kiện** | **Hỏi P0 một câu về thước**, chưa làm F5 | Chỉ tiêu là «không nhóm nào < 60 %». Vang áp sau khi sửa cho ×0,17, nên trượt bất kể làm gì khác. Vang có sẵn trước khi sửa thì vi đạt cả 3 ô. Đổi định nghĩa là đổi thước, tức thuộc loại việc P0 cho phép hỏi. |

**Nếu Long đồng ý, một tin nhắn cho P0 gồm 3 ý:**
1. **Bộ nghe H3**, kèm lập luận trần do nhãn ở mục 1.
2. **Định nghĩa nhóm vang:** vang áp sau khi sửa về vật lý tương đương phát lại qua loa (ngoài phạm vi). Kèm số `N1112_VANG_TRUOC.md`.
3. **Cách chấm nhóm điều kiện:** tính riêng từng thao tác hay gộp ghép + xoá? Chỉ tiêu «đạt» tính ở dòng tiếng Việt nào: (a) toàn bộ 0,764 hay (b) không VSS?

## 4. Trả lời 5 câu của brief
1. **Tiêu tốc độ vào đâu:** đầu FT-4v fp32 (F3) và ngữ cảnh rộng cho thành viên (F1). Không tiêu vào backbone lớn, thêm seed hay TTA.
2. **Đề cử dày cho xoá:** không nên; điểm nghẽn là phân biệt, không phải phủ. Trần thực tế ước: 7b vi 0,45–0,48, Req 10 xoá vi 0,33–0,38.
3. **Sửa tay:** tín hiệu còn thiếu là «đoạn lạ khác phiên ghi», và nó cần ngữ cảnh rộng (F1e). FT-4v v5a đi đúng chiều nhưng yếu.
4. **Điều kiện:** không ước mù nữa; hỏi P0 về định nghĩa vang trước.
5. **Ưu tiên:** F3 → F1a / F1b → F1c → F4 → đóng gói.
   - Việc phải làm song song để nộp: verify_v1 bản toàn dữ liệu, `score.py` + `card.json`, và phủ dữ liệu (tệp ≥ 5 phút, hai kênh, hội thoại đều đang là 0).
   - Phủ dữ liệu là yêu cầu cứng của P0 và không cần GPU.
