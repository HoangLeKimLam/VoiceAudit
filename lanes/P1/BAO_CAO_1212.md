# Báo cáo tiến độ P1 ngày 12/12/2026: các hàng chưa đạt, hướng xử lý, quy trình dữ liệu

**Người viết:** Claude soạn theo lệnh Huấn (P1), 12/12.
**Ai đọc:** anh em trong nhóm (P0 và các lane), đã biết VoiceAudit nhưng chưa theo dõi chi tiết P1.
**Nhánh:** `lane/p1`. Chi tiết từng bước ở nhật ký P1, mục 2.164–2.180 (nhật ký chỉ để trên máy Huấn).
**Đợt này:** tối 11/12 đến 12/12. Nối tiếp `BAO_CAO_0112.md` §6.5.

---

## 0. Tóm tắt

- **Tổng: đạt 18/24 hàng Constraint** (1–12, 15, 18, 21–24). Số này không đổi so với 07/12.
  - Hàng 16 và 17 đã đạt phần bắt buộc. Hai hàng này đang chờ P0 duyệt câu chữ dòng giới hạn (`DONG_GIOI_HAN_16_17_0612.md`); duyệt xong thì thành **20/24**.
  - **Còn 4 hàng chưa đạt:** 13 (SNR), 14 (nền), 19 (số người nói), 20 (nói chồng).
- **Đợt này thử 7 hướng cho 4 hàng đó.** Chưa hướng nào làm một hàng đạt. Hai hàng tiến gần nhất:
  - **Hàng 13** chỉ còn trượt **một ô**, ô «ồn ngắt quãng»: bắt 34/56 = 61 %, cần ≥ 90 %. Các loại ồn khác đều ≥ 96 %.
  - **Hàng 20** lần đầu qua cổng trên dev (đầu dò 20-D). Mở bộ test `p1_noichong_v3` thì trượt ở phía bắt (79 %).
    - Học lại với nhiều người nói hơn: trượt sát trên dev mới (ô 20 % đạt 89 %, cần 90 %).
    - Đang chạy hướng A: kiểm xem nhãn có bị sai do đoạn nguồn có sẵn giọng thứ hai không.
- **Không cài gì vào sản phẩm** trong đợt này: không sửa `vaudit/`, không có ô nào tụt. Mã mới chỉ nằm trong `experts/P1/coverage/`.
- **Không đổi ngưỡng hàng cứng nào.** Mọi luật chọn đều chốt trong docstring và nhật ký **trước** khi có số.
- **Dữ liệu mới** (Huấn duyệt 12/12):
  - bộ học `noichong_ft_v2`: 4 000 hỗn hợp;
  - dev mới: 168 hỗn hợp;
  - bộ test `p1_noichong_v4`: 240 tệp, 80 kênh, **chưa mở**.

## 1. Cách chấm (đọc trước khi đọc số)

- **Cổng HĐ** (cổng chính). Một hàng đạt khi đồng thời:
  - bắt ≥ 90 % ở **mỗi** ô dương;
  - cận dưới Wilson 95 % của cả hàng ≥ 80 %;
  - chặn oan ≤ 2 %;
  - cảnh báo oan ≤ 5 %.
- **dev / test.** Dữ liệu chia theo kênh YouTube (= người nói), bằng `crc32('yt:'+channel_id) % 5`.
  - Fold 0 là **tập khoá** (lockbox), không bao giờ dùng.
  - Fold 1–2 là học / dev, dùng để chọn.
  - Fold 3–4 là test, chỉ để báo. Mỗi bộ test chỉ mở **một lần**, sau khi Huấn duyệt. Mở rồi thì lần sửa sau phải dựng bộ test mới.
- **«Lạc quan»** là số đo trên bộ đã dùng để chọn, nên cao hơn thực tế.
- **Mọi tỉ lệ** ghi `k/n`, trong ngoặc là khoảng Wilson 95 %.
- **(a\*)** (hàng 13): chặn oan ước trên phân bố SNR của tệp thật. Lý do cần số này: bộ dev dồn dày quanh ngưỡng, nên tỉ lệ thô cao hơn thực tế.
- **Ca biên:** tệp nằm sát ngưỡng, ví dụ chồng 8–12 % ở hàng 20. Ca biên không tính vào cổng.
- **Hai cách đếm.** Ô nào có tranh cãi thì báo cả **cách P1** lẫn **cách nhóm** (baseline).

## 2. Tiến độ từng hàng chưa đạt

### 2.1 Hàng 13 · SNR < 10 dB → 04: **trượt một ô**

- **Giả thuyết:** X4, bộ đo SNR đang có trong sản phẩm, bỏ sót ồn theo đợt. Ước SNR theo cửa sổ trên đặc trưng XLS-R (S7) có thể bù được phần đó.
- **Dữ liệu chấm:**
  - `p1_dieukien_v4`, fold dev, chấm theo kiểu OOF 3 fold theo gốc;
  - tệp thật dev (656 tệp accept), dùng để đo chặn oan;
  - không mở bộ test.

| hướng | đã làm | kết quả trên dev |
|---|---|---|
| 13-A (11/12) | S8 = X4 HOẶC S7, với S7 học trên mọi cửa sổ (trước đây tối đa 4 cửa sổ mỗi tệp) | (a\*) 1,89 %; bắt gộp **350/382 = 91,6 %** (88,4–94,0)<br>`nguoi_noi_1` 52 → **56/59**, đã qua<br>**ngắt quãng 31/56 = 55 %** → trượt |
| 13-B (12/12) | thêm đặc trưng EfficientAT của sản phẩm (S9 logistic; S10 = S8 HOẶC S9) | (a\*) 1,97 %; bắt gộp **355/382 = 92,9 %** (89,9–95,1)<br>5 loại ồn ≥ 96 %<br>**ngắt quãng 34/56 = 61 %** → trượt<br>Đếm cách khác: 21/26 = 81 % và 29/41 = 71 %, vẫn dưới 90 % |

- **Chặn oan tệp thật (cách P1):** vi 7/426, en 4/230, trong giới hạn.
- **Nguyên nhân:** ở ô ngắt quãng, SNR tính trên cả tệp ≤ 5 dB, nhưng phần lớn thời gian lời lại sạch.
  - Mọi bộ đo theo cửa sổ hoặc gộp năng lượng đều thấy «phần lớn sạch», nên ước SNR cao hơn thật.
  - EfficientAT chỉ bắt thêm 3 ca.

### 2.2 Hàng 14 · Nền > 10 % năng lượng → 04: **dừng (Huấn chốt 07/12)**

- **14-A (11/12):** đổi ước SNR của S7 ra tỉ lệ nền %.
  - Không ngưỡng nào khả thi.
  - Muốn chặn oan trên v4 ≤ 2 % thì phải đặt t ≥ 25 %, khi đó chỉ bắt được 63/253 = 25 %.
  - Ở t 10 %: bắt 208/253, nhưng chặn oan v4 24/286, tệp thật vi 36/426.
- **Trước đó (07/12):** bốn họ ứng viên đều trượt:
  - C1 / C2: EfficientAT kết hợp hồi quy;
  - C3: đo vật lý;
  - C4: ghép các bộ trên.

  HTDemucs trượt hiệu chuẩn (khớp 85–90 %), nên không dùng được làm phép đo độc lập.
- **Điểm vướng chính:** khoảng 14 % tệp thật vi có ước nền > 10 %.
  - Tệp thật chỉ mang nhãn «01 có khả năng», nên có thể một phần trong số đó **thật sự có nền > 10 %**.
  - Chưa có phép đo độc lập nào để tách chặn đúng khỏi chặn oan.
- **Bộ test `p1_nen_v1`** (288 tệp) đã dựng, **chưa mở**.

### 2.3 Hàng 19 · Số người nói (2–4 → cảnh báo, > 4 → 04): **trượt**

- **19-A (11/12):** Huấn chốt 07/12 rằng tệp có tiếng cười hoặc giọng chen nghe như nền là ca biên. Chấm lại `p1_nguoi_v1` theo luật đó.
  - Cách P1: chỉ 1 tệp thành ca biên.
  - Cách P1+: 26 tệp thành ca biên.
  - SPKgh2 đếm theo P1+:

    | ô | kết quả |
    |---|---|
    | nhận (1 người) | 22/26 |
    | cảnh báo (2–4 người) | 59/67 |
    | 04 (> 4 người) | 33/37 |
    | tổng | 114/130 = 87,7 % (80,9–92,3) |

    Mọi ô nằm trong khoảng 85–89 %, chưa tới 90 %.
- **Nguyên nhân:** lỗi nằm ở **bộ đếm**, không ở nhãn hay ca khó. Nghe tay 07/12 cho thấy sửa nhãn làm mọi bộ đếm tụt nhẹ.
- **Vướng thêm về tốc độ:** SPKgh2 làm RTF tăng thêm 1,19, vượt ngân sách Req 15. Vì vậy dù đạt độ chính xác cũng không cài được.

### 2.4 Hàng 20 · Nói chồng ≤ 10 % thời lượng lời: **trượt, đang làm hướng A**

- **Cách chấm (2.102):**
  - tệp chồng thật > 12 % phải cảnh báo; < 8 % không được cảnh báo; 8–12 % là ca biên;
  - ô 20 % và ô 40 % mỗi ô ≥ 90 %;
  - cận dưới Wilson phía bắt ≥ 80 %;
  - cảnh báo oan ≤ 5 %.
- **Điểm khó:** cặp hai người **cùng giới**. Cặp khác giới (`p1_noichong_v2`) đã qua từ trước.
- **20-D:** một đầu dò nhỏ (trọng số 3 lớp + MLP) đặt trên đặc trưng XLS-R mà sản phẩm đã tính sẵn cho X4, nên không tốn thêm thời gian chạy đáng kể.

| bước | kết quả |
|---|---|
| 20-D, dev cũ 138 tệp (11/12) | **Qua lần đầu.** Ô 20 % 23/23, bắt 57/58 (Wilson dưới 91 %), cảnh báo oan 1/54. Số gốc seg-3.0 để so: 16/23 và 11/54 |
| CPU int8, đường sản phẩm | Khớp GPU: dev 57/58, oan 1/54; v2 60/60, oan 0/60 |
| Mở test `p1_noichong_v3` (78 tệp, một lần) | **Trượt ở phía bắt:** ô 20 % 10/13, bắt 23/29 = 79 % (Wilson dưới 62 %). Cảnh báo oan tốt: 1/30 |
| Ổn định qua seed 1113 / 1114 | Phía bắt ổn định. Phía oan dao động 1–17/54 giữa các epoch, nghĩa là lệch phân bố người nói (bộ học chỉ có 28 kênh) |
| 20-D vòng 2: thêm 73 kênh học, dev mới 168 tệp (12/12) | **Trượt sát trên dev mới.** t 12 %: ô 20 % **25/28 = 89 %**, bắt 56/64 (Wilson dưới 77 %), oan 1/70. Ở t 11 % phía bắt qua, nhưng oan 4/70 = 5,7 %. **Không mở v4** |

- **Chẩn đoán dev mới:**
  - **Cảnh báo oan** dồn vào 3 cặp có chung kênh vi `OjC7JA`, `8eMfQA`, `-Pat-g`. Ở các cặp này, mô hình ước 7–13 % ngay cả khi tỉ lệ chồng thật là 0 %.
  - **Bỏ sót** dồn vào vài cặp có F0 rất gần nhau hoặc rất thấp.
  - Độ ước thấp vẫn giữ: ước / thật trung bình 0,81, như vòng 1.
- **Tệp thật bị cảnh báo** giảm mạnh: fold 2 vi 8/188, en 2/81. Vòng 1 là 44/426.

**Hướng A (đang chạy, luật chốt 2.179)**

- **Giả thuyết:** nhãn tỉ lệ chồng giả định mỗi đoạn nguồn chỉ có một người. Nguồn nào có sẵn giọng thứ hai thì nhãn thấp hơn thật, và đầu dò bị tính oan.
- **Phép đo 1, seg-3.0, chạy trên mọi nguồn:**
  - dev bị cờ 3/37, trong đó có `OjC7JA` (người thứ hai 2,07 s, chồng 22,7 %);
  - test v4 bị cờ 19/80. Với v4, đây chỉ là kiểm nhãn; chưa chạy đầu dò trên v4.
- **Phép đo 2, Gemini nghe mù:** hai gói, 66 và 67 tệp, mỗi gói trộn 8 đối chứng. **Chờ Huấn mở phiên Gemini mới.**
- **Bước tiếp:**
  1. Huấn nghe tay xác nhận các nguồn bị cờ.
  2. Đếm lại dev theo hai cách: P1 (hỗn hợp có nguồn chứa giọng thứ hai là ca biên) và nhóm (giữ mọi tệp).
  3. Nếu qua dev và v2 thì chạy CPU int8, rồi hỏi Huấn mở v4 một lần. Danh sách nguồn của v4 phải chốt trước khi mở.

## 3. Hướng xử lý sơ bộ (chưa chốt luật, chưa chạy; cần Huấn duyệt từng hướng)

| hàng | hướng đề xuất | vì sao | chi phí |
|---|---|---|---|
| **13** | **Đo theo đợt ồn:** dò các đợt ồn theo khung (năng lượng ngoài mặt nạ lời, hoặc nhãn sự kiện EfficientAT theo khung), cộng năng lượng ồn của các đợt rồi chia cho cả tệp để ra SNR cả tệp, giống hệt định nghĩa của nhãn. Chỉ áp cho tệp có đợt ồn; tệp khác giữ S10 | Bộ đo hiện tại lấy trung bình theo cửa sổ, nên «pha loãng» đợt ồn. Cách này chỉ đổi cách đo, không đổi ngưỡng, và đúng định nghĩa P0 03/12 | rẻ: dùng đặc trưng sẵn có, chạy trên v4 dev. Qua cổng thì phải dựng bộ test ồn mới |
| **14** | (a) Huấn nghe tay một mẫu tệp thật bị ước nền > 10 %, để biết bao nhiêu là chặn đúng<br>(b) Học một bộ tách lời / nền nhỏ trên dữ liệu trộn có giấy phép rõ (lời `p1_tunhien` + nền FSD50K / MUSAN), thay HTDemucs (trọng số giấy phép không rõ) | (a) Nếu phần lớn là chặn đúng, cổng chặn oan theo cách nhóm đang phạt oan bộ đo. Muốn áp cách đếm «phép đo độc lập xác nhận là chặn đúng» (Huấn 24/11) cho hàng nền thì Huấn phải chốt<br>(b) Có trọng số giấy phép rõ mới ship được | (a) khoảng 1 giờ nghe<br>(b) GPU vài giờ, cần duyệt dựng dữ liệu học |
| **19** | Đầu đếm người nói đặt trên đặc trưng XLS-R sẵn có, cùng mô thức với 20-D | Cách này đã giúp hàng 20 qua dev mà gần như không tăng RTF. SPKgh2 thì vướng tốc độ | cần dữ liệu học ghép lượt từ kênh fold 1 (duyệt dựng); GPU ước khoảng 1 giờ (20-D mất 35 phút) |
| **20** | (a) Xong hướng A (đang chạy)<br>(b) Nếu A chưa đủ: hiệu chỉnh độ ước thấp (ước / thật 0,81) bằng một hồi quy học trên bộ học, chọn trên dev<br>(c) Thêm cặp cùng giới F0 gần / F0 thấp vào bộ học | Lỗi còn lại dồn vào vài cặp: (a) xử lý phía oan, (b) và (c) xử lý phía bắt | (a) chờ Gemini và Huấn nghe<br>(b) rẻ<br>(c) cần duyệt dựng |

## 4. Quy trình dữ liệu đánh giá

### 4.1 Luật gốc (P0 `PHU_DU_LIEU_5_LANE.md` và `P1_QUY_TRINH.md`)

- **Nhãn đến từ cách tạo tệp, không đến từ việc nghe.** Ghi âm thật cào về chỉ được nhãn «01 có khả năng» (accept), không gán nhãn 04 bằng tay.
- **Nhãn suy từ tham số dựng phải có ít nhất một phép đo độc lập** trên tệp đầu ra. `kiem_bo` và `lockbox` chỉ kiểm định dạng, không kiểm nhãn đúng hay sai.
- **Một người nói (một kênh) chỉ nằm trong một fold.** Người nói của bộ test không bao giờ xuất hiện trong bộ học.
- **Mỗi ô phủ cần** ≥ 10 tệp, ≥ 5 người nói, có cả vi lẫn en.
- **Không bao giờ xoá dữ liệu.** Muốn gỡ thì chuyển vào `_quarantine/` và ghi lý do vào `LY_DO.jsonl`.
- **Không tạo giọng máy** và không đổi giọng bằng AI trên giọng cào.

### 4.2 Nguồn cào (ghi âm thật)

| bộ | cách cào | quy mô |
|---|---|---|
| `p1_tunhien_v1` (từ 19/11) | `experts/P1/scrape/cao_tunhien.py`: tìm YouTube với bộ lọc Creative Commons, rồi **đọc metadata thật của từng video** và qua cổng `gate()` (chi tiết dưới bảng). Video bị loại vẫn được ghi lại kèm lý do. Tải và cắt bằng `tai_cat.py` | 1 419 đoạn (vi 942, en 477); mỗi kênh ≤ 2 video |
| `p1_tunhien_v2` (24–25/11) | **Gemini đề xuất** danh sách URL (`gemini/UNG_VIEN_CAO_2411.jsonl`). **Claude kiểm metadata thật** (`kiem_ung_vien_gemini.py`), cùng cổng như v1, thêm: 3–40 phút, kênh chưa dùng, ≤ 3 video / kênh. Huấn soát tiêu đề và bỏ 2 video. Gemini không tải và không ghi vào ổ D: | 158 video được duyệt, tải được 156; 486 đoạn (vi 289, en 197), 144 kênh |

**Cổng `gate()`** (áp cho cả hai bộ):
- giấy phép CC BY;
- kênh không chuyên: không tích xanh và ≤ 100 000 người theo dõi;
- không thuộc Phụ lục A, không thuộc tập khoá;
- không phải thể loại nhạc / game / phim / thể thao;
- không có nội dung tôn giáo, trẻ em, trường phổ thông;
- không phải podcast / sách nói / lồng tiếng / truyền hình;
- soát thêm tiêu đề, thẻ và tên kênh.

**Cắt đoạn** (cả hai bộ):
- tải `bestaudio` bằng yt-dlp và giữ nguyên tệp gốc;
- ffmpeg chuyển sang wav 16 kHz mono;
- mỗi video lấy 1 đoạn dài, 1 đoạn vừa và 2 đoạn ngắn, mỗi đoạn là một khúc liền; bỏ 30 s đầu và 30 s cuối.

**Cổng đoạn** chỉ xét dấu vết biên tập và ngôn ngữ:
- chuỗi số 0 ≤ 0,1 s;
- whisper-small xác nhận đúng ngôn ngữ đích ≥ 0,5.

**Không lọc theo điều kiện K1** (ồn, ít lời, …). Nếu lọc, số chặn oan sẽ bị làm đẹp giả.

**Kho mở dùng làm thành phần trộn:**

| kho | giấy phép | dùng cho |
|---|---|---|
| FLEURS vi_vn / en_us | CC BY 4.0 | lời sạch, giọng TV nền, đối chứng một người đọc |
| MUSAN | CC BY / BY-SA / PD; bỏ NC / ND, bỏ thánh ca | ồn, nhạc, giọng nền |
| DEMAND | CC BY 4.0 | ồn môi trường |
| FSD50K eval | CC0 / CC BY theo từng clip | ồn, nhạc không lời; bỏ clip có giọng người |
| RIRS_NOISES | Apache 2.0 | RIR thật, ồn phòng |
| BUT ReverbDB | CC BY 4.0 | RIR thật cho bộ test |
| pyroomacoustics | mô phỏng | RIR mô phỏng |
| VocalSet, AVID | CC BY 4.0 | hát, la hét (hàng 16 / 17) |

Mỗi tệp ghi nguồn và sha256 trong `provenance.jsonl`.

### 4.3 Quy trình gán nhãn

Có ba loại nhãn, và nguồn của từng loại luôn được ghi trong thẻ bộ (`README.md`):

1. **Ghi âm thật, nhãn «01 có khả năng» (accept).**
   - Chỉ dùng để đo **chặn oan / cảnh báo oan** trên phân bố thật.
   - Không làm mốc 01 chắc chắn, vì tệp thật có thể thật sự vi phạm (ví dụ có nền).
2. **Biến đổi có tham số biết trước.**
   - Gốc sạch cộng một thao tác có tham số, ví dụ trộn ồn ở SNR đích.
   - Đáp án (`mong_doi`: accept / cảnh báo / 04 kèm lý do) do hàm `expected()` suy ra theo luật Constraint. **Không gán tay.**
3. **Nghe để xác nhận, không để gán.**
   - Gemini nghe **mù**: mỗi lượt một phiên mới, đối chứng dương và âm trộn lẫn, thứ tự xáo. Nếu Gemini sai quá 1/4 đối chứng thì bỏ gói đó.
   - Kết quả Gemini chỉ là «nghe sơ bộ». Nó thành nhãn người nghe khi **Huấn nghe tay** xác nhận.
   - Kết quả xác nhận ghi ra tệp riêng (`_kiem/`, `KQ_*.jsonl`). **Không sửa `mong_doi`.**

**Phép đo độc lập cho từng loại nhãn** (khác phương pháp với bộ dò đang chấm):

| hàng | nhãn suy từ | phép đo độc lập trên tệp đầu ra | kết quả kiểm |
|---|---|---|---|
| 12 mất tín hiệu | vị trí chèn số 0 `[t0, t1]` rồi nén codec | so với bản gốc cùng codec: năng lượng trong `[t0, t1]` phải giảm ≥ 30 dB | ghi `oracle.dat` trong `cases.json` |
| 13 SNR / 14 nền | SNR / tỉ lệ nền đích, trọng số A | đo lại SNR / nền trên tệp đầu ra | v4: 11/4 800 tệp lệch > 0,3 dB, đều xa ngưỡng<br>v5: 3/820<br>`p1_nen_v1`: 1/288 |
| 21 vang | RT60 đo T20 Schroeder trên RIR, lọc \|T30 − T20\| ≤ 20 % | tương quan Spearman với C50 do Brouhaha đo trên tệp | −0,84 đến −0,91; luật yêu cầu < −0,5 |
| 19 số người | số kênh khác nhau được ghép lượt | VAD năng lượng đo số giây lời của từng người; Gemini + Huấn nghe tay 07/12 | Huấn nghe xác nhận 3 tệp + 36 khúc vênh; khó nằm ở bộ đếm |
| 20 nói chồng | tỉ lệ chồng = \|A∧B\| / \|A∨B\|, đo trên mặt nạ VAD năng lượng `k1.speech_mask` của từng nguồn trước khi trộn | `kiem`: dựng lại từ tệp nguồn, đo lại tỉ lệ (sai lệch ≤ 0,05 điểm) và khớp sha256; **đợt này thêm** seg-3.0 + Gemini kiểm nguồn có giọng thứ hai không | v4 240/240, 0 lỗi; nguồn bị cờ: dev 3/37, v4 19/80 |

### 4.4 Dựng dữ liệu dựa trên metric (ví dụ hàng 20, bộ `p1_noichong_v4`)

1. **Đặt mức theo ngưỡng.**
   - Mỗi hàng có các mức dưới / đúng / trên ngưỡng. Với hàng 20 là 0, 5, 8 % (accept) và 12, 20, 40 % (cảnh báo).
   - Dải sát ngưỡng là ca biên, không chấm.
2. **Chọn nguồn tất định.**
   - Lấy kênh fold 3–4 của `p1_tunhien_v1`, bỏ mọi kênh đã dùng ở bộ khác.
   - Mỗi kênh lấy một đoạn giữa dài 12 s, chọn theo crc32.
   - Ghép cặp cùng giới theo F0 trung vị (đo bằng pyin, ngưỡng 165 Hz). F0 chỉ là proxy cho giới tính, không phải nhãn thật.
3. **Trộn theo metric.**
   - Hai nguồn cùng RMS −23 dBFS.
   - Tìm độ lệch thời gian của B sao cho tỉ lệ chồng **đo được** gần mức đích nhất.
4. **Lọc chốt trước khi chạy bất kỳ mô hình nào.**
   - Mỗi nguồn có ≥ 4 s lời.
   - Một cặp chỉ được giữ khi **mọi** mức đo được nằm trong ± 2,5 điểm % so với đích.
   - Sau lọc, giữ tối đa 20 cặp mỗi ngôn ngữ. Thiếu thì lấy hết và báo, **không nới lọc**.
5. **Kiểm sau dựng.**
   - `kiem` dựng lại từ nguồn để kiểm nhãn.
   - Phân bố tỉ lệ chồng theo ô. Ở v4, ô 12 % đo được 11,8–12,2 %, ô 40 % đo được 38,5–40,5 %.
   - Luật phủ ô.
   - `kiem_bo --moi` và `kiem_bo --tat-ca`: không trùng id, mỗi bộ một tiền tố id.
   - `lockbox check`.
   - Thẻ `README.md` ghi nguồn nhãn, nguồn cào, cách dựng và hạn chế.
6. **Dùng bộ.**
   - Chọn mô hình và ngưỡng chỉ trên dev, theo khoá chốt trước.
   - Test mở một lần, sau khi Huấn duyệt.

Các hàng khác theo cùng khung. Hàng 13 / 14 trộn ồn hoặc nền theo SNR / tỉ lệ năng lượng trọng số A đích. Hàng 21 chập với RIR có RT60 đo được. Hàng 12 chèn số 0 vào giữa lời, tại điểm mà VAD xác nhận ≥ 80 % khung có lời.

### 4.5 Bộ dữ liệu dùng trong đợt này

| bộ | vai trò | trạng thái |
|---|---|---|
| `p1_dieukien_v4` (6 000 tệp) | học / dev cho hàng 13, 14 | đã dùng để chọn |
| `p1_tunhien_v1`, fold dev (656 tệp) | đo chặn oan / cảnh báo oan trên tệp thật | dev |
| `p1_nguoi_v1` (156 tệp) | dev hàng 19 | đã mở (lạc quan) |
| `noichong_ft_v1` (2 000 + 138) / `noichong_ft_v2` (4 000 + 168) | học / dev hàng 20 (`data/p1_train`, không nộp) | dev |
| `p1_noichong_v2` (120 tệp, khác giới) | kiểm kèm hàng 20 | đã mở |
| `p1_noichong_v3` (78 tệp) | test hàng 20 | **đã mở 11/12** |
| `p1_noichong_v4` (240 tệp) | test hàng 20 | **chưa mở** |
| `p1_nen_v1` (288 tệp) | test hàng 14 | **chưa mở** |

## 5. Commit đã push trong đợt (`lane/p1`)

| commit | nội dung |
|---|---|
| `1752e97` | 4 hướng 11/12: 19-A, 14-A, 13-A, 20-D |
| `eb48d93` | 20-D trên đường CPU int8 và mở `p1_noichong_v3` |
| `efa2cae` | 13-B (EfficientAT + X4 + S7) |
| `3dc92fb` | hàng 20 vòng 2: mã dựng dữ liệu + bộ học lại |
| `06e857e` | kết quả vòng 2 + script CPU / test cho v4 (chưa chạy) |
| `5acc9bc` | hướng A: `nguon20_1212.py` (seg-3.0 + gói nghe mù Gemini) |

Dữ liệu, mô hình, log và nhật ký không đưa lên git.

## 6. Việc cần làm tiếp

1. **Huấn:**
   - mở hai phiên Gemini mới cho `gemini/GIAO_VIEC_NGHE20A_1212.md` và `gemini/GIAO_VIEC_NGHE20B_1212.md`;
   - sau đó nghe tay các nguồn bị cờ (hàng 20, hướng A).
2. **Huấn duyệt hướng ở §3** cho hàng 13, 14, 19. Hướng nào cần dựng dữ liệu học thì phải xin duyệt riêng.
3. **P0:** duyệt câu chữ dòng giới hạn hàng 16 / 17. Duyệt xong thì tổng thành 20/24.
4. **Vẫn còn từ trước:** tải gói EfficientAT lên HF cần token có quyền ghi (Huấn tự đăng nhập).
