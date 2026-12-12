# Báo cáo P1 sáng 01/12/2026: đêm thử toàn quyền 30/11 → 01/12, chấm theo cổng hợp đồng

**Người viết:** Claude soạn cho Huấn (P1), theo lệnh 30/11 23:25: «toàn quyền full test đến 5 giờ sáng».
**Ai đọc:** Huấn trước; nhóm trưởng / P0 nếu Huấn chuyển.
**Nhánh:** `lane/p1` (viết trên `lane/p1-bao-cao-2611`; ngày 03/12 gộp vào `lane/p1` bằng fast-forward rồi xoá nhánh đó). Bản sáng: commit `e19a6db` (đã push). Mã chiều: commit `9b2ec19`. §6 và mã tối 01/12: commit `65ab86f`. Cả hai push tối 01/12 theo lệnh Huấn. Cài K1 `san65` (hàng 15) và cập nhật §6.2: commit sáng 03/12.
**Chi tiết từng bước:** `lanes/P1/NHAT_KY/NHAT_KY_P1.md`, mục 2.69–2.95. Mọi luật chọn đều ghi **trước** khi chạy.

---

## 0. Tóm tắt

| | trước đêm (2.74, 23:08) | **sáng nay, đã cài** | nếu cài thêm các ứng viên chưa cài |
|---|---|---|---|
| Số hàng đạt **cổng HĐ** | 13/24 | **15/24** | 16/24 (+21, «lạc quan») |
| Hàng đạt | 1–11, 18, 22 | 1–11, 18, 22, **23, 24** | + 21 |

- **Hàng 23 và 24 đạt theo cách đếm Huấn duyệt (2.69):** K1 có lời khai giới hạn kèm số đo hệ quả.
  - Đây là **thay đổi mã duy nhất** của đêm: hai chuỗi chữ trong `vaudit/k1.py`.
  - Các bài kiểm sản phẩm trước và sau khi sửa giống hệt nhau (§3).
- **Ba cổng trên T1.x P1:**

  | | cổng HĐ | cổng T | cổng 100 % |
  |---|---|---|---|
  | k1moi | 8 | 8 | 2 |
  | tổ hợp `SILa_0.5+L16m_0.8` | **10** | 9 | 3 |

  Tổ hợp không làm tụt hàng nào trên T1.x, nhưng **trượt trên tệp thật** (§2, hàng 15 / 16).
- **Hàng khó thật sự:** 12 (Opus), 13 (ồn ngắt quãng), 14, 19 (giới hạn thông tin của tệp ngắn), 20 (sai số gần ngưỡng).
  - Đêm nay đã thử một mô hình mới cho mỗi hàng; **không mô hình nào qua**.
  - Mọi bộ test mới dựng đêm nay đều **chưa mở** (`p1_chon_matTH_v1` fold 3–4, `p1_noichong_v3`), để dành cho ứng viên sau.

## 1. Cách chấm

- **Cổng HĐ (2.73), dùng làm cổng chính.** Mỗi hàng là một bộ dò, phải đạt đồng thời:
  - bắt ≥ 90 % ở **mỗi** ca dương;
  - Wilson 95 % cận dưới của cả hàng ≥ 80 %;
  - chặn oan ≤ 2 %;
  - cảnh báo oan ≤ 5 %.

  Lỗi tính cho hàng gây ra nó.
- **Báo kèm:** cổng T (2.65) và cổng 100 % (2.27, do P1 tự đặt).
- **Rà mã độc lập (2.98):** không lỗi nào đổi số chính hay kết luận cổng. Hai điểm cần biết khi đọc số oan của cổng HĐ:
  - (a) 17 tệp có đáp án lưỡng ứng bị tính là tệp âm. Ví dụ «Âm lượng: chặn oan 7/2815» đúng ra là 0.
  - (b) Mẫu số oan vẫn gồm các tệp đã bị hàng khác chặn, nên tỉ lệ oan đang thấp hơn thực. Ví dụ Số người 19/2592 so với khoảng 1,1 % trên tệp không bị 04.

  Không hàng nào đổi kết luận. Chưa sửa script vì đã thấy số.
- **Luật cài thêm (2.53 mục 7):** chặn oan trên tệp thật dev (`p1_tunhien_v1` fold 0–2, 657 tệp `accept`) **không tăng** so với k1moi.
- **«Lạc quan»** = số chọn hoặc chỉnh trên bộ đã mở.
- **Không đổi ngưỡng hàng cứng nào.**

## 2. Từng hàng còn lại

| hàng | đã làm đêm nay | kết quả (cùng thước) | trạng thái |
|---|---|---|---|
| **12** Mất tín hiệu | Agent dựng bộ chọn `p1_chon_matTH_v1` (768 tệp; `kiem_bo` / lockbox ĐẠT; phép đo độc lập ≥ 30 dB trượt 22/384 tệp Opus). Lưới M12h có 12 cấu hình. | dev, đếm P1: k1moi 139/208, M12h_60_30_10 137/208; báo oan 1 so với 4. Opus 0,12 s: 1/26 với mọi cấu hình. | **trượt**. Không mở test, không cài (2.80). |
| **13** SNR < 10 dB | Agent DNSMOS P.835 (X4 \| BAK < b). Claude tách X4 theo ca trên v5. | DNSMOS: không b nào có (a*) ≤ 2 % trên v4 dev. X4 đơn trên v5: (ii) 97/120, nhưng `ngat_quang` 7/16 → trượt «mọi ca ≥ 90 %» ở cả ba cách đếm. | **trượt HĐ**. Chỉ đạt cổng 2.55 theo cách (ii), lạc quan (2.90, 2.95). |
| **14** Nền ≤ 10 % | DNSMOS BAK. | b = 1,5: (a*) 2,42 % > 2 %. | **trượt**. HTDemucs cần tải về, phải xin phép. |
| **15** Lượng tiếng nói | J15: 9 cấu hình Silero. Chạy tệp thật với SILa_0.5 rồi SILa_0.3. | T1.x HĐ: SILa 120/120, chặn oan 0/2736. Tệp thật: k1moi 19/657, SILa_0.5 **38/657**, SILa_0.3 **25/657**. | **trượt luật tệp thật**. Đã có gói nghe mù 20 tệp (§4). |
| **16** Loại âm thanh | L16m_0.8 trên p1set, `p1_k1bosung_v1` và tệp thật. | T1.x HĐ 21/21, không hàng nào tụt. Tệp thật **21/657** (+2, cùng một video). Podcast / phát thanh / sách nói 0/60. | **trượt** (podcast; tệp thật +2). |
| **17** Kiểu nói | Chốt luật trước; EfficientAT; Z1 và LR; chia fold theo người nói. | **Test (mở một lần), LR:** hát 16/16, la hét 18/18, cảnh báo oan 2/758 (tệp tự nhiên 0/711). T1.x: cảnh báo oan 13/2808. LR có thể học «phòng thu VocalSet» (2.81). | **phần EN đạt HĐ**; hàng **chưa trọn** (thiếu thì thầm, trẻ em, tiếng Việt). Chưa cài. |
| **18** Ngôn ngữ | Chấm lại theo HĐ. Đo thêm tệp thật dev ở chế độ extended (trước đây chưa đo). | Bắt 18/18 (Wilson 82–100 %), cảnh báo oan 0/30 (`p1_k1bosung_v1`). Tệp thật dev: cảnh báo oan **0/638** (0,0–0,6 %). | **đạt** |
| **19** Số người | SPKgh2 chạy mã thật trên `p1_nguoi_v1`. | 134/156, khớp mô phỏng 2.66 **từng ca**. Ca 4 người 17/24, 6 người 20/24; ca 1 người bị cảnh báo oan 7/30. | **trượt HĐ** (giới hạn thông tin, 2.88). |
| **20** Nói chồng | Agent tinh chỉnh seg-3.0 trên hỗn hợp cùng giới. Dựng `p1_noichong_v3` (78 tệp). | dev 109/138 so với gốc 107/138, không phân biệt được. Ô 8 % tệ đi: 7/23. | **trượt**. Không mở test, không cài (2.85). |
| **21** RT60 | Không chạy lại. | X2-RT60 trên v5: bắt 55/55, cảnh báo oan 3/134. Tệp thật: cảnh báo 30/656 = 4,6 %, chưa đo độc lập. | **đạt HĐ, lạc quan**. Chưa cài (`cond.py`). |
| **23** Cách ghi | Đo hệ quả trên `p1_cachghi_v1`; ghi số vào lời khai. | Đổi kết luận 19/80; thêm 04 ở 3/80. | **đạt (cách đếm 2.69)**, đã cài. |
| **24** Tốc độ phát | Ghi số vào lời khai. | Trong ± 5 %: đổi kết luận 5/96, không thêm 04. | **đạt (cách đếm 2.69)**, đã cài. Cổng chặt 2.62 (≤ 2 %) vẫn trượt. |

**Không ô nào tụt** ở các hàng đang đạt: sửa duy nhất là chữ của `not_impl`, và Product không đọc hai dòng này.

## 3. Thay đổi mã và kiểm tra

- **`vaudit/k1.py`** (+6 / −2): hai chuỗi `ALWAYS_UNCHECKED` thêm số đo hệ quả. Gỡ bằng `git checkout vaudit/k1.py`.
- **Kiểm dòng 61, trước và sau khi sửa** (log `.tmp_v6/logs/kiem_sp_0112_{truoc,sau}.log`):

  | bài kiểm | trước | sau |
  |---|---|---|
  | `ghep_thu selftest` | ok | ok |
  | `kiem_bo selftest` | ok | ok |
  | `test_pipeline_modes` | 15/15 | 15/15 |
  | `test_ticket` | 39/39 | 39/39 |
  | `vaudit.k1 test` | ImportError | ImportError |

  - `vaudit.k1 test` lỗi **có sẵn** (`test_k1.py` không có trong bộ gửi), không do bản sửa.
- **T1.x trước / sau và Req 9 natvi / naten:** không đổi theo cấu trúc, vì không đường quyết định nào bị chạm. Không chạy lại e2e.
- **Mã mới** (đều nằm trong `experts/P1/`, không sửa tệp chung):
  - `he_qua23_3011.py`, `kieunoi17_efat.py`, `cong_hd_3011.py`, `dem_lai12_3011.py`;
  - từ agent: `dung_bo_chon_matth_3011.py`, `m12h_3011.py`, `ovft_*_3011.py`, `build_cond/dnsmos_3011.py`, `build_cond/thu_dnsmos_3011.py`.
- **Dữ liệu mới** (Huấn duyệt 22:44): `p1_chon_matTH_v1`, `p1_noichong_v3`, `data/p1_train/noichong_ft_v1`.
  - Bản cũ được chuyển vào `_quarantine/` kèm `LY_DO.jsonl`, **không xoá**.
- **Mô hình tải về:** DNSMOS `sig_bak_ovr.onnx` (duyệt 2.62). Mã MIT; giấy phép mô hình CC BY 4.0 là **suy ra** từ LICENSE gốc của repo.
- Hai tệp công cụ đã sửa nhỏ từ trước (29 và 30/11): `build_cond/dac_trung2.py` (chọn thiết bị), `coverage/k1_gpu.py` (cờ ưu tiên).

## 4. Sự cố trong đêm

1. **Colab quá chậm** (T4, 2 vCPU; K1 nặng phần CPU), khoảng 2,3 tệp / phút.
   - `colab exec` hết hạn sau 1800 s im lặng.
   - Đã tải phần dở dang về làm hồ sơ (không chấm, vì mỗi bộ đo bằng một thiết bị). **Đã tắt cả hai máy**; `colab status` báo «not found».
   - Chạy lại ở máy nhà (2.82).
2. **RAM còn 0,5 GB lúc 00:06** vì agent hàng 20 chạy 4 lượt huấn luyện song song.
   - Đã giảm xuống 2 lượt, và cho J16q chỉ chạy khi RAM trống ≥ 6 GB.
   - GPU cao nhất 67 °C; VRAM cao nhất 9,9 GB.
3. **SPKgh2 chậm** (nhúng ONNX trên CPU), nên p1set không kịp.
   - Đã **chốt luật thu hẹp phạm vi trước khi thấy số** (2.84). Kết quả trượt HĐ nên dừng đúng theo luật.
4. Huấn nhắc «không spawn agent quá nhiều». Sau đó không tạo agent mới; ba agent cũ đều đã xong.

## 5. Việc cần Huấn quyết

1. **Hàng 15 / 16, nghe mù:** mở một phiên Gemini **mới**, giao `gemini/GIAO_VIEC_NGHE15_3011.md` (30 tệp, khoảng 11 phút, có đối chứng).
   - Nếu các tệp thật mà Silero / L16m chặn đúng là ít lời hoặc nhiều nhạc, thì đó là chặn đúng, và hai hàng có thể cài.
2. **Phụ thuộc khi cài:** SILa cần `silero-vad`, L16m / hàng 17 cần EfficientAT, SPKgh2 cần WeSpeaker + CAM++. Hai cách:
   - thêm vào `.venv` của nhóm;
   - chở ONNX kèm mã suy luận riêng, rồi so khớp với mô phỏng.
3. **Hàng 12:** hợp đồng «mất tín hiệu > 0,1 s» đo trên tệp gốc trước nén hay trên tệp giao? Sau Opus 24k, khoảng 0,12 s không còn đo được (phép đo độc lập cũng trượt).
4. **Hàng 20:** có tính các ô trong ± 2 điểm quanh 10 % là «ca biên» (báo riêng, không tính cổng) không? Nếu có thì phải chốt trước và chấm trên test mới.
5. **Hàng 14:** cho tải HTDemucs (MIT) để tách nền nhạc không?
6. **Hàng 16:** cho cào dữ liệu podcast / phát thanh / sách nói (CC BY / BY-SA / CC0) không?
7. **Hàng 17:**
   - tự ghi tiếng Việt / thì thầm / trẻ em theo `KICH_BAN_TU_GHI_KIEU_NOI.md`;
   - nghe 6 tệp VocalSet `row_spoken`, nghi nhãn sai (`.tmp_v6/results/kieunoi17/NGHI_NHAN_17.jsonl`).
8. **Hàng 19 / 20:**
   - nghe 6 tệp (n002, n012, n021, n006, n036, n020);
   - trên tệp thật dev, K1 cảnh báo «nhiều người nói» 98/638 (15,4 %) và «nói chồng» 37/638 (5,8 %). Chưa có nhãn số người cho tệp thật. Nếu phần lớn là một người nói thì đây là cảnh báo oan vượt 5 %.
   - Đã soạn gói nghe mù `gemini/GIAO_VIEC_NGHE1920_3011.md` (30 tệp từ 30 video, có đối chứng, khoảng 57 phút).
9. **Hàng 13:** dựng bộ test ồn mới, và thử đặc trưng theo cửa sổ cho ca ồn ngắt quãng.
10. **Commit** bản sửa `vaudit/k1.py` (lời khai hàng 23 / 24)?

## 6. Cập nhật chiều tối 01/12 (Huấn chốt hàng 20; chi tiết NHAT_KY_P1 2.100–2.121)

### 6.1 Hàng 20 · Nói chồng: **TRƯỢT** (Huấn chốt: ghi trượt, chú thích rõ ca cùng giới)

- Bộ đo trong K1: pyannote seg-3.0 gốc. Ca biên ± 2 điểm quanh ngưỡng 10 %: chồng thật > 12 % phải cảnh báo, < 8 % không được cảnh báo (2.102).
- **Trượt ở cặp hai người CÙNG GIỚI** (nam + nam hoặc nữ + nữ; dev `noichong_ft_v1`, 138 tệp, bộ dùng để chọn):

  | ô (chồng danh nghĩa) | yêu cầu | kết quả | |
  |---|---|---|---|
  | 0 % | không cảnh báo | cảnh báo oan 2/23 = 8,7 % | cao hơn mức 5 % |
  | 5 % | không cảnh báo | cảnh báo oan 5/23 = 21,7 % | **trượt** |
  | 8 % (phần < 8 %) | không cảnh báo | cảnh báo oan 4/8 = 50,0 % | **trượt** |
  | 12 % (phần > 12 %) | có cảnh báo | 10/12 = 83,3 % | **trượt** (< 90 %) |
  | 20 % | có cảnh báo | 16/23 = 69,6 % | **trượt** (< 90 %) |
  | 40 % | có cảnh báo | 23/23 = 100 % | đạt |
  | gộp | | bắt 49/58 = 84,5 % (73,1–91,6); cảnh báo oan **11/54 = 20,4 %** (11,8–32,9), cần ≤ 5 % | **trượt** |

  - Theo ngôn ngữ: cảnh báo oan vi 7/18 = 38,9 %, en 4/36 = 11,1 %.
  - Lần truy nguyên nhân trước (2.62), trên bộ có cả hai loại cặp: 10/10 tệp sai đều là cặp cùng giới (chênh F0 1,3–12,5 Hz).
- **Cặp KHÁC GIỚI đạt** (`p1_noichong_v2`, 120 tệp, bộ đã mở → lạc quan): bắt 59/60, cảnh báo oan 2/60.
  - Theo ô: 0 % 0/30, 5 % 2/30, 20 % 29/30, 40 % 30/30.
- **Đã thử, không cứu được** (đều trên dev cùng giới):
  - seg-3.0 tinh chỉnh: bắt 55/58, nhưng cảnh báo oan 12/54;
  - Sortformer: sai tương quan với seg-3.0 (r 0,67–0,89);
  - tách nguồn SepFormer: cảnh báo oan 54/54;
  - tách nguồn MossFormer2: cảnh báo oan 41/54.
- **Không cài gì, không mở `p1_noichong_v3`.** Số trên là dev (đã dùng để chọn), chưa có số trên bộ test chưa mở.

### 6.3 Tối 06/12 (Huấn: «làm hết đi trong tối này»; NHAT_KY_P1 2.129–2.138)

**Tổng:** đạt hẳn **18/24**, cộng hàng 16 và 17 đạt phần bắt buộc của thư P0 và **chờ P0 duyệt câu chữ dòng giới hạn**, nên sẽ thành **20/24** khi cài dòng đó. Chưa đạt: 13, 14, 19, 20.

| hàng | tối 06/12 | trạng thái |
|---|---|---|
| 15 Lượng tiếng nói | Dựng T1.x mới chưa mở `p1_v2_15`: 24 gốc kênh fold 3–4, seed 612, 3 084 tệp. Chấm K1 thật (san65) một lần: **120/120 (96,9–100), chặn oan 0/2 736**; cách đếm M1 119/119 | **ĐẠT chính thức** |
| 16 Loại âm thanh | Sửa `_cua_so` (tệp 10–20 s chỉ được xem 10 s đầu), train lại theo luật cũ, t = 0,65. Đóng gói EfficientAT bằng TorchScript và **cài** (`vaudit/efat.py`). T1.x `p1_v1`: 0/1 → **24/24 ĐẠT HĐ**, chặn oan 3/2 808. Tệp thật dev: **chặn oan do L16m 5/657 = 0,8 % (0,3–1,8) ≤ 2 %**. `p1_loai_v1`: nhạc / hát 110/110 | đạt phần bắt buộc; chờ dòng giới hạn podcast |
| 17 Kiểu nói | Thay bộ dò AST bằng EfficientAT + LR (cài cùng gói). Test (đã mở 2.79; đo lại, ngưỡng giữ): hát 16/16, la hét 18/18. Cảnh báo oan: tệp tự nhiên 1/711, T1.x 6/2 856, tệp thật dev 0 tệp mới | đạt phần bắt buộc; chờ dòng giới hạn trẻ em; thì thầm / tiếng Việt chưa có số (cần Huấn tự ghi) |
| 19 Số người nói | SPKgh2 trên 12 tệp thật cùng 4 nhân: RTF 0,40 → 1,59 (thêm 1,19). Trượt ngân sách Req 15 | **không cài**; tiếp tục tìm bộ đếm nhanh |
| 13, 14, 20 | Chưa làm tối nay (14 cần tải HTDemucs: phải hỏi Huấn) | chưa đạt |

- **Dòng 61 cho bản cài EfficientAT:**
  - T1.x trước / sau: không hàng nào tụt (bảng ở 2.138).
  - Tệp thật: mã thật khớp mô phỏng 675/675.
  - `p1_k1bosung_v1`: 159 → 163/168.
  - Bài kiểm sản phẩm: `test_ticket` 39/39, `test_pipeline_modes` 15/15, `ghep_thu` và `kiem_bo` selftest đạt; `vaudit.efat test` 4/4.
  - **e2e natvi / naten** (911 tệp): K1 ra cùng quyết định trên **911/911** tệp so với `k1san65`.
    - Req 9 tầng gốc 14/750 → **13/750**.
    - Req 9 kênh ứng dụng 5 → 7/120 (5,8 % ≤ 8 %): 2 ca «04 phân tích» K3 / K5, không do K1.
    - Req 12 485/485, Req 14 911/911.
  - Sau bản rà mã độc lập (không lỗi CRITICAL / HIGH), đã sửa đường lỗi và đường thiếu mô hình. Chạy lại `p1_loai_v1`: quyết định không đổi trên 225/225 tệp.
- **Req 15 (đo có kiểm soát: máy rảnh, 4 nhân P, 4 luồng, đã gồm EfficientAT):** RTF trung vị K1 + XLS-R + TCN = **0,263** (p90 0,421; cả chuỗi kèm PDF 0,294) → **ĐẠT ≤ 0,6**.
  - Số 0,62 đo trước đây là do máy bận: tầng XLS-R, không phải mã P1, cũng chậm gấp đôi.
- **Ô tụt:**
  - chặn oan tệp thật dev tăng 5 tệp, cả 5 do L16m, cần người nghe xem có nhạc thật không;
  - cảnh báo kiểu nói trên T1.x tăng 5 → 6;
  - Req 9 kênh ứng dụng 5 → 7/120 (không do K1).
- **Ghi nhận chưa sửa:**
  - L16 (như AST) gắn thêm lý do vào 3 tệp T1.x đã bị chặn «quá ít»;
  - bộ dò mới chưa bắt thì thầm (P0 chỉ đòi báo số);
  - `vaudit.events test` có 1 test lỗi từ trước vì thiếu tệp dữ liệu `v6naten_nguyen_ban_0000.wav`.
- **Việc cần Huấn:**
  1. Gửi P0 `lanes/P1/DONG_GIOI_HAN_16_17_0612.md` để duyệt câu chữ.
  2. Nghe 5 tệp L16m chặn và 6 tệp hàng 19 (danh sách ở 2.135 / 2.136).
  3. Cho phép tải gói EfficientAT lên repo HF `voiceaudit-p1-models` (repo công khai; máy chủ cần gói này).
  4. Commit / push khi Huấn ra lệnh.

### 6.4 Ngày 07/12 (NHAT_KY_P1 2.141–2.160)

**Tổng không đổi:** đạt hẳn **18/24**; 16 / 17 chờ P0 duyệt dòng giới hạn (thành 20/24); chưa đạt 13, 14, 19, 20.

| việc | đã làm | kết quả |
|---|---|---|
| Hàng 16: 5 tệp thật L16m chặn | Gemini nghe mù (gói A, 12 tệp, có đối chứng) + HTDemucs đo độc lập | Gemini và HTDemucs khớp nhau 12/12 về có / không nhạc. 3 tệp ngắn (≤ 6 s) là **lời sạch → chặn oan**. 2 tệp `-ITsoNdPCt8` là lời trên nhạc chiếm 60–71 % năng lượng: đúng phải chặn, nhưng **sai lý do** (lẽ ra «nền»). Chặn oan tệp thật: nhóm 5/657 = 0,76 %, P1 3/657 = 0,46 %, đều ≤ 2 %. Chặn oan dồn vào tệp < 6 s (3/56), chưa sửa |
| Hàng 19: nhãn `p1_nguoi_v1` | Gemini nghe mù 2 lượt, Huấn nghe tay 3 tệp + 36 khúc vênh; tệp xác nhận riêng ở `_kiem/` (không sửa `cases.json`) | Cờ «≥ 2 người» của pyannote đúng 19/44 khúc. Sửa nhãn làm mọi bộ đếm tụt nhẹ (SPKgh2 85,9 → 85,3 %; `k1moi` 37,2 → 34,6 %), tức **lỗi chủ yếu do bộ đếm, không do nhãn**. Gemini đếm thiếu người nói câu ngắn (khớp Huấn 25/35). **Huấn 07/12: ca khó (tiếng cười, giọng chen như nền) bỏ qua, coi là ca biên** |
| Hàng 14: bộ đo | HTDemucs (tải 07/12, **chỉ nghiên cứu**: giấy phép trọng số không rõ; CPU RTF khoảng 1,5). Bốn họ ứng viên trên dev, luật chốt trước: C1 / C2 (EfficientAT + LR / ridge), C3 (đo vật lý theo khoảng nghỉ / phân vị năng lượng), C4 (ghép) | **Không đạt.** Ở chặn oan ≤ 2 %, bắt tốt nhất khoảng 70 % trên dữ liệu trộn (cần ≥ 90 %). HTDemucs trượt hiệu chuẩn (khớp 85–90 % < 90 %), nên không dùng làm phép đo độc lập. Khoảng 14 % ghi âm thật vi có ước nền > 10 % mà không xác nhận được. Theo luật: dừng; **Huấn chốt dừng hàng 14**, sang 13 / 20 |
| Hàng 14: bộ test mới | Dựng `p1_nen_v1` (288 tệp, 33 người, 3 loại nền × 7 mức + biên) | Kiểm nhãn 287/288 lệch ≤ 0,3; `kiem_bo` / `lockbox` ĐẠT. **Chưa mở**, để dành cho ứng viên sau |
| Gói mô hình EfficientAT lên HF | Thử lại | Vẫn **403**: token đang đăng nhập chỉ đọc. Huấn cần `hf auth login` bằng token có quyền ghi |
| Hàng 13: bộ đo ồn (chiều 07/12, NHAT_KY_P1 2.153–2.156) | Hai lượt trên v4 dev, luật chốt trước, cổng tính theo SNR cả tệp như thư P0 03/12. Lượt 1: S1 (đo vật lý, VAD năng lượng), S2 (X4), S3 (ghép logistic), S4 (X4 HOẶC S1). Lượt 2: S5 (SNR theo VAD pyannote 3.0, MIT), S6 (X4 HOẶC S5). Mốc X4 tái lập 0,5414 | **Không đạt.** Tốt nhất là S4, gần như bằng X4: bắt rõ 329/382 = 86,1 %, nhưng ồn **ngắt quãng 18/56 = 32 %** và `nguoi_noi_1` 53/59 = 89,8 %. Đo theo năng lượng bắt 0/56 ca ngắt quãng. S5 không lệch tâm trên ca ồn (trung vị ≈ 0 dB), nhưng tản rộng (p10 −16 dB) và coi đuôi vang là nền (ca `vang` lệch −7,4 dB), nên không cấu hình nào giữ được (a*) ≤ 2 % (ở t 0 dB, (a*) đã 7,6 %). Kể cả nới hết, S6 cũng chỉ bắt 43–49/56 ca ngắt quãng. **Lượt 3 (2.157–2.158):** S7 hồi quy SNR theo cửa sổ XLS-R rồi gộp năng lượng ra cả tệp; S8 = X4 HOẶC S7. S8 tốt nhất: (a*) 1,99 %, bắt rõ 343/382 = 89,8 %, **ngắt quãng 29/56 = 52 %** (X4 18/56), `nguoi_noi_1` 52/59, nên **vẫn trượt**. Theo luật: dừng, không dựng bộ test |
| Hàng 20: hiệu chỉnh seg-3.0 (tối 07/12, NHAT_KY_P1 2.159–2.160) | Dùng xác suất mềm của seg-3.0 gốc (8 đặc trưng tệp): ngưỡng lại tỉ lệ cứng, tỉ lệ mềm, logistic. Học trên `noichong_ft_v1/train` (có sẵn, không dựng dữ liệu mới), chọn trên dev cùng giới 138 theo cổng 2.102 | **Trượt cả.** Khi giữ cảnh báo oan ≤ 5 %, ô chồng 20 % cùng giới tốt nhất 18/23 = 78 % (cần ≥ 90 %). Muốn đạt 90 % thì cảnh báo oan lên 28/54. Đầu ra seg-3.0 không đủ thông tin cho cặp cùng giới. Cặp khác giới (v2) vẫn qua. Không mở `p1_noichong_v3` |
| Hàng 20: tinh chỉnh lại có phạt cảnh báo oan (tối 07/12, NHAT_KY_P1 2.161–2.162) | Mất mát PIT + phạt lệch tỉ lệ chồng mềm, phạt ước cao nặng hơn; 3 cấu hình (λ, κ); GPU khoảng 8 phút; dừng và chọn theo cổng 2.102; đo lại bằng ONNX CPU | **Trượt.** Tốt nhất (λ 20, κ 4): ô 20 % cùng giới 19/23 = 83 %, cảnh báo oan 7/54 = 13 % (gốc: 16/23, 11/54). Khác giới 60/60, oan 2/60. Tệp thật bị cảnh báo vi 33 → 38/426. Không cài, không mở test |

### 6.5 Tối 11/12: bốn hướng cải tiến (NHAT_KY_P1 2.164–2.168)

Huấn duyệt cả bốn hướng. Mọi hướng có luật chốt trước khi có số, chỉ chạy dev, không mở test, không dựng dữ liệu mới.

| hướng | đã làm | kết quả |
|---|---|---|
| **19-A** · ca khó là ca biên | Chấm lại `p1_nguoi_v1`: tệp có tiếng cười / giọng chen là ca biên (Huấn 07/12). Hai cách: P1 (ô đổi theo cách đếm, 1 tệp) và P1+ (mọi tệp có giọng chen, 26 tệp) | **Không cứu được.** SPKgh2 theo P1+: nhận 22/26, cảnh báo 59/67, 04 33/37, tổng 87,7 %. Các ô 85–89 %, dưới 90 %. Lỗi do bộ đếm |
| **14-A** · S7 cho nền % | Hồi quy SNR theo cửa sổ XLS-R + gộp năng lượng, đổi ra nền % | **Dừng.** Không ngưỡng nào khả thi: muốn chặn oan v4 ≤ 2 % thì phải t ≥ 25 %, lúc đó bắt chỉ 25 %. Ước nền quá tản |
| **13-A** · S7 học mọi cửa sổ | Như S7 / S8 lượt 3 nhưng học trên mọi cửa sổ thay vì tối đa 4 / tệp | **Gần đạt, còn một ô.** S8: bắt rõ gộp 350/382 = **91,6 %**; (a*) 1,89 %; `nguoi_noi_1` **56/59 = 95 %** (đã qua); 4 loại khác ≥ 96 %. **Ngắt quãng 31/56 = 55 %** vẫn trượt |
| **20-D** · đầu dò nói chồng trên XLS-R | Đầu nhỏ (trọng số 3 lớp + MLP) trên đặc trưng XLS-R mà sản phẩm đã tính cho X4; học trên `noichong_ft_v1/train` có sẵn; GPU khoảng 35 phút | **QUA cổng dev cùng giới và v2 (lần đầu).** Dev cùng giới: ô 20 % **23/23**, ô 40 % 23/23, bắt 57/58 (Wilson dưới 91 %), cảnh báo oan **1/54** (t 11 %; ở t 10 % là 2/54). Khác giới 60/60, oan 0/60. **Rủi ro:** cảnh báo oan dao động 2–13/54 giữa các epoch nên số dev lạc quan; tệp thật bị cảnh báo vi 44/426 (gốc 33), chưa có người nghe; số đo GPU fp32, chưa đo trên CPU int8. **Chưa mở `p1_noichong_v3`, chờ Huấn** |
| **20-D** · đường sản phẩm + test (2.169–2.171) | Huấn chọn «kiểm CPU + ổn định rồi mở». XLS-R int8 CPU 4 luồng như `Product`; học lại seed 1113 / 1114 (chỉ báo); mở `p1_noichong_v3` (78 tệp cùng giới) **một lần** | CPU khớp GPU (dev 57/58, oan 1/54; v2 60/60, oan 0/60) nên được mở test. **Test TRƯỢT ở phía bắt:** ô 20 % 10/13, ô 40 % 12/13, bắt 23/29 = 79 % (Wilson dưới 62 %); cảnh báo oan **1/30** (tốt, gốc seg-3.0 trên dev là 11/54). 3/6 ca bỏ sót cùng một cặp người (một giọng F0 61,8 Hz); 3 ca còn lại là cặp gần F0, ước thấp (ước / thật TB 0,81). Ổn định: phía bắt trên dev ổn định ở mọi seed / epoch; phía oan dao động 1–17/54 → lệch phân bố người nói (học từ 28 kênh). **Hàng 20 vẫn trượt; v3 đã dùng** |
| **13-B** · thêm EfficientAT (12/12; 2.172, 2.174) | Logistic trên [X4, S7, PCA 64 của đặc trưng EfficientAT sản phẩm] (S9); S10 = S8 HOẶC S9; C ∈ {0,01; 0,1; 1}; OOF 3 fold trên v4 dev | **TRƯỢT, dừng.** Chọn S10 (C 0,1): (a*) 1,97 %, gộp 355/382 = 92,9 % (89,9–95,1), 5 loại ≥ 96 %, oan P1 vi 7/426 · en 4/230. **Ngắt quãng 34/56 = 61 %** (S8: 31/56). Cách đếm khác: (iii) thêm `bh` < 10 → 21/26 = 81 %; (iv) SNR_w tham chiếu < 10 → 29/41 = 71 %. EfficientAT không thêm thông tin cho ồn ngắt quãng |
| **20-D vòng 2** · thêm người nói (12/12; 2.173–2.178) | Huấn duyệt dựng: học `noichong_ft_v2` 4 000 hỗn hợp (73 kênh mới của `p1_tunhien_v1`; tổng 6 000), dev mới 168 (28 cặp cùng giới), test mới `p1_noichong_v4` 240 tệp / 80 kênh (kiểm độc lập 0 lỗi, `kiem_bo` / `lockbox` đạt). Học lại đúng công thức 20-D, chọn trên dev mới | **TRƯỢT trên dev mới, không mở v4.** Chọn: cứng, t 12 %: ô 20 % **25/28 = 89 %**, bắt 56/64 (Wilson dưới 77 %), oan 1/70. Ở t 11 %: phía bắt qua nhưng oan 4/70 = 5,7 %. v2 qua (0/60 oan). Tệp thật fold 2 bị cảnh báo giảm mạnh: vi 8/188, en 2/81. Lỗi dồn vào vài người nói: oan từ 3 cặp chung kênh (nghi nguồn có giọng thứ hai, chưa đo); bỏ sót ở cặp F0 rất gần / rất thấp; ước / thật vẫn 0,81 như v3. **Hàng 20 vẫn trượt; v4 còn nguyên** |

### 6.2 Các hàng chưa đạt cổng HĐ (cập nhật 06/12)

**Đạt 18/24:** 1–11, 12 (đạt trên test chưa mở, xem dưới), 15 (đã cài `san65`, số dev lạc quan, xem dưới), 18, 21 (đã cài, đạt trên test mới), 22, 23, 24.

**Hàng 12 · Mất tín hiệu: ĐẠT trên test chưa mở** (06/12; NHAT_KY_P1 2.125–2.128).
- **Căn cứ:** thư P0 03/12 mục 2: đáp án tính trên **tệp hệ thống nhận được**, theo đúng chữ «toàn số 0» với dung sai giải mã K1 (|y| < 3e-5 cho tệp nén). Bộ đo K1 (`dropouts`) **không đổi**; chỉ chấm lại đáp án. Luật chấm chốt trước khi tính.
- **Test fold 3–4 của `p1_chon_matTH_v1`** (352 tệp, mở lần đầu 06/12 khi Huấn duyệt; `k1.check` thật):
  - cảnh báo + mốc khớp **145/145** [97,4–100];
  - cảnh báo oan **0/207** [0,0–1,8];
  - mọi ca dương 100 %.
  - Sau Opus 24k, đoạn mất 0,12 s không còn chuỗi số 0 nào (0/22 tệp), nên theo chữ là không vi phạm; K1 không cảnh báo, tức là đúng.
- **Dev (đã mở):** bộ chọn dev 176/176, cảnh báo oan 0/240. T1.x toàn bộ 144/144, cảnh báo oan 0/1 728 (lạc quan).
- **Số cũ theo đáp án lúc dựng** (cùng lần chạy test): bắt kèm mốc 115/176 theo cách P1, 101/176 theo cách gốc, nên trượt.

**Hàng 15 · Lượng tiếng nói: ĐẠT trên dev, đã cài `san65`** (Huấn duyệt giữ 03/12; NHAT_KY_P1 2.114–2.121).
- **Sửa:** trong bước gộp «năng lượng ∩ AST» của K1, sàn ồn tính trên các khung > −65 dBFS (`k1.union_mask`). Đuôi lặng −70 dBFS không còn kéo sàn xuống, nên khoảng nghỉ dài và tiếng nền không bị đếm là lời.
- **T1.x (đã mở, nên số lạc quan):** nhãn dựng từ 115/120 (ô 20 % 83,3 %) lên **118/120** (ô thấp nhất 95,8 %), chặn oan 0/2 736. Cách P1 (theo M1) từ 107/109 lên 108/109. Mã thật khớp mô phỏng 2 856/2 856. Mọi hàng khác không đổi.
- **Tệp thật dev (675 tệp):** không đổi tệp nào; chặn oan cách P1 vẫn 8/657.
- **e2e natvi / naten:** Req 9 14 → 14 ca (tỉ lệ 1,862 → 1,867 % vì mẫu số giảm 2); Req 12 = Req 14 = 100 %.
- **Ô tụt: 2 ca chặn oan mới trên natvi**, `doi_giong_ai_0065` và `_0204`.
  - Tệp dài khoảng 3,6–3,9 s, K1 đếm 1,9 s lời; M1 đo 2,2–2,5 s, M2 đo 2,6–3,0 s. Trước đó cả hai ra 02 đúng.
  - Chặn «quá ít» natvi tầng gốc 8/529 = 1,5 %, dưới 2 %.
- **Chưa có số chính thức:** cần dựng lại các ca T1.x hàng 15 thành bộ chưa mở.

**Chưa đạt 6/24:**

| hàng | lý do chính | đang làm |
|---|---|---|
| 13 SNR | ồn ngắt quãng: X4 bắt 15/41, X4 theo cửa sổ còn kém hơn (6/41); «một pha ồn» chặn thêm 9–26 % tệp thật | P0 03/12: không đổi hợp đồng, tính SNR cả tệp, phải đạt; cố định số luồng CPU; tìm bộ đo khác (giấy phép NC của Brouhaha: P0 trả lời riêng) |
| 14 Nền ≤ 10 % | chưa có bộ đo ship được; 07/12: bốn họ ứng viên trượt trên dev, HTDemucs trượt hiệu chuẩn (§6.4) | P0 03/12: không gộp với 13, phải đạt. 07/12 Huấn chốt tạm dừng; bộ test `p1_nen_v1` đã dựng, chưa mở |
| 16 Loại âm thanh | podcast / phát thanh / sách nói 0/60 | P0 03/12: podcast / phát thanh / sách nói chỉ cần dòng giới hạn, không qua cổng; cài L16m (nhạc / hát), chặn oan ≤ 2 % |
| 17 Kiểu nói | phần EN đạt; thiếu thì thầm, tiếng Việt, trẻ em | P0 03/12: bỏ phần trẻ em (một dòng giới hạn), cả hàng không qua cổng; thay bộ dò bằng EfficientAT + hồi quy logistic; thì thầm / tiếng Việt chỉ cần báo số (Huấn tự ghi) |
| 19 Số người nói | ca 4 / 6 người và ca 1 người bị cảnh báo oan (giới hạn thông tin của tệp ngắn) | P0 03/12: không đổi điều kiện, phải đạt; cài SPKgh2 nếu qua tốc độ và chặn oan; 6 tệp nghi sai nhãn cần người nghe |
| 20 Nói chồng | cặp cùng giới (§6.1) | P0 03/12: không duyệt phương án D, phải đạt cả cặp cùng giới; tìm bộ ước khác |
