# Bảng 24 hàng Constraint của K1 và kế hoạch cải thiện 13 hàng còn yếu (28/11/2026)

**Người viết:** P1 (Huấn), Claude soạn.
**Ai đọc:** Huấn; nhóm trưởng / P0 nếu Huấn chuyển.
**Nguồn số:**
- T1.x của P1 (`k1axes/p1_v1`) và T1.x của nhóm (`k1axes/v2`): `.tmp_v6/results/k1_axes_p1set_*.json`, `k1_axes_p1chung_*.json`.
- NHAT_KY_P1 2.27–2.46.
- `NHAT_KY_ANTIGRAVITY_P1.md` lượt 14–17. Đây là hướng do Antigravity dò, **chưa chấm chung**.

**Cách đếm 24 hàng:** bảng Constraint của `VoiceAudit_6Muc.html` có 26 dòng. P1 gộp «Số kênh» với «Hai kênh» thành một hàng. «Số chỗ sửa» không tính vì cảnh báo này do pipeline phát (K8), không phải K1.

**«Đạt»** (định nghĩa NHAT_KY 2.27): mọi ca của hàng đúng quyết định và đúng cảnh báo của **chính hàng**, ở cả vi và en. Cảnh báo lạ từ hàng khác tính cho hàng gây ra nó.

**F′** = `C12+V4+S1b+B2+B3`: bản vá lúc chạy (BAO_CAO_2811).

**Cập nhật 29/11:** đã cài **F0 = `C12+S1b+B2+B3`** (F′ bỏ V4) vào `vaudit/k1.py`, đủ bài kiểm `lanes/P1/CLAUDE.md` dòng 61 (NHAT_KY 2.47, 2.49):
- mã thật khớp bản vá 100 %;
- T1.x P1 2 743 → 2 764; T1.x nhóm 2 226 → 2 235; chặn oan tệp thật không đổi;
- e2e Req 9 13/752, trùng 26/11; Req 12 / Req 14 100 %; test sản phẩm đạt.

Vì không có V4, hàng 15 giữ số goc (136/144).

**B4 (hàng 9), cài 29/11:**
- qua luật chọn trên bộ chọn mới `k1axes/p1_b4chon_v1`: 206 → 210/210, 0 đúng → sai (theo cách đếm B, bỏ gốc bị cờ: hoà 177/177);
- mã thật khớp bản vá: lệch 0 ở 4 thước; test sản phẩm đạt;
- e2e: trùng lượt F0 cùng chế độ (Req 9 14/752, Req 12 494/494, Req 14 911/911), xem lỗi không tất định trong `BAO_LOI_SAN_PHAM_KHONG_TAT_DINH_2911.md`.

---

## 1. Bảng đủ 24 hàng

Số «tệp đúng» lấy trên T1.x của P1 (2 856 tệp theo ONLY; Dung lượng, Độ dài, Đầu cuối lấy từ bản đủ `p1_v1_c4`, 3 060 tệp). Cột «T1.x nhóm» là thước thứ hai.

| # | Hàng | Điều kiện (hợp đồng) | Không đạt thì | Đo bằng (hiện tại) | Số: goc → F′ (T1.x P1) | T1.x nhóm (F′) | Trạng thái |
|---|---|---|---|---|---|---|---|
| **TỆP** | | | | | | | |
| 1 | Số tệp | đúng 1 tệp mỗi lần | từ chối | kiểu đối số + `isfile` | `test_so_tep` 8/8; `thu_so_tep` 9/9 (cách P1; 8/9 cách nghiêm, ca zip ra 04) | – | **đạt** |
| 2 | Dung lượng | ≤ 250 MB | từ chối | `getsize` | 24/24 | – | **đạt** |
| 3 | Định dạng | 8 đuôi, giải mã được, không DRM | 04 | ffprobe | 334/336, 0 sai quyết định (2 cảnh báo thừa ở `ogg`); DRM chưa có mẫu | 280/280 | **đạt** |
| 4 | Độ sâu bit | ≥ 16 bit | 04 | ffprobe | 240/240 | 200/200 | **đạt** |
| 5 | Tốc độ bit nén | ≥ 24 kbps theo tốc độ khai | cảnh báo | ffprobe | 396/408, 0 sai quyết định (10 cảnh báo «nén mạnh» thừa, 7 ở `mp3_vbr_q9`) | 339/340 | **đạt** (cần soát cách đếm VBR) |
| 6 | Tần số lấy mẫu | ≥ 16 kHz | 04 | ffprobe | 240/240 | 200/200 | **đạt** |
| 7 | Độ dài | 3 s – 10 phút | 04 | ffprobe + độ dài giải mã | 176/180 | – | **đạt** |
| 8 | Số kênh / Hai kênh | 1–2 kênh; luật bỏ / gộp / tách theo tương quan | 04 | `_channels` | 357/360 (3 cảnh báo lạ) | 298/300: 1 sai quyết định (`kenh2_2.1s` ra 04), 1 lệch số kênh (`gan_giong_0.998`) | **đạt trên T1.x P1**; T1.x nhóm còn 2 lỗi, cần xem lại |
| **TÍN HIỆU** | | | | | | | |
| 9 | Dải tần thực | năng lượng tới ≥ 6 kHz | 04 «băng hẹp» | LTAS dải 250 Hz + độ động khung | 201 → 208 (F0) → **214**/216 (F0 + B4, cài 29/11); còn lại 2 tệp đều là cảnh báo lạ của hàng khác («nhiều người nói», «kiểu nói ngoài phạm vi») | 179/180: 1 sai quyết định sát ngưỡng (`bangtan_5.5k` `v6naten_0005`: K1 6 250 Hz, `band_ratio_db` −58,48 so với biên vùng đệm −58) | **đạt trên T1.x P1** (cài B4 29/11); thước nhóm còn 1 lỗi sát ngưỡng |
| 10 | Âm lượng | mức lời ≥ −40 dBFS | 04 «quá nhỏ» | năng lượng khung lời | 95/96 (1 cảnh báo lạ) | 79/80 (cảnh báo lạ) | **đạt** |
| 11 | Cắt đỉnh | ≤ 1 % mẫu chạm trần; 1–5 % cảnh báo; > 5 % 04 | 04 / cảnh báo | bình nguyên; tệp nén: đuôi biên độ | 482 → **496**/504; F′: **0 sai quyết định**, chỉ 8 cảnh báo lạ | 408/420, chỉ 12 cảnh báo lạ («nhiều người nói», gốc `0031`) | **đạt** (F0 đã cài 29/11) |
| 12 | Mất tín hiệu | không có đoạn số 0 > 0,1 s giữa lời | cảnh báo + mốc | chuỗi \|y\| < 1e-7 (nén < 3e-5) | 168/192 (opus 24k 6/24; mp3 / aac 21/24) | 129/160 | **còn sai** |
| 13 | SNR | ≥ 10 dB; 10–15 cảnh báo | 04 «ồn quá» | `vaudit/cond.py` (pipeline) | test v5 (mở một lần): E0 nhóm bắt 10,2 %; **E2 đồng thuận bắt 67,2 %, bắt rõ ≤ 5 dB 86,4 %, chặn oan 2,5 % (a* 0,6 %)** | – | **hàng học, chưa cài** |
| 14 | Nền ≤ 10 % năng lượng | nhạc, TV, loa, tiếng động ≤ 10 % | 04 «nền che» | `cond.py` | test v5 (đã lộ qua bảng «theo loại nền» của test hàng ồn, mốc 10 dB): E2 bắt **50/74 = 67,6 %**, chặn oan 2/22; E0 nhóm bắt 4/74 | – | **hàng học, bắt còn thấp**; cần bộ test mới cho số sạch |
| 15 | Thời lượng tiếng nói | ≥ 2 s và ≥ 30 % (kênh nhiều lời hơn) | 04 «quá ít» | ctc ∪ (năng lượng ∩ AST); F′ thêm VAD pyannote (V4) | 136 → 135/144 (`tiengnoi_20pct` 20/24 lệch oracle sát ngưỡng; V4 thả sai `tiengnoi_1.4s`) | 39/40 | **còn sai** |
| **NGƯỜI NÓI VÀ PHÒNG** | | | | | | | |
| 16 | Loại âm thanh | lời nói, không podcast / phát thanh / sách nói / nhạc | 04 | AST (`events.py`) | ồn / âm thuần 47/48; nhạc không lời 12/12; **nhạc có hát 8/12** | 39/40 | **còn sai** |
| 17 | Kiểu nói | người lớn nói thường; không hát / thì thầm / la hét | cảnh báo | AST (`events.py`) | **chưa có dữ liệu kiểm** (28/11 đã tải VocalSet, AVID) | – | **chưa kiểm** |
| 18 | Ngôn ngữ | vi, en | cảnh báo | whisper-small (`k1x.py`) | 6 tiếng khác 18/18; vi / en / sách nói Anh 30/30 | – | **đạt** (nhãn từ MUSAN, chưa đo độc lập) |
| 19 | Số người nói | 1–4; 2–4 cảnh báo; > 4 04 | 04 / cảnh báo | resemblyzer 1,6 s + gom cụm cosine 0,35 | 47/72 (2 người 11/24; 6 người 12/24) | 45/60 | **còn sai** (yếu nhất) |
| 20 | Nói chồng | ≤ 10 % thời lượng lời | cảnh báo | pyannote seg 3.0 (`k1x.py`) | 0 % / 5 %: 48/48; 20 %: 20/24 (en 8/12); 40 %: 23/24 | – | **còn sai** (chỉ en) |
| 21 | Phòng | RT60 ≤ 1,0 s | cảnh báo | `cond.py` | **test v5 (mở 28/11, RIR thật):** gbm_F1 bắt **49/55 = 89,1 %** (78,2–94,9); cảnh báo oan vang ≤ 1,0 s 2/54 = 3,7 %, goc 0/80 (gộp 2/134 = 1,5 %); MAE 0,23 s | – | **có test, gần đạt**; chưa cài |
| **VÙNG SOI** | | | | | | | |
| 22 | Đầu và cuối tệp | luôn cảnh báo 0,3 s | cảnh báo | K1 thêm cố định | 2 009/2 009 tệp nhận | – | **đạt** |
| **KHÔNG TỰ KIỂM ĐƯỢC** | | | | | | | |
| 23 | Cách ghi | một lần, một thiết bị, micro ≤ 2 m | tuyên bố giới hạn | – | chưa đo hệ quả (chỗ dừng / đổi thiết bị → báo nhầm 03) | – | **chỉ có tuyên bố** |
| 24 | Tốc độ phát | lệch ≤ ± 5 % | tuyên bố giới hạn | – | mốc 5–12 % / > 12 % là «suy ra từ thiết kế, chưa kiểm chứng» | – | **chỉ có tuyên bố** |

**Tổng:** đạt 11/24 trên K1 goc (số tệp, dung lượng, định dạng, độ sâu, tốc độ bit, tần số, độ dài, số kênh, âm lượng, ngôn ngữ, đầu cuối). **K1 F0 đã cài (29/11): 12/24** (thêm Cắt đỉnh). **Thêm B4 (cài 29/11, đủ kiểm): 13/24** (thêm Dải tần, cùng cách tính với hàng 8: đạt trên T1.x P1, thước nhóm còn 1 lỗi sát ngưỡng).

Hai lưu ý trung thực:
- Hàng 8 (Số kênh) đạt trên T1.x P1 nhưng trên T1.x nhóm còn 2 lỗi.
- Hàng 5 (Tốc độ bit) có 10 cảnh báo thừa. Theo chữ hợp đồng («tốc độ khai trong tệp») có thể là đúng; cần soát.

---

## 2. Kế hoạch cho 13 hàng còn yếu

Luật chung cho mọi hướng (P1_QUY_TRINH §3, `CHAM_CHUNG_P1_2611.md`):
- chốt luật trong NHAT_KY trước khi chạy;
- thiết kế trên T1.x của P1, chọn trên chấm chung, báo cả thả sai lẫn chặn oan (hai cách đếm);
- hàng đổi số người / tiếng nói phải qua **cả hai thước** (bài học 2.45);
- không đổi ngưỡng hàng cứng, chỉ đổi cách đo.

| # | Hàng | Nguyên nhân đã đo | Hướng sửa (cách đo) | Dữ liệu | Chi phí | Cần Huấn |
|---|---|---|---|---|---|---|
| 11 | Cắt đỉnh | đã sửa (C12 + S1b) | **cài F′** | có | thấp | duyệt cài F′ |
| 9 | Dải tần | 6 ca băng hẹp + ồn trắng −60 / −80 dBFS bị đo «rộng»; 1 ca 5,5 kHz sát ngưỡng | **B4:** chỉ tính dải 6–8 kHz khi đường bao năng lượng của dải **đồng biến với dải lời 1–3 kHz** trên khung lời (ồn dừng không đồng biến). Chẩn đoán 6 ca trước khi chốt tham số | T1.x có sẵn | thấp | – |
| 12 | Mất tín hiệu | opus 24k ngân giảm dần, không về số 0; M12 báo thừa quãng nghỉ 0,11 s | **M12b:** M12 + đòi đoạn > 0,15 s **hoặc** mép rơi ở cả hai đầu. Bộ chọn mới vì chấm chung đã dùng để chọn M12 | dựng ca matTH mới từ gốc chưa dùng | vừa | duyệt dựng bộ chọn mới |
| 15 | Thời lượng tiếng nói | V4 cộng khung VAD không có năng lượng → thả sai 1,4 s; `tiengnoi_20pct` lệch oracle 2–5 điểm % | **V4b:** khung VAD chỉ được cộng khi cũng qua mặt nạ năng lượng. Ca 20 % báo hai cách đếm (oracle / Brouhaha) | có | thấp | giữ hay bỏ V4 |
| 19 | Số người nói | cửa sổ 1,6 s vắt qua chỗ đổi người; resemblyzer tách kém (khoảng cách giữa người 0,26–0,29 < 0,35) | **S2:** cắt theo lượt nói bằng pyannote seg 3.0 (đã có, MIT), nhúng từng lượt, gom cụm. Nếu chưa đủ: **S3** WeSpeaker ResNet34 (CC BY 4.0, phải tải). ECAPA của Antigravity (82,8 % trên `nguoi_2611`) tăng cảnh báo trên tệp thật 13,6 → 30,2 %, cần cấu hình đóng băng mới | có; S3 cần tải | vừa | S3: duyệt tải |
| 20 | Nói chồng | en 20 %: 8/12; tỉ lệ ước từ xác suất khung bị thấp ở en | Kiểm lại cách quy xác suất khung ra tỉ lệ thời gian (ngưỡng khung, làm mượt), **không đổi ngưỡng 10 %** | `p1_k1bosung_v1` | thấp | – |
| 16 | Loại âm thanh | AST gọi giọng hát là «Speech / Singing», 4/12 bài có hát bị nhận | **L1:** đặc trưng hát độc lập AST (độ ổn định cao độ, độ dài đoạn hữu thanh, rung giọng). AST nhạc + L1 hát → 04. Antigravity AT-MLP (Whisper-enc + AST, bắt 59 % ở chặn oan 1,1 %) cần nộp cấu hình đóng băng, chấm trên video **nhãn từ nguồn** | VocalSet (đã tải) + MUSAN | vừa | – |
| 17 | Kiểu nói | chưa có dữ liệu | Luật chốt trước: **thì thầm** = có lời nhưng không hữu thanh (HNR / CPP thấp, phổ nghiêng lên); **hát** = L1; **la hét** = F0 cao + năng lượng dịch lên cao tần, hiệu chỉnh trên AVID (có SPL đo được làm phép đo độc lập) | VocalSet, AVID (en). vi phải tự ghi (`KICH_BAN_TU_GHI_KIEU_NOI.md`) | vừa – cao | tuyển người tự ghi vi |
| 13 | SNR | E2 đạt «bắt rõ ≥ 80 %» trên test v5; chặn oan dồn ở 10–12 dB | **cài E2 vào `cond.py`** sau khi chọn cách đếm. SNR-GPU của Antigravity (HeteroLayerAttnSNR, z = 1,5) chỉ chấm được trên **bộ test mới** (v5 đã mở) | có; cần bộ test mới cho SNR-GPU | thấp (E2) | chọn cách đếm; duyệt cài |
| 14 | Nền | chặn oan nền nhạc / loa 10/101; nền «người khác nói» yếu | Đóng băng cấu hình nền (đồng thuận như SNR), rồi **mở hàng nền trên v5** (chưa mở) một lần | v5 có sẵn | thấp | duyệt mở v5 hàng nền |
| 21 | RT60 | dev: cảnh báo oan 3,4 %, bỏ sót 5,8 % | Đóng băng gbm_F1, **mở hàng vang trên v5** (chưa mở) một lần; RT60 nhãn đối chiếu C50 Brouhaha (Spearman −0,84) | v5 có sẵn | thấp | duyệt mở v5 hàng vang |
| 24 | Tốc độ phát | mốc 5–12 % / > 12 % chưa kiểm chứng | **Kiểm chứng mốc:** dựng ca đổi tốc độ ± 3 / 5 / 8 / 12 / 15 % (giữ cao độ và không giữ), đo tỉ lệ pipeline báo «đổi giọng cả file». Đổi tuyên bố giới hạn từ «suy ra» thành «đã đo» | dựng từ gốc có sẵn | vừa | duyệt dựng dữ liệu |
| 23 | Cách ghi | hợp đồng ghi «có thể bị báo nhầm là 03», chưa đo | **Đo hệ quả:** dựng ca tạm dừng ghi (nối hai lần ghi cùng người, cùng phòng), đổi thiết bị (đổi đáp tuyến micro), micro xa > 2 m (RIR xa); đo tỉ lệ báo 03 / 02 nhầm. Ghi số vào tuyên bố giới hạn | dựng từ gốc + RIR có sẵn | vừa | duyệt dựng dữ liệu |

Hàng 23 và 24 theo hợp đồng là «không tự kiểm được». Cải thiện ở đây là **đo hệ quả để tuyên bố giới hạn có số**, không phải thêm bộ chặn.

---

## 3. Thứ tự đề xuất

| đợt | hàng | việc | vì sao trước |
|---|---|---|---|
| **A** (rẻ, dữ liệu sẵn) | 11, 9, 15, 20 | cài F′; B4; V4b; sửa quy đổi nói chồng | DSP / hậu xử lý, chấm chung khoảng 25 phút GPU mỗi lượt; lên ngay 12/24 |
| **B** (mở v5 một lần) | 13, 14, 21 | đóng băng E2 / nền / vang → mở v5 hàng nền + vang; cài E2 | v5 đã dựng và kiểm nhãn; chỉ cần chốt cấu hình |
| **C** (mô hình, GPU) | 19, 16, 12 | S2 (→ S3), L1, M12b | cần dựng bộ chọn mới hoặc tải thêm |
| **D** (dữ liệu mới) | 17, 23, 24 | luật Kiểu nói + AVID / VocalSet; dựng ca tốc độ phát / cách ghi | cần người tự ghi vi và duyệt dựng dữ liệu |
