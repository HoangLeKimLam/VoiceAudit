# Phân tích Nguyên nhân Gốc và Đề xuất Phương pháp cho Lane P4 (Phát hiện GHÉP & XOÁ lời)

> Tài liệu phản hồi trực tiếp cho đề bài `/data/work/longvnm/local/VoiceAudit_longvnm/lanes/P4/moi_0612/GUI_GEMINI_1112.md`. Mọi phân tích tuân thủ nghiêm ngặt ràng buộc §6 (không soi tập đánh giá, giữ cố định bộ giải mã phân vị 0,5 % của P0, mọi phương pháp có Bước 0 < 2 giờ kèm cổng qua/trượt đặt trước).

---

## 1. Phân tích nguyên nhân gốc cho 6 chỉ tiêu chưa đạt (và giới hạn vật lý không thể vượt bằng âm thanh đơn thuần)

### Bảng tổng hợp bản chất nút thắt theo từng chỉ tiêu

| Chỉ tiêu | Hiện trạng vs Cần | Tín hiệu (vật lý) | Mô hình / Biểu diễn / Dữ liệu học | Chấm điểm / Kiến trúc / Giải mã | Đạt được bằng âm thanh đơn thuần? |
|---|---|---|---|---|---|
| **7b F1 dòng xoá (vi)** | **0,569** vs ≥ 0,65 *(en: 0,709)* | ~15 % (các ca xoá giữa 2 khoảng nghỉ tự nhiên, không lưới) | **~55 %** (mù pha/LPC của Mel-SSL; xung đột nhãn âm `rút lặng`; thiếu ngữ điệu-thanh điệu vi) | **~30 %** (nghẽn đề cử đỉnh tầng 1; ~200+ FP dòng xoá đè lên mép ghép & tệp 02) | **CÓ** (kỳ vọng lên 0,65–0,69) |
| **Req 10 phần lane (vi)** | **0,661 / 0,675** vs ≥ 0,78 *(en: 0,815)* | ~10 % | **~50 %** (~220–250 mối xoá không đỉnh trong 330 ca bỏ sót) | **~40 %** (80 ca đúng chỗ sai loại = +0,058; 60 ca lệch mép > 500 ms do `A1R` tối ưu IoU thay vì ngưỡng cứng 500 ms) | **CÓ** (cần gỡ đồng thời 3 nhóm lỗi: +146/1 387 thao tác) |
| **Mối xoá qua kênh app** *(và thay Zalo)* | **xoá vi ×0,17–0,33; en ×0,28–0,48**; thay Zalo vi ×0,54 vs ≥ ×0,60 | **~65 % ở mối xoá** (WebRTC NS/CNG + CELP xoá sạch lưới MDCT, nền lặng, đuôi vang và xung cắt) | **~35 % ở xoá / ~80 % ở thay Zalo** (chưa học chuỗi WebRTC-APM + Opus-SILK/AMR-WB + PLC âm tính) | ~0 % | **Thay Zalo: CÓ.** **Mối xoá app ≥ ×0,60: KHÔNG THỂ từ âm thanh đơn thuần nếu $\alpha_{\text{cắt-lặng/lưới}} > 0,40$** (chứng minh dưới đây) |
| **Bộ sửa tay** | **vi LLM 50–53 %, mô phỏng 29–38 %; en 52–57 %** vs ≥ 60 % | **~45 %** (cắt có chọn lọc ngữ nghĩa + cross-fade 10–30 ms trong nền phòng tĩnh cùng bản ghi) | **~45 %** (mô hình học trên vết cắt cứng butt-splice nên mù khi gặp cross-fade 10–40 ms & ghép copy-move nội tệp) | ~10 % | **Một phần KHÔNG THỂ** (xoá giữa 2 khoảng lặng có cross-fade, không lưới/ENF). **Tổng thể mốc ≥ 60 %: CÓ CƠ HỘI ĐẠT** trên `en` và `vi LLM`, rất khó trên `vi mô phỏng` nếu đa số là xoá cross-fade trong lặng |
| **Độ bất ổn Req 4** | **vi 2,68 % (P=0,69); en 2,78 % (P=0,64)** vs ≤ 3 % | 0 % | ~20 % (nhạy với `rút lặng` 01) | **~80 %** (`LEN` chèn dòng *sau* giải mã vượt ngân sách 0,5 %; trượt phân vị bậc $k \approx 2,3$/fold; hợp rời rạc $\text{FP}_{\text{ghep}} \cup \text{FP}_{\text{xoa}}$) | **CÓ** (hoàn toàn do thống kê bậc cực trị & rò ngân sách sau giải mã) |
| **RTF trên CPU** | **1,9–3,0** vs ≈ 0,06 (4 nhân, RAM ≤ 8 GB) | 0 % | ~20 % (`FT-4v` cài LoRA trong thân buộc chạy lại cả XLS-R) | **~80 %** (~10 lượt chạy mạng lớn FP32 tuần tự + 3 seed riêng lẻ + quét lưới MDCT 44,1/48 kHz toàn tệp) | **CÓ** (bắt buộc đổi sang kiến trúc thác 2 tầng dùng chung thân XLS-R của P0) |

---

### Giải phẫu chi tiết từng chỉ tiêu

#### 1.1. `7b vi` (0,569 vs ≥ 0,65; trong khi `en` đạt 0,709) — Giới hạn của **Biểu diễn Mô hình + Kiến trúc Thác Đề Cử + Nhiễu Chéo Liên Kênh**
Khác biệt bản chất giữa `ghép` và `xoá`: ở **ghép** $[t_1, t_2]$, toàn bộ đoạn giữa mang trường âm học ngoại lai (khác RIR phòng, mic, SNR, codec gốc) kéo dài hàng chục–trăm khung 20 ms. Ngược lại, ở **xoá** $t_0$, hai phía $t < t_0$ và $t > t_0$ có **cùng người nói, cùng mic, cùng phòng, cùng SNR, cùng lịch sử kênh** — dấu vết chỉ tồn tại đúng tại lân cận điểm nối $t_0$. Bốn nguyên nhân gốc khiến `7b vi` kẹt ở 0,569 và tạo khoảng cách -0,140 so với `en`:

1. **«Mù pha và mù vi cấu trúc» của các thân Mel-SSL trên 68,8 % tệp không có lưới codec (Giới hạn biểu diễn mô hình):**
   - `w2v-BERT 2.0` và `Zipformer` đều lấy đầu vào **80-bin log-Mel filterbank (cửa sổ 25 ms, gộp khung 20–40 ms, kèm tích chập chiều sâu Conformer kernel 31 = 620 ms)**, tức là **xoá 100 % thông tin pha STFT, xung phần dư kích thích LPC ($e_{\text{LPC}}$), bước nhảy pha chu kỳ thanh môn (glottal pitch-cycle slip $\Delta\phi_{F_0}$), và vi gián đoạn đạo hàm sóng dưới 20 ms** ngay trước tầng 1. `XLS-R` dùng bộ trích đặc trưng CNN đóng băng huấn luyện theo mục tiêu bất biến đơn vị tiếng nói.
   - Khi 1 749 / 2 543 tệp sửa `vi` không có lưới MDCT (§4.3), mọi mối xoá không tạo gai năng lượng phổ biên độ Mel rộng đều trở nên vô hình ở mức tín hiệu đối với cả 3 thân mạng.
2. **Nghẽn cổ chai ở Tầng 1 đề cử đỉnh — giải thích trực tiếp §4.1 (Giới hạn kiến trúc chấm):**
   - Theo §3, `LoRA w2v-BERT 2.0` (đoạn 6 s) và `MULCQG` **chỉ được chấm quanh các đỉnh đề cử của Tầng 1** (`trung bình z của XLS-R + Zipformer`). `Zipformer` là mô hình ASR lấy mẫu xuống 40 ms (25 Hz) được huấn luyện để làm trơn gián đoạn, còn `XLS-R` rất nghèo dữ liệu tiếng Việt.
   - Bất kỳ mối xoá nào không lọt vào top đỉnh Tầng 1 sẽ **không bao giờ được `w2v-BERT` hay `MULCQG` chấm** (logit tầng 2 = 0). Vì vậy khi nâng ngân sách P0 từ 0,5 % lên 2 % (§4.1), ngưỡng hạ xuống nhưng vùng không được chấm vẫn phẳng lì (7b chỉ nhích 0,569 → 0,579).
3. **Nghịch lý triệt tiêu đỉnh do mẫu âm khó «rút lặng» nhãn `01` (Giới hạn hàm mục tiêu / dữ liệu học):**
   - Cục bộ trong cửa sổ vài trăm ms quanh một vết cắt nằm giữa khoảng nghỉ, bản **«rút lặng» (`01`)** và bản **«xoá một cụm từ nằm giữa hai khoảng nghỉ» (`03`)** có dấu vết gián đoạn vật lý **giống hệt nhau**.
   - Khi ép một đầu nhị phân đơn của `w2v-BERT` gán `rút lặng → 0` và `xoá → 1` mà không tách riêng bài toán *«có vết cắt»* khỏi *«có mất lời qua khoảng nghỉ»*, mạng học đường tắt an toàn để tránh phạt mẫu âm khó: **hễ thấy vết cắt rơi vào vùng lặng/nghỉ âm tiết thì kéo logit về $-\infty$ (không tạo đỉnh)**.
   - Tiếng Anh là ngôn ngữ trọng âm (*stress-timed*), nối âm liên từ mạnh và giàu dữ liệu tiền huấn luyện trong `XLS-R`/`w2v-BERT`, nên cắt từ tạo gãy đồng cấu âm (*coarticulation*) rõ rệt (7b `en` = 0,709). Tiếng Việt là ngôn ngữ đơn lập, phân tiết (*syllable-timed*), rất nhiều tắc thanh hầu và khoảng nghỉ ngắn giữa các tiếng; dấu hiệu xoá nằm ở **đồng cấu âm thanh điệu (6 thanh), độ kéo dài vần cuối cụm hơi và chất giọng thanh môn (H1-H2, CPP)** — thứ mà Mel-SSL đa ngữ hiện nắm rất yếu.
4. **Hao hụt Precision khổng lồ từ ~200+ dòng xoá giả nằm trong tệp `03`/`02` (Giới hạn giải mã độc lập 2 kênh):**
   - Giải phương trình $F_1 = \frac{2\text{TP}}{2\text{TP} + \text{FN} + \text{FP}} = 0,569$ với $N_{\text{xoa}} \approx 640\text{–}690$ và $\text{FN}_{\text{xoa}} \approx 250\text{–}290$ suy ra **$\text{FP}_{\text{xoa}} \approx 200\text{–}300$ dòng xoá báo sai**!
   - Vì trên tệp thật `01`, ngân sách 0,5 % chỉ cho phép ~3 tệp có báo nhầm, **> 98 % số FP kéo tụt `7b vi` nằm ngay trên hai mép của ~700 đoạn `ghép` trong tệp `03` (§4.5) và trên tệp `02`**, do P0 giải mã hai cột `ghep` và `xoa` độc lập trong khi mỗi đoạn ghép chứa tới **2 điểm cắt vật lý**.

---

#### 1.2. `Req 10 vi` (0,661 / 0,675 vs ≥ 0,78) — Giới hạn cộng hưởng của **Mô hình (Recall xoá) + Giải mã liên kênh + Lệch hàm mục tiêu của `A1R`**
Từ phân rã §4.2 trên 1 387 thao tác: $1 - \frac{330 + 80 + 60}{1387} = \frac{917}{1387} = 0,6611$. Để từ 0,675 (~936 thao tác) lên ≥ 0,780 (1 082 thao tác), **bắt buộc phải gỡ thêm ≥ +146 thao tác** từ cả 3 giỏ lỗi:
- **Giỏ 1 — 330 ca bỏ sót hẳn (+0,238 dư địa):** Phần lớn là các mối xoá không đỉnh ở §1.1. Nếu không tăng recall xoá, ngay cả khi sửa tuyệt đối 100 % Giỏ 2 + Giỏ 3 ($80 + 60 = 140$ ca) cũng chỉ chạm $917 + 140 = 1057 / 1387 = 0,762 < 0,78$.
- **Giỏ 2 — 80 ca đúng vị trí nhưng sai loại (+0,058 dư địa):** Xảy ra hai chiều: (a) mối `xoá` sắc tạo biến động làm cột `ghep` bắt nhầm thành một đoạn ghép ngắn sát điểm cắt trong khi `xoa` dưới ngưỡng; (b) đoạn `ghép` cùng kênh/cùng tệp chỉ lộ 1 mép nên `xoa` bắt mà `ghep` trượt.
- **Giỏ 3 — 60 ca lệch mép > 500 ms (+0,043 dư địa, ~54 ca là «mép kia» của dòng ghép):** **Lỗi lệch hàm mục tiêu ở `A1R`!** Hiện tại `Req 11 (IoU dòng ghép)` đã dư chuẩn (`0,827` vs ≥ 0,80), vì `A1R` là HGB được huấn luyện để **dự đoán IoU** (§3). Trên một đoạn ghép dài 6 giây, nếu một mép trượt 650 ms vào khoảng lặng kế bên thì $\text{IoU} = 6,0 / 6,65 = 0,902$ (vẫn cực cao nên `A1R` không phạt!), nhưng **`Req 10` có vách đá nhị phân cứng tại 500 ms bất kể độ dài đoạn**. Tối ưu IoU làm `A1R` thờ ơ với lỗi trượt mép 500–900 ms trên các đoạn ghép dài.

---

#### 1.3. `Nhóm điều kiện kênh` (`mối xoá app`: vi ×0,17–0,33, en ×0,28–0,48; `mối thay Zalo` vi ×0,54 vs ≥ ×0,60) — **CHỈ TIÊU CHẠM TRẦN VẬT LÝ TÍN HIỆU Ở MỐI XOÁ APP**
Khi một tệp đã sửa đi qua Zalo / WhatsApp / VoLTE, chuỗi xử lý thực tế gồm: **Bộ lọc thông cao HPF (80–120 Hz) $\to$ WebRTC Noise Suppression (NS) + VAD/DTX/Comfort Noise (CNG) + AGC $\to$ Bộ mã hoá tiếng nói tham số CELP / SILK (AMR-WB 12,65–23,85 kbps hoặc Opus-SILK 12–20 kbps, khung 20 ms) $\to$ Jitter Buffer / NetEQ Packet-Loss Concealment (PLC)**.
- **Vì sao `mối thay Zalo` (×0,54) ĐẠT ĐƯỢC ≥ ×0,60 (Giới hạn mô hình/đặc trưng):** WebRTC NS xoá nhiễu nền *trong khoảng lặng*, làm mất đặc trưng so sánh nền lặng hai phía của bộ HGB 44 đặc trưng hiện tại. Tuy nhiên, **đặc trưng vang phòng sớm (early RIR 5–50 ms) và đáp ứng tần số mic tích chập trực tiếp vào hài âm tiếng nói hữu thanh** vẫn sống qua Opus/AMR-WB. Huấn luyện kèm mô phỏng WebRTC-APM + đặc trưng RIR trên khung hữu thanh đủ kéo ×0,54 vượt ×0,60.
- **Chứng minh vì sao `mối xoá qua kênh app ≥ ×0,60` (đặc biệt trên `vi`) KHÔNG THỂ ĐẠT BẰNG ÂM THANH ĐƠN THUẦN nếu tỷ lệ xoá tại khoảng nghỉ/lưới $\alpha > 0,40$ (Giới hạn thông tin tín hiệu):**
  Gọi tập các mối xoá bắt được ở kênh gốc gồm hai phần rời nhau:
  1. Tỷ lệ $\alpha$: các mối xoá **cắt từ khoảng nghỉ sang khoảng nghỉ với ngữ điệu hợp lý**, ở kênh gốc bắt được **chỉ nhờ** lệch pha lưới MDCT (`MULCQG`/`LEN`), gai sóng vi mô tại điểm nối, hoặc bước nhảy nhiễu nền trong khoảng lặng.
  2. Tỷ lệ $1 - \alpha$: các mối xoá **cắt ngang âm tiết / gãy đồng cấu âm formant hoặc gãy quỹ đạo $F_0$ – nhịp thở**.

  Sau khi qua kênh app gọi: (i) giải mã rồi mã hoá lại bằng CELP/SILK 20 ms xoá **100 % bit thông tin** của lưới MDCT gốc; (ii) HPF xoá nền DC và ENF 50/60 Hz cơ bản; (iii) WebRTC NS + CNG thay thế hoàn toàn khoảng lặng bằng nhiễu tiện nghi nhân tạo hoặc sàn 0, xoá sạch cả bước nhảy nền lặng lẫn đuôi vang RIR trong khoảng nghỉ; (iv) bộ lọc tuyến tính LP bậc 10–16 của CELP nội suy trơn qua biên khung, còn bản thân tệp thật `01` qua app gọi lại xuất hiện các vết nối bù mất gói **NetEQ PLC** có cấu trúc vật lý y hệt một mối xoá ngắn + cross-fade! Còn thông tin ngữ nghĩa văn bản chỉ đạt AUC 0,65–0,70 (§4.3), tức theo bất đẳng thức Neyman–Pearson ($d' \approx 0,66$) tại ngân sách báo nhầm tệp 0,5 % (ngưỡng cực trị trên ~50 ranh giới tiếng/tệp tương đương $z \approx 3,8$), tỷ lệ bắt ở phần $\alpha$ xấp xỉ **< 0,5 % ($\approx 0$)**.
  Do đó, ngay cả một **bộ dò tối ưu lý thuyết (Oracle)** giữ được 100 % các ca gãy đồng cấu âm/ngữ điệu qua codec thoại cũng bị chặn trên bởi:
  $$\frac{\text{Recall}_{\text{kênh app}}}{\text{Recall}_{\text{kênh gốc}}} \le 1 - \alpha$$
  Trên tiếng Việt (ngôn ngữ đơn lập nhiều nghỉ ngắn, cộng thêm kênh gốc đang được `MULCQG`/`LEN` gánh phần lớn trên 31 % tệp có lưới), nếu $\alpha > 0,40$ (rất khả dĩ $\alpha \in [0,45;\; 0,65]$), thì **trần vật lý tuyệt đối từ âm thanh đơn thuần là $< 0,60$**. *(Ta vẫn có thể nâng `vi` từ ×0,17–0,33 lên ~×0,42–0,52 và `en` từ ×0,28–0,48 lên ~×0,52–0,62 bằng huấn luyện bất biến WebRTC+CELP ở Phương pháp 7, nhưng cần đo ngay $\alpha$ ở §3 để xác nhận trần vật lý).*

---

#### 1.4. `Bộ sửa tay` (vi LLM 50–53 %, mô phỏng 29–38 %; en 52–57 % vs ≥ 60 %) — **Nửa giới hạn Tín hiệu, nửa lỗi Huấn luyện lệch phân phối vết cắt**
- **Phần KHÔNG THỂ bắt bằng âm thanh đơn thuần (Giới hạn tín hiệu):** Khi người sửa (hoặc LLM chọn điểm cắt ngữ nghĩa hoàn chỉnh) thực hiện **xoá** (hoặc đảo vị trí không lặp trong cùng một bản ghi gốc chưa nén / nén lại toàn tệp 1 lần sau sửa), đặt điểm cắt tại hai khoảng nghỉ tự nhiên có nhịp thở tương thích, và áp **cross-fade công suất đều 15–30 ms trên nền phòng tĩnh** (không có sóng hài lưới điện ENF do thu bằng điện thoại pin + lọc HPF), thì hai phía vết cắt cùng phòng, cùng mic, cùng người nói, không lưới kép, không xung biên, ngữ pháp trôi chảy $\implies D_{\text{KL}}(P_{\text{sửa}} \,\|\, P_{\text{thật}}) \approx 0$ tại FPR 0,5 %.
- **Vì sao tổng thể chỉ tiêu ≥ 60 % VẪN CÓ KHẢ NĂNG ĐẠT ở `en` (đang 52–57 %, chỉ thiếu 3–8 %) và `vi LLM` (50–53 %, thiếu 7–10 %):** Dữ liệu huấn luyện tự động hiện tại chủ yếu ghép nối cứng (*butt-splice*), khiến các đầu mạng lệ thuộc vào xung phổ tần số cao tại điểm cắt. Khi bộ sửa tay dùng **cross-fade 10–40 ms hoặc cắt tại điểm qua không (zero-crossing)**, mạng mù ngay cả khi hai bên vẫn còn lệch RIR/kênh (ở ca chèn/thay), lặp đoạn nội tệp (*copy-move*), hoặc gãy thanh điệu/formant (ở ca xoá). Bổ sung tăng cường cross-fade/WSOLA + tự tương đồng nội tệp (Phương pháp 2 & 6) hoàn toàn có thể bù 5–12 điểm % còn thiếu.

---

#### 1.5. `Độ bất ổn của Req 4` (vi 2,68 %, 1 nền 3,14 %, P=0,69; en 2,78 %, P=0,64 vs ≤ 3 %) — **100 % Giới hạn Thống kê Bậc Cực Trị & Lỗ hổng `LEN` Hậu Giải Mã**
Kiểm chứng toán học chính xác con số trong bảng §2:
- Với $N_{01,\text{vi}} = 581$, trung bình $\hat{p} = 0,0268$ (~15,6 tệp thật bị báo), độ lệch chuẩn nhị thức khi bootstrap theo tệp là $\sigma = \sqrt{\frac{0,0268 \times 0,9732}{581}} = \mathbf{0,670\,\%} \implies Z = \frac{3,00 - 2,68}{0,670} = 0,478 \implies \Phi(0,478) = \mathbf{0,684}$ (**khớp chính xác `P = 0,69`**!).
- Với $N_{01,\text{en}} = 679$, $\hat{p} = 0,0278$ (~18,9 tệp), $\sigma = \sqrt{\frac{0,0278 \times 0,9722}{679}} = \mathbf{0,631\,\%} \implies Z = \frac{3,00 - 2,78}{0,631} = 0,349 \implies \Phi(0,349) = \mathbf{0,636}$ (**khớp chính xác `P = 0,64`**!).
- **Truy tìm ~4 tệp thật bị báo lố ngân sách:** Kênh `02` của lane khác chiếm ~1,03 % (6 tệp `vi`, 7 tệp `en`). Ngân sách danh định của P4 chỉ là $0,5\,\% (\text{ghép}) + 0,5\,\% (\text{xoá}) \le 1,00\,\%$, tổng lý thuyết $\le 2,03\,\%$ (tương ứng $P(\le 3\,\%) \approx 0,95$!). Khoảng **+0,65 % đến +1,10 % (4–6 tệp thật bị báo dôi ra)** đến từ 3 nguồn:
  1. **`LEN` «thêm dòng sau giải mã» (§3):** Đi vòng qua ngưỡng phân vị 0,5 % của P0! Mỗi tệp thật `01` có **«rút lặng»** (§4.6) làm lưới nhảy pha bị `LEN` chèn dòng trực tiếp sau giải mã đều cộng thẳng vào `Req 4` ngoài ngân sách!
  2. **Trượt phân vị mẫu nhỏ ở bậc cực trị $k \approx 2,3$:** Trong 5-fold OOF, mỗi fold train chỉ có $465$ tệp `01` ($465 \times 0,005 = 2,325$ tệp). Tổng tuyến tính nhiều logit không chặn trên (`z_tầng1 + w2v + MULCQG`) có đuôi rất nặng trên các tệp `01` có tiếng động lạ/`rút lặng`, làm ngưỡng học trên 4 fold trượt sang fold thứ 5 từ 0,50 % lên 0,70–0,85 %.
  3. **Hợp rời rạc hai kênh:** Tệp `01` bị báo ở `ghep` và ở `xoa + LEN` không trùng nhau, nhân đôi thiệt hại lên `Req 4`.

---

#### 1.6. `RTF trên CPU` (vi 1,9–3,0; en 1,8–1,9 vs ≈ 0,06) — **100 % Giới hạn Kiến trúc Thực thi**
Ngân sách `0,06 RTF` trên CPU 4 nhân chỉ cho phép **60 ms tính toán cho mỗi giây âm thanh** (~6–12 GFLOPs). Hiện tại P4 đang cộng dồn 4 khối quá tải (§4.8):
1. `FT-4v` (0,54 RTF): Vì cài LoRA *bên trong* 12 tầng XLS-R nên không tái sử dụng được đầu ra XLS-R của P0 (vốn đã tốn 0,32 RTF), buộc chạy lại toàn bộ thân XLS-R từ đầu ở FP32.
2. `LoRA w2v-BERT xoá` (1,30 RTF): Chạy **3 seed độc lập** của mạng 600M tham số trên nhiều cửa sổ dài **6,0 s** (300 khung $\times$ 3 seed $\times$ ~3 đỉnh $\approx 20\text{ s}$ CPU cho một tệp 15 s = 1,33 RTF).
3. `Zipformer (3 seed) + whisper-small` (0,74 RTF): Tiếp tục chạy lặp 4 thân encoder trên CPU.
4. `Lưới MULCQG + LEN` (0,40 RTF): Nội suy lên 44,1 / 48 kHz rồi biến đổi MDCT + Viterbi toàn tệp trên miền thời gian.

Không một kỹ thuật lượng tử hoá INT8 (§5 dòng 12) hay chưng cất đơn lẻ (§5 dòng 15) nào gọt nổi 40 lần từ `2,5 → 0,06`; **bắt buộc** phải: (i) bám trực tiếp vào tensor ẩn 12 tầng XLS-R có sẵn của P0 bằng mạng nhánh nhẹ (*Side-Tuning*, 0 RTF thân mạng), (ii) gộp trọng số 3 seed về 1 mô hình (*LoRA-Soup*), (iii) lọc thác 2 tầng (*Early-Exit Cascade*) chỉ gọi `w2v-BERT` trên cửa sổ ngắn 2,4–2,8 s ở các đỉnh thực sự nghi ngờ, và (iv) tính pha lưới codec giải tích ngay ở 16 kHz bằng bộ lọc Goertzel 4 tần số (`< 0,005 RTF`).

*(Ghi chú về **ENF — tần số lưới điện 50/60 Hz** nêu ở đề bài: KHÔNG đề xuất làm nhánh chính vì > 90 % ghi âm di động dùng pin, cộng bộ lọc thông cao 80–120 Hz của mic/codec thoại cắt mất hài cơ bản 50/60 Hz, và tệp ngắn < 20 s không đủ độ phân giải tần số $\pm 0,02\text{ Hz}$. Tuy nhiên, nếu tệp có hài bậc cao 100/150/200 Hz của đèn/nguồn điện hoặc tiếng quạt tĩnh, bộ theo dõi trượt pha đa hài ở **Phương pháp 4** đã tự động bắt trọn dấu vết này mà không tốn chi phí riêng).*

---

## 2. Tám phương pháp đề xuất (xếp theo kỳ vọng Lãi / Chi phí từ cao xuống thấp)

> *Lưu ý cộng gộp:* Mức lãi kỳ vọng ghi cho từng phương pháp là so với nền hiện tại; khi ghép chung nhiều phương pháp cùng đánh vào một giỏ lỗi thì tổng lãi có độ bão hoà (ước tính tổ hợp toàn chuỗi: `7b vi` **+0,08–0,11** $\to$ **0,65–0,68**; `Req 10 vi` **+0,09–0,12** $\to$ **0,76–0,79**; `Req 4` **-0,4 % đến -0,7 %** với $P(\le 3\%) \ge 0,90$; `RTF` **≈ 0,055–0,075**).

---

### Phương pháp 1 (Hạng 1 ROI): Định tuyến Logit Liên Kênh Trước Giải Mã Bằng Kiểm Định Tô-pô Đảo Ngoại Lai Ba Miền $(L, M, R)$
- **Một câu ý tưởng:** Khử ~200+ dòng xoá giả trên mép ghép và cứu các ca «đúng chỗ sai loại» ngay trên hai cột điểm liên tục *trước khi P0 giải mã*, dựa trên bất biến tô-pô: **`ghép` $[t_1, t_2]$ là đảo âm học ngoại lai có 2 mép cắt ($L \sim R \not\sim M$)**, còn **`xoá` $t_0$ là chuyển tiếp 1 điểm cắt trên nền chủ đồng nhất ($L \sim R$, không có đảo ngoại lai $M$)**.
- **Cơ chế & khác biệt so với §5 (dòng 2, 3, 4):**
  - *Vì sao §5 thất bại:* NMS mù (dòng 2) thất bại vì tại mối `xoá` thật có biến động mạnh, cột `ghep` hay bắn nhầm một đoạn ghép ngắn cạnh đó, nên xoá mù giết nhầm mối xoá thật ngang số xoá giả (§4.5). Đầu 3 lớp theo khung (dòng 4) chết vì nhìn cục bộ quanh 1 điểm cắt thì mép ghép và mối xoá giống hệt nhau. NMS có điều kiện (dòng 3) đã chứng minh dư địa thật (**`7b vi` lên 0,5843 = +0,0153!**) nhưng trượt cổng vì **cắt cứng hậu giải mã**: trên ô «mối xoá kênh gốc» của bộ thực tế, khi `ghep` bắn nhầm và bộ phân loại cục bộ đoán sai là `ghép`, lệnh xoá cứng làm mất trắng 2 tệp!
  - *Khắc phục cơ học:* Với mọi đoạn đề cử ghép sơ bộ $\hat{I} = [t_1, t_2]$, trích vector đặc trưng kênh/phòng $\phi(\cdot)$ trên các khung hữu thanh từ **tầng sớm 1–4 của XLS-R P0** (tầng sớm mã hoá mic/phòng/SNR thay vì ngữ âm) cho miền trái $L = [t_1-\Delta, t_1]$, miền giữa $M = [t_1, t_2]$, miền phải $R = [t_2, t_2+\Delta]$, tính **Tỷ số Đảo Ngoại Lai**:
    $$\rho(L, M, R) = \frac{\min\big(d(\phi(L), \phi(M)),\; d(\phi(R), \phi(M))\big)}{d(\phi(L), \phi(R)) + \epsilon}$$
    1. **Chặn xoá giả ở mép ghép an toàn tuyệt đối:** Chỉ giảm logit `xoa(t)` trong vùng $\pm 120\text{ ms}$ quanh $t_1, t_2$ khi $\hat{I}$ vượt ngưỡng ghép cao, **có đủ bằng chứng biên ở cả hai đầu**, VÀ $\rho(L,M,R) > \gamma_{\text{cao}}$ (xác nhận $M$ khác môi trường với cả $L$ lẫn $R$). Trên tệp thuần xoá (như ô kênh gốc bộ thực tế), cả tệp thu từ một nguồn duy nhất nên $\rho \approx 1 < \gamma_{\text{cao}}$ $\implies$ **`xoa` được bảo vệ cấu trúc, không thể tụt tệp ở ô thuần xoá**!
    2. **Chuyển hướng cứu ca sai loại:** Khi `ghep` chỉ nhô đoạn ngắn một phía, $\rho \approx 1$ (không có đảo ngoại lai) nhưng có đỉnh cắt sắc trùng vị trí `xoa` cận ngưỡng, cộng bù log-odds có kiểm soát sang `xoa(t)` trước khi P0 lấy phân vị.
  - *Sống qua codec thoại:* **Có**, miễn là đoạn ghép $M$ khác RIR phòng, cường độ giọng hoặc màu phổ gốc so với $(L, R)$.
- **Chỉ tiêu nhắm tới & lãi kỳ vọng:** `7b vi` **+0,015 đến +0,028** (tăng mạnh Precision mà không mất TP như dòng 3 §5); `Req 10 vi` **+0,015 đến +0,025** (gỡ ~20–35 trong 80 ca sai loại).
- **Bước 0 định giá rẻ (< 1 giờ CPU, 0 GPU):** Chạy hoàn toàn ngoại tuyến trên các cột điểm OOF đã lưu + trung bình/phương sai phổ MFCC bậc thấp (hoặc tầng 1–4 XLS-R nếu đã cache) trên 5 fold `vi`; khớp bộ định tuyến 6 đặc trưng (Logistic/HGB nông `max_depth=3`) chặt trong từng fold train.
  - *Cổng qua:* `7b vi` **≥ +0,012**, `Req 10 vi` **≥ +0,010**, tệp `01` bị báo ≤ nền + 0, và trên tập con các tệp OOF *chỉ chứa thao tác xoá*, số tệp bắt được giảm **0 tệp**.
- **Chi phí:** 0 GPU-giờ; **+0,001 CPU-RTF**; RAM < 20 MB.
- **Rủi ro chính:** Đoạn ghép copy-move lấy từ *chính tệp đó* có $\rho \approx 1$ nên không kích hoạt nhánh dập xoá giả ở hai mép (nhưng được xử lý riêng ở Phương pháp 2). Rủi ro tăng báo nhầm `01` gần bằng 0 vì P0 tính lại ngưỡng phân vị 0,5 % trực tiếp trên cột điểm mới.
- **Tài liệu tham khảo:** Zhao, H., Chen, Y., Wang, R., & Malik, H. (2017), *"Audio splicing detection and localization using environmental signature"*, Multimedia Tools and Applications (đối chiếu chữ ký môi trường đa đoạn); Zhang, L. et al. (2022), *PartialSpoof*, IEEE/ACM TASLP.

---

### Phương pháp 2 (Hạng 2 ROI): Tối Ưu Bộ Chọn Mép `A1R` Theo Ngưỡng Cứng 500 ms Kèm Ma Trận Tự Tương Đồng Kênh Toàn Tệp & Đường Chéo Copy-Move
- **Một câu ý tưởng:** Gỡ trực tiếp giỏ **60 thao tác lệch mép > 500 ms** (§4.2) và các ca **ghép chèn lấy từ chỗ khác trong cùng tệp (`bộ sửa tay`)** bằng cách đổi mục tiêu học của `A1R` từ thuần IoU sang xác suất trúng cổng $\le 500\text{ ms}$, kết hợp ma trận tự tương đồng môi trường toàn tệp $S \in \mathbb{R}^{M \times M}$.
- **Cơ chế & khác biệt so với §5 (dòng 10 — GLR/CUSUM):**
  - *Vì sao GLR/CUSUM chỉ có trần +0,039 và thực tế thấp hơn:* CUSUM quét tuần tự 1 chiều từ mép đã biết nên dễ trượt qua khoảng lặng 500–900 ms ở mép còn lại; đồng thời `A1R` hiện tối ưu **IoU**, mà trên đoạn ghép dài 5–10 s, sai số mép 650 ms chỉ làm giảm IoU < 0,09 nên `A1R` chọn ứng viên nuốt luôn khoảng lặng kế bên (đạt `Req 11 = 0,827` nhưng rớt vách cứng 500 ms của `Req 10`!).
  - *Cơ chế mới:*
    1. Chia các khung hữu thanh toàn tệp thành các khối 200 ms, tính ma trận tương đồng cosin $S_{ij} = \cos(\phi_{\text{env}}(i), \phi_{\text{env}}(j))$ từ tầng 1–4 XLS-R P0 + độ nghiêng phổ. Một đoạn ghép ngoại lai $[t_1, t_2]$ tạo **khối bàn cờ hạng thấp** trên toàn tệp (mọi khối ngoài $[t_1, t_2]$ ở cả đầu và cuối tệp dài 5 phút đều giống nhau, khác khối trong $[t_1, t_2]$), giúp ghim cặp biên $[t_1, t_2]$ sát mép tiếng nói thay vì trôi theo khoảng lặng.
    2. **Bắt ghép nội tệp (*copy-move*, §1 «lấy từ chỗ khác hay tệp khác»):** Tìm dải chéo phụ $\max_{k \neq 0} \frac{1}{L}\sum_{m} S^{\text{pitch+formant}}_{i+m,\, i+m+k}$ (Yan et al., 2019). Khi người sửa tay copy một cụm từ từ phút thứ 1 dán sang phút thứ 3 kèm cross-fade 20 ms, mọi đặc trưng phòng/mic/người nói đều bất lực vì cùng 1 bản ghi, nhưng **vân chéo phụ tự tương đồng** phát hiện chính xác cả đoạn chèn lẫn hai mép!
    3. Đổi nhãn huấn luyện HGB `A1R` trên 24 đề cử mép sang $y_{\text{A1R}} = 0,35\,\text{IoU} + 0,65\,\mathbb{I}(|\hat{t}_1 - t_1| \le 0,5\text{ s}) \cdot \mathbb{I}(|\hat{t}_2 - t_2| \le 0,5\text{ s})$.
  - *Sống qua codec thoại:* **Có** (vân tự tương đồng pitch/formant và khối tương đồng toàn cục trên khung hữu thanh rất bền qua Opus/AMR-WB).
- **Chỉ tiêu nhắm tới & lãi kỳ vọng:** `Req 10 vi` **+0,015 đến +0,030** (~20–40 ca từ giỏ lệch mép > 500 ms + ghép copy-move); `Bộ sửa tay (chèn)` **+4 đến +8 điểm %**; `Req 11` giữ ≥ 0,815 (đang có đệm +0,027 trên mốc 0,80).
- **Bước 0 định giá rẻ (< 1 giờ CPU, 0 GPU):** Kiểm tra ngay trên 24 đề cử mép sẵn có của `A1R` trên OOF `vi` xem trần chọn đúng $\le 500\text{ ms}$ là bao nhiêu, rồi huấn luyện lại HGB `A1R` với hàm mục tiêu hỗn hợp + 4 đặc trưng độ tương phản khối $S_{ij}$ & đỉnh chéo phụ copy-move.
  - *Cổng qua:* `Req 10 vi` **≥ +0,012**, `Req 11 vi` tụt **≤ 0,005** (hoặc luôn ≥ 0,815), tệp `01` bị báo **không đổi (+0)** (vì nhánh chọn mép chỉ chỉnh ranh giới dòng đã vượt ngưỡng!).
- **Chi phí:** 0 GPU-giờ; **+0,002 CPU-RTF** (nhân ma trận $M \times M$ với $M \le 750$ cho tệp 5 phút mất < 3 ms bằng BLAS); RAM < 30 MB.
- **Rủi ro chính:** Nếu bơm điểm copy-move vào cột phát hiện `ghep` có thể chạm phải các cụm từ lặp tự nhiên (*«ờ ờ», «vâng vâng»*) trên tệp `01` $\implies$ chỉ kích hoạt đặc trưng copy-move khi độ dài đoạn khớp liên tục $\ge 350\text{ ms}$ và khoảng cách lệch pha $F_0$/vi thời gian gần mức bản sao số (< 1 % co giãn).
- **Tài liệu tham khảo:** Yan, Q., Yang, R., & Huang, J. (2019), *"Robust Copy-Move Detection of Speech Recording Using Similarities of Pitch and Formant"*, IEEE TIFS 14(9); Moussa, D. et al. (2023), *"Point to the Hidden: Exposing Speech Audio Splicing via Signal Pointer Nets (SigPointer)"*, Interspeech 2023.

---

### Phương pháp 3 (Hạng 3 ROI): Nội Tuyến Hoá `LEN` Trước Ngưỡng Phân Vị & Nén Đuôi Cực Trị Từng Mô Hình Con (Ổn định `Req 4` & Hạ Ngưỡng Cột Xoá)
- **Một câu ý tưởng:** Đưa `LEN` từ chế độ *«chèn dòng sau giải mã»* (vượt rào ngân sách 0,5 %) vào *bên trong* cột điểm liên tục `xoa(t)` trước khi P0 tính phân vị, kết hợp hàm nén đuôi lõm từng thành phần và trọng số khoảng cách tới tiếng nói để chặn bản `rút lặng` (`01`) ghim trần ngưỡng.
- **Cơ chế & khác biệt so với §5 (dòng 1, 5, 13):**
  - *Vì sao §5 thất bại:* Chuẩn hoá nội tệp $L - \lambda Q_{90}$ (dòng 5) nâng vọt điểm của các tệp `01` phòng thu cực sạch khi có một tiếng thở nhẹ ($Q_{90}$ rất âm bị trừ đi biến thành đỉnh dương khổng lồ!); ngưỡng Gumbel theo độ dài (dòng 13) làm tệp ngắn ghim ngưỡng.
  - *Cơ chế mới không đụng bộ giải mã P0:*
    1. **Bịt lỗ rò ngân sách của `LEN`:** Biến tỷ số log-likelihood đổi trạng thái Viterbi của `LEN` tại điểm chuyển lưới thành một số hạng cộng có trọng số $w_{\text{speech}}(t) = \exp(-\text{dist\_to\_voiced}(t) / 0,25\text{ s})$ vào `xoa(t)` *trước* bước tính ngưỡng P0. Các vết cắt `rút lặng` (`01`) nằm sâu giữa khoảng lặng dài (> 300 ms cách tiếng nói) bị triệt giảm tự nhiên, và tổng báo nhầm của `xoa + LEN` bị khóa cứng vào đúng 0,5 % của P0!
    2. **Nén đuôi cực trị trước khi cộng gộp (Pre-Fusion Concave Soft-Clamping):** Thay vì cộng thẳng $z_{\text{tầng1}} + \text{logit}_{\text{w2v}} + \text{logit}_{\text{MULCQG}} + \text{logit}_{\text{LEN}}$ (nơi một mô hình con bị kích thích giả $+12\sigma$ trên một tệp `01` đơn lẻ đủ xuyên thủng tổng ngưỡng!), áp hàm đơn điệu lõm $g_m(u) = \tau_{m,95} + \beta_m \ln\big(1 + e^{(u - \tau_{m,95})/\beta_m}\big)$ cho phần vượt phân vị 95 % (ước lượng trên `01` của fold train) của **từng mô hình con** trước khi cộng. Một đỉnh chỉ vượt ngưỡng tổng 99,5 % khi có **sự đồng thuận của $\ge 2$ nguồn chứng cứ**, vừa giảm phương sai trượt ngưỡng giữa các fold vừa **kéo thấp ngưỡng tệp thật hạng 3 của cột xoá**, mở thêm recall cho `7b`!
- **Chỉ tiêu nhắm tới & lãi kỳ vọng:** `Req 4` giảm **0,30 % – 0,65 %** (bớt 2–4 tệp thật bị báo/nền, kéo $P(\le 3\,\%)$ từ `0,64–0,69` lên **0,88–0,95**); `7b vi` tăng phụ thêm **+0,008 đến +0,015** nhờ hạ trần ngưỡng bị `rút lặng` ghim.
- **Bước 0 định giá rẻ (< 45 phút CPU, 0 GPU):** Thống kê bảng tệp `01` bị báo trên OOF `vi` và `en` hiện tại (tách riêng số tệp do `LEN` hậu giải mã), rồi chạy thử nội tuyến hoá `LEN` + soft-clamping trên các mảng điểm OOF sẵn có.
  - *Cổng qua:* `Req 4` giảm **≥ 2 tệp thật** (cả 3 nền đều < 2,80 %, $P(\le 3\,\%) \ge 0,85$), không chỉ tiêu nào (`7a`, `7b`, `Req 10`, ô kênh gốc) tụt quá 0,003 / 1 tệp.
- **Chi phí:** 0 GPU-giờ; **0,000 CPU-RTF**; RAM ~0.
- **Rủi ro chính:** Nếu nén đuôi quá gắt ($\beta_m$ quá nhỏ) sẽ làm mất các mối xoá thật mà *chỉ* có lưới codec `MULCQG`/`LEN` thấy (trên tệp nén cắt êm ở khoảng nghỉ ngắn) $\implies$ đặt ngoại lệ cho nhánh lưới codec được giữ biên độ cao khi điểm cắt nằm sát tiếng nói ($\le 150\text{ ms}$).
- **Tài liệu tham khảo:** Pickands, J. (1975) / Extreme Value Theory cho hiệu chỉnh phân vị đuôi mẫu nhỏ; Yang, R., Qu, Z., & Huang, J. (2012), *"Detecting digital audio forgeries by checking frame offsets"*, ACM TOMCCAP.

---

### Phương pháp 4 (Hạng 4 ROI): Nhánh Pháp Chứng Tín Hiệu Vi Mô 16 kHz (Bilateral LPC Innovation + Trượt Pha Đa Hài / Đạo Hàm Pha STFT + Cắt Cụm Đuôi Vang RIR) Cứu Đề Cử Đỉnh Tầng 1
- **Một câu ý tưởng:** Phá vỡ thế «mù pha» của các thân Mel-SSL và cứu các mối xoá bị Tầng 1 bỏ lọt trên **1 749 tệp `vi` không có lưới codec** bằng ngân hàng đặc trưng xử lý tín hiệu 16 kHz siêu nhẹ đo bất thường phần dư dự báo tuyến tính hai chiều (LPC), trượt pha chu kỳ thanh môn/STFT và đứt gãy độ dốc tắt dần đuôi vang phòng (RIR decay).
- **Cơ chế & khác biệt so với §5 (dòng 5, 7, 14):**
  - *Vì sao các hướng cũ bỏ sót:* `w2v-BERT` và `Zipformer` vứt bỏ toàn bộ pha STFT và làm trơn trên cửa sổ Mel 25–40 ms; mạng chuỗi âm tiết trên ranh giới CTC (dòng 7) lại càng nén tín hiệu thành xung ký tự rời rạc nên mù hoàn toàn với vi gián đoạn vật lý.
  - *4 nhóm đặc trưng vật lý trực giao tính trực tiếp ở 16 kHz (bước nhảy 2 ms, gộp cực đại về khung 20 ms):*
    1. **Đột biến phần dư LPC thuận–nghịch chuẩn hoá cục bộ (Bilateral AR Innovation Surprise):** Khớp bộ lọc AR bậc $p=16$ trên cửa sổ trái $[t-20\text{ms}, t]$ để dự báo $[t, t+4\text{ms}]$ và bộ lọc nghịch từ phải $[t+4\text{ms}, t+24\text{ms}]$ dự báo $[t-4\text{ms}, t]$. Tỷ số năng lượng sai số dự báo trên phương sai đổi mới cục bộ $\pm 120\text{ ms}$ bắt nhạy các vết cắt ngang nguyên âm, âm vang mũi/bán nguyên âm hoặc nhiễu nền có màu nơi biên độ phổ Mel vẫn liên tục.
    2. **Trượt pha hài cơ bản & Bất nhất quán đạo hàm pha STFT (Instantaneous-Frequency / Group-Delay Slip):** Theo dõi sai số mở pha $\big|\Delta\phi(t,\omega) - \omega_{\text{inst}}\Delta t\big|$ trên 4 dải tần (STFT Hann 8 ms & 16 ms, hop 2 ms) và độ lệch pha của 5 hài đầu $k f_0$ qua biên hữu thanh (cũng tự động bắt luôn trượt pha hài bậc cao 100/150/200 Hz của ENF/quạt điện nếu có!).
    3. **Cắt cụt đuôi vang âm học (Early-Pause RIR Decay Truncation — Malik 2013):** Khi một âm tiết kết thúc trước khoảng nghỉ tự nhiên, năng lượng trong 20–180 ms đầu của khoảng nghỉ tắt dần theo hàm mũ $E(\tau) \propto e^{-13,8\tau / RT_{60}}$ mang màu phổ của âm vị vừa dứt. Nếu xoá lời bằng cách cắt ở đầu khoảng nghỉ 1 nối sang cuối khoảng nghỉ 2 (hoặc ngược lại), đường cong tắt dần log-năng lượng theo dải tần bị **gãy bậc thang hoặc xuất hiện «đuôi vang ma» của âm vị đã bị cắt bỏ** — dấu hiệu phân biệt trực tiếp mối xoá lời với khoảng nghỉ tự nhiên!
    4. **Chuẩn hoá vành khuyên cục bộ $\pm 150\text{ ms}$:** Tuyệt đối không trừ phân vị toàn tệp $Q_{90}$ (tránh bẫy vu oan tệp sạch ở §5 dòng 5).
  - *Vai trò kép:* (i) Bơm top-2 đỉnh/tệp của nhánh này vào danh sách cửa sổ đề cử cho `w2v-BERT` tầng 2 (xóa điểm mù đề cử tầng 1); (ii) Gộp điểm HGB 24 đặc trưng vào cột `xoa(t)`.
  - *Sống qua codec thoại:* Sống **rất tốt** trên WAV gốc và tệp nén lại 1 lần bằng MP3/AAC/Opus $\ge 32\text{ kbps}$ (1 749 tệp không còn lưới gốc!). **Không sống** qua codec thoại CELP tốc độ thấp + WebRTC NS của app gọi (phần đó do Phương pháp 6 & 7 đảm nhiệm).
- **Chỉ tiêu nhắm tới & lãi kỳ vọng:** `7b vi` **+0,020 đến +0,035**; `Req 10 vi` **+0,015 đến +0,025**.
- **Bước 0 định giá rẻ (< 1,5 giờ CPU, 0 GPU):**
  1. *(15 phút)* Đo tỷ lệ bao phủ hiện tại của các cửa sổ 6 s tầng 1 trên toàn bộ nhãn `xoá` OOF `vi`.
  2. *(60 phút)* Trích 24 đặc trưng DSP (Numba/SciPy vector hoá, ~10 ms CPU / giây âm thanh) trên OOF `vi`, huấn luyện HGB nông (`max_depth=4`, có mặt tệp `rút lặng` `01`), kiểm tra bổ sung đề cử đỉnh + gộp logit.
  - *Cổng qua:* AUC độc lập trên tập mối xoá không có lưới codec **≥ 0,76**; khi ghép vào hệ thống, `7b vi` tăng **≥ +0,012** và tệp `01` bị báo ≤ nền + 1.
- **Chi phí:** 0 GPU-giờ; **+0,010 CPU-RTF**; RAM < 50 MB.
- **Rủi ro chính:** Tiếng click cơ học tự nhiên (chép miệng, chạm mic, rớt gói VoIP) trên tệp `01` tạo gai LPC/pha $\implies$ thêm đặc trưng đối xứng xung (xung chạm mic là gai năng lượng dương hai sườn tắt dần, còn vết cắt ghép/xoá là bước nhảy pha không kèm bùng nổ năng lượng băng rộng) và dùng soft-clamping ở Phương pháp 3.
- **Tài liệu tham khảo:** Malik, H. (2013), *"Acoustic Environment Identification and Its Applications to Audio Forensics"*, IEEE TIFS 8(11); Pan, X., Zhang, X., & Lyu, S. (2012), *"Detecting splicing in digital audios using local noise level estimation"*, ICASSP; Grigoras, C. (2007), ENF phase forensic analysis.

---

### Phương pháp 5 (Hạng 5 ROI): Kiến Trúc Thác Hai Tầng Cắt Giảm 35× RTF (Ladder Side-Adapter Trên Thân XLS-R P0 + Gộp Trọng Số LoRA-Soup 3-về-1 + Lọc Sớm Cửa Sổ 2,8 s + Lưới Pha Goertzel 16 kHz)
- **Một câu ý tưởng:** Đưa CPU-RTF của riêng lane P4 từ **1,9–3,0 xuống ≈ 0,055–0,075** (và RAM < 3,5 GB) mà không dùng lượng tử hoá INT8 toàn mạng hay chưng cất tốn 120 GPU-giờ, bằng 4 phẫu thuật cấu trúc bảo toàn độ chính xác.
- **Cơ chế & khác biệt so với §5 (dòng 12 — INT8/SmoothQuant; dòng 15 — Chưng cất):**
  - *Vì sao §5 thất bại:* INT8 trên Attention/Depthwise-Conv của `FT-4v` làm trôi logit cực trị trên tệp thật hạng 3 nên vỡ cổng, mà dù INT8 thành công thì `2,5 RTF` cũng chỉ xuống `~1,0 RTF` (vẫn gấp 16 lần mốc 0,06!). Chưng cất `w2v-BERT` tốn 60–120 GPU-giờ nhưng chỉ bớt 0,35–0,6 RTF vì riêng `FT-4v` (0,54) + `Zipformer/Whisper` (0,74) + `Lưới` (0,40) đã ngốn **1,68 RTF**.
  - *4 phẫu thuật cộng hưởng để chạm mốc `0,06 RTF`:*
    1. **Thay `FT-4v` (0,54 RTF) và `Zipformer` tầng 1 bằng Mạng Nhánh Bên (Ladder Side-Adapter) đọc trực tiếp 12 tầng XLS-R có sẵn của P0 (`0,008 RTF`):** Theo Sung et al. (NeurIPS 2022), thay vì chèn LoRA *vào trong* XLS-R (làm mất khả năng dùng chung lượt chạy 0,32 RTF của P0), dùng mạng nhánh nhẹ chiều ẩn $d=128$ (Dilated-Conv đa tỉ lệ + BiGRU 2 tầng, ~2,5M tham số) lấy kết nối bậc thang từ các tầng đóng băng $\{2, 4, 6, 8, 10, 12\}$ của XLS-R P0 ghép với 24 đặc trưng DSP của Phương pháp 4. **Chi phí thân mạng = 0,000 RTF**; VRAM lúc học giảm ~70 %.
    2. **Gộp trọng số LoRA-Soup 3-về-1 (`1,30 RTF` $\to$ `0,43 RTF` tức thì trước khi lọc thác):** Với 3 seed LoRA cùng kiến trúc trên cùng thân `w2v-BERT 2.0` đóng băng, gộp trung bình không gian tiếp tuyến $\overline{\Delta W} = \frac{1}{3}\sum_{s=1}^3 B_s A_s$ rồi cộng thẳng vào ma trận gốc $W_{\text{merged}} = W_0 + \overline{\Delta W}$ (lưu ý: cộng tích $B_s A_s$, **không** cộng riêng $\bar{B}\cdot\bar{A}$!). Nếu 3 seed hiện tại hội tụ về hai hố khác nhau thì chỉ cần fine-tune ấm 500 bước quanh điểm trung bình (Wortsman et al., ICML 2022) là thu về 1 lượt chạy duy nhất thay cho 3 lượt.
    3. **Lọc Thác Sớm (Cascade Early-Exit) + Thu Cửa Sổ `6,0 s → 2,8 s` + ONNX FFN-Only INT8 (`0,43 RTF` $\to$ `~0,032 RTF` trung bình):** Tầng 1 (`Ladder Side-Net + DSP + HGB 44 đặc trưng` = `0,020 RTF`) quét toàn tệp. Chỉ những đỉnh vượt ngưỡng sàng lọc bảo toàn recall cao (ví dụ phân vị 85 % của tệp `01` — loại bỏ ~85 % tệp thật và > 95 % thời lượng các tệp dài 1–5 phút mà giữ > 99 % đỉnh có cơ hội vượt ngưỡng 99,5 % ở tầng 2!) mới gọi `1× w2v-BERT merged` trên cửa sổ **2,8 s** (140 khung thay vì 300 khung = nhanh gấp 2,14 lần), xuất ONNX chỉ lượng tử hoá động INT8 trên các lớp **FFN Linear** (giữ nguyên FP32 cho Self-Attention & Depthwise-Conv nên độ lệch logit < 0,5 %, không vướng lỗi §5 dòng 12!).
    4. **Thay lưới MDCT + Viterbi `LEN` (`0,40 RTF`) bằng Pha Chu Kỳ Goertzel 16 kHz (`0,004 RTF` — nhanh gấp 100×):** Các chu kỳ khối MDCT gốc $H \in \{576, 1024\}$ ở $f_s \in \{44,1;\; 48\}\text{ kHz}$ ánh xạ sang tần số lấy mẫu 16 kHz thành đúng **4 chu kỳ mẫu xác định** $P_h = 16000 \cdot H / f_s \in \{208,98;\; 192,00;\; 371,52;\; 341,33\}$ mẫu. Chỉ cần tính chuỗi thông lượng phổ cao tần / phần dư LPC $u[n]$ ngay ở 16 kHz rồi lấy tích vô hướng pha phức trượt $Z_h(t) = \sum_{n \in W(t)} u[n]\,e^{-j 2\pi n / P_h}$ bằng `cumsum` vector hoá: bước nhảy góc pha $|\angle Z_h(t^+) - \angle Z_h(t^-)|$ bắt trúng điểm đổi lưới codec cho cả `MULCQG` lẫn `LEN` trong **4 ms CPU mỗi giây âm thanh**, không cần resample lên 44,1/48 kHz!
- **Chỉ tiêu nhắm tới & lãi kỳ vọng:** `RTF trên CPU` giảm từ **1,9–3,0 xuống 0,055–0,075**; RAM giảm từ ~7 GB xuống **~3,1 GB**; giữ nguyên `7a`, `7b`, `Req 10` trong biên $\pm 0,004$.
- **Bước 0 định giá rẻ (< 1,5 giờ CPU, 0 GPU):**
  1. *(20 phút)* Thử ngay gộp trọng số $W_0 + \frac{1}{3}\sum B_s A_s$ của 3 seed `LoRA xoá w2v-BERT` + cắt cửa sổ từ 6,0 s về 2,8 s + cổng sàng lọc phân vị 85 % tầng 1 trên 1 fold OOF `vi` để đo tốc độ thực và độ lệch `7b`.
  2. *(45 phút)* Cài 25 dòng NumPy bộ dò pha phức Goertzel 4 chu kỳ $P_h$ ở 16 kHz, đối chiếu thời gian chạy và recall bắt lưới với `MULCQG + LEN` hiện tại.
  - *Cổng qua:* Riêng Bước 0 (chưa cần học lại Side-Net) đã giảm RTF của cụm `w2v-BERT + Lưới` **≥ 6 lần**, lệch `7b vi` **≤ 0,004**, tệp `01` bị báo ≤ nền + 0.
- **Chi phí (khi triển khai đủ cả Ladder Side-Net):** ~4–6 GPU-giờ học Side-Net trên tensor XLS-R P0; **RTF chạy thực tế ≈ 0,055–0,075**; RAM **≤ 3,5 GB**.
- **Rủi ro chính:** Nếu 3 seed LoRA hiện tại được khởi tạo ngẫu nhiên hoàn toàn độc lập ở rank cao khiến trung bình tuyến tính $\overline{\Delta W}$ giảm nhẹ độ sắc đỉnh (~0,005–0,010) $\implies$ khắc phục dễ dàng bằng 500 bước tinh chỉnh nhanh sau khi gộp (< 45 phút trên 1 GPU) hoặc khởi tạo chuỗi seed từ một checkpoint warm-up chung (Linear Mode Connectivity).
- **Tài liệu tham khảo:** Sung, Y.-L., Cho, J., & Bansal, M. (2022), *"LST: Ladder Side-Tuning for Parameter and Memory Efficient Transfer Learning"*, NeurIPS 2022; Wortsman, M. et al. (2022), *"Model Soups: Averaging weights of multiple fine-tuned models improves accuracy without increasing inference time"*, ICML 2022.

---

### Phương pháp 6 (Hạng 6 ROI): Tách Nhãn «Rút Lặng» Khỏi «Xoá Lời» ($P_{\text{cắt}} \times P_{\text{mất lời}\mid\text{cắt}}$) Với Đối Chiếu Ngữ Điệu – Thanh Điệu – Hơi Thở Neo Vào Tiếng Nói Hai Phía & Học Cross-Fade 5–40 ms
- **Một câu ý tưởng:** Giải quyết tận gốc nguyên nhân khiến ~220+ mối xoá tiếng Việt không tạo đỉnh và `bộ sửa tay` tụt sâu bằng cách tách đầu mạng thành hai nhân tử $P(\text{xoá}) = P(\text{có vết cắt}) \cdot P(\text{mất lời} \mid \text{có vết cắt})$, neo cửa sổ đối chiếu vào **hai đảo tiếng nói hữu thanh sát trước và sau khoảng nghỉ** thay vì lấy đối xứng quanh tâm khoảng lặng, đồng thời huấn luyện với **50 % vết cắt cross-fade 5–40 ms**.
- **Cơ chế & khác biệt so với §5 (dòng 6 — pAUC/file-max; dòng 7 — CTC âm tiết; dòng 9 — LM văn bản):**
  - *Vì sao §5 thất bại:* Hàm mất mát file-max/pAUC (dòng 6) chỉ ép gradient trên vài khung cực đại trong khi bản thân biểu diễn đang bị mẫu âm `rút lặng` (`01`) triệt tiêu ở mọi vết cắt gần khoảng lặng! Mô hình ngôn ngữ văn bản (dòng 9) chỉ nhìn chuỗi từ sau ASR (AUC 0,65–0,70) nên bỏ phí toàn bộ động học thanh điệu, hơi thở và âm học thanh quản của tiếng Việt.
  - *Cơ chế giải phóng recall:*
    1. **Tách hai đầu nhân tử để xóa xung đột gradient của `rút lặng`:**
       - Đầu $A$ (`có vết cắt / biến đổi biên`): Gán nhãn dương (`1`) cho **cả** mối xoá `03` lẫn bản `rút lặng` `01`; nhãn âm (`0`) cho tiếng nói & khoảng nghỉ nguyên bản. Nhờ đó Đầu $A$ không còn bị phạt khi phát hiện vết cắt tinh vi nằm trong khoảng nghỉ!
       - Đầu $B$ (`mất lời | có vết cắt`): Chỉ huấn luyện trên các vị trí có khoảng nghỉ/vết cắt để phân biệt `03 xoá lời` (`1`) với `01 rút lặng + khoảng nghỉ tự nhiên` (`0`).
    2. **Neo đối chiếu vào Hai Đảo Tiếng Nói Hữu Thanh $(S_L, G, S_R)$ cho Tiếng Việt:** Từ điểm nghi ngờ $t_0$, dò ngược tìm 400 ms tiếng nói hữu thanh cuối cùng bên trái ($S_L$), khoảng nghỉ giữa ($G$), và 400 ms tiếng nói hữu thanh đầu tiên bên phải ($S_R$). Ghép vector tầng trung 10–16 của `w2v-BERT` trên $(S_L, S_R)$ (tầng giàu ngữ điệu nhất của SSL) với **16 đặc trưng ngữ điệu – thanh điệu tiếng Việt tường minh**: bước nhảy cao độ $F_0$ & đạo hàm $\dot{F}_0$ chuẩn hoá theo độ dài khoảng nghỉ $|G|$, chỉ số chất giọng thanh môn (H1-H2, Cepstral Peak Prominence — cực nhạy với các thanh *nặng, ngã, hỏi* bị cắt dở hoặc thiếu đồng cấu âm thanh điệu sang âm tiết kế!), tỷ số tốc độ nói & độ kéo dài vần cuối cụm hơi (cụm tự nhiên trước nghỉ dài có *phrase-final lengthening*, còn cắt bỏ giữa câu thì không!), và dấu hiệu tiếng lấy hơi bị cắt cụt trong $G$.
    3. **Tăng cường vết cắt sửa tay (Manual-Edit Cross-Fade Augmentation):** Trong lúc tạo mẫu học `ghép` và `xoá`, thay 50 % phép nối mẫu cứng bằng nối tại điểm qua không + **raised-cosine cross-fade 5–40 ms** và căn pha chu kỳ pitch (WSOLA) tại ranh giới từ/cụm từ.
  - *Sống qua codec thoại:* **Sống rất tốt qua cả app gọi (Zalo/VoLTE) lẫn sửa tay cross-fade**, vì toàn bộ đặc trưng $(S_L, S_R)$ đo động học $F_0$, thanh điệu, formant và nhịp thở nằm gọn trong dải hữu thanh 100–3 400 Hz mà mọi codec thoại buộc phải bảo toàn để người nghe hiểu được lời!
- **Chỉ tiêu nhắm tới & lãi kỳ vọng:** `7b vi` **+0,030 đến +0,055**; `Req 10 vi` **+0,025 đến +0,045**; `Bộ sửa tay` (`vi` & `en`) **+8 đến +15 điểm %** (đủ sức kéo `en` 52–57 % và `vi LLM` 50–53 % vượt ngưỡng **≥ 60 %**).
- **Bước 0 định giá rẻ (< 2 giờ trên 1 GPU / 4 nhân CPU, không fine-tune lại thân mạng):** Dùng thân `w2v-BERT 2.0` sẵn có trích xuất đặc trưng neo tiếng nói $(S_L, G, S_R)$ ở tầng 12 & 16 + 16 đặc trưng $F_0$/CPP/kéo dài âm tiết/hơi thở quanh các đỉnh cắt thật `03`, đỉnh cắt `rút lặng` `01` và khoảng nghỉ tự nhiên `01` trên OOF `vi`; học bộ phân loại MLP/HGB cho Đầu $B$.
  - *Cổng qua:* Đầu $B$ phân biệt `03 xoá tại khoảng nghỉ` với `01 rút lặng` đạt **AUC ≥ 0,78** (vượt xa mốc 0,65–0,70 của LM văn bản ở §4.3!), và khi nhân xác suất với cột `xoa` hiện tại giúp `7b vi` tăng **≥ +0,012** ở cùng ngân sách báo nhầm 0,5 %.
- **Chi phí (bản đầy đủ sau Bước 0):** ~12–16 GPU-giờ (học 1 nhánh hoặc 3 checkpoint nhẹ từ cùng warm-up rồi gộp LoRA-Soup theo Phương pháp 5 $\implies$ **0,000 RTF cộng thêm** lúc chạy; RAM không tăng).
- **Rủi ro chính:** Trong hội thoại tự nhiên nhiều người nói hoặc người nói ngập ngừng (*disfluency*), $F_0$ và nhịp nói có thể nhảy đột ngột trên tệp `01` $\implies$ bắt buộc giữ mẫu âm khó «hội thoại ngoài miền» (§3) trong tập âm tính của Đầu $B$ và kèm điều kiện tương đồng người nói cosin(ECAPA/XLS-R speaker) giữa $S_L$ và $S_R$ (nếu đổi người nói ở hội thoại thật thì không coi bước nhảy $F_0$ là dấu hiệu xoá của 1 người!).
- **Tài liệu tham khảo:** Pasricha, V. et al. / Prosodic & Formant trajectory forensics; Mary, L. & Yegnanarayana, B. (2008), extracción ngữ điệu/glottal; Brunelli / Vietnamese tonal coarticulation (Brunelle, M., *Journal of Phonetics*, 2009 — đồng cấu âm mang sang rất mạnh của 6 thanh tiếng Việt).

---

### Phương pháp 7 (Hạng 7 ROI): Huấn Luyện Bất Biến Chuỗi DSP App Gọi (WebRTC-APM NS/AGC/CNG + Opus-SILK/AMR-WB + Mất Gói NetEQ-PLC Trên Tệp Thật) & Đặc Trưng Vang Hữu Thanh Cho Mối Thay Zalo
- **Một câu ý tưởng:** Đưa tỷ lệ giữ vết qua kênh app tiến sát trần vật lý (và kéo **mối thay Zalo vi từ ×0,54 vượt ≥ ×0,60**) bằng cách mô phỏng đúng toàn bộ chuỗi tiền xử lý thoại di động (**HPF + WebRTC Noise Suppression + AGC + Comfort Noise + Opus-SILK / AMR-WB + giả lập rớt gói PLC trên mẫu thật `01`**) kèm hàm mất mát nhất quán biểu diễn Sạch–App và đặc trưng vang phòng chỉ đo trên khung hữu thanh.
- **Cơ chế & khác biệt so với §5 (dòng 8 — tăng cường vang trước khi sửa) và tăng cường codec hiện tại (§3):**
  - *Vì sao tăng cường codec hiện tại chưa cứu được kênh app:* Nén MP3/AAC đơn thuần không mô phỏng hai thủ phạm chính của Zalo/WhatsApp/VoLTE: (1) **WebRTC NS + AGC + DTX/CNG** xoá phẳng nhiễu nền khoảng lặng (làm mù các đặc trưng SNR/nền lặng trong 44 đặc trưng HGB của `ghép`, khiến `mối thay Zalo` tụt xuống ×0,54); (2) **Opus-SILK / AMR-WB (CELP) + NetEQ PLC** làm trơn biên cắt bằng bộ lọc LP bậc 16 đồng thời tạo ra các vết vá mất gói trên tệp thật `01`.
  - *Hai mũi giải quyết:*
    1. **Cho `mối thay Zalo` (cột `ghép`):** Bổ sung vào bộ HGB 44 đặc trưng nhóm **Đặc trưng Hồi Âm & Màu Kênh Thuần Hữu Thanh (Voiced-Only RIR & Modulation Decay)** — tính độ suy giảm năng lượng bao hình điều chế (modulation spectrum 2–16 Hz) và hệ số tự tương quan cepstrum bậc cao **chỉ trên các khung nguyên âm năng lượng cao** (nơi WebRTC NS mở cổng hoàn toàn, không can thiệp!). Khi một đoạn lời được thay thế rồi gửi qua Zalo, khoảng lặng bị NS xóa sạch nhưng cộng hưởng phòng sớm tích chập trong nguyên âm của đoạn thay vẫn lệch so với đoạn chủ!
    2. **Cho `mối xoá & ghép qua kênh app` (LoRA tầng 2):** Khi huấn luyện `LoRA w2v-BERT` (hoặc `Ladder Side-Net`), ghép cặp mỗi mẫu sạch $x$ với bản qua chuỗi $\mathcal{T}_{\text{VoIP}}(x) = \text{HPF}_{100\text{Hz}} \circ \text{RNNoise/WebRTC-NS} \circ \text{AGC} \circ \text{Codec}_{\{\text{AMR-WB 12.65k, Opus-SILK 14k}\}}(x)$ kèm hàm đồng nhất biểu diễn $\mathcal{L}_{\text{cons}} = \|\mathbf{z}(x) - \mathbf{z}(\mathcal{T}_{\text{VoIP}}(x))\|_2^2$ tại các khung hữu thanh hai bên vết cắt; đồng thời bơm **1–3 % vết vá mất gói PLC 20–40 ms vào tệp thật `01`** làm mẫu âm khó để mô hình không báo nhầm rớt gói mạng là mối xoá!
  - *Sống qua codec thoại:* Thiết kế chuyên biệt cho chính codec thoại & app gọi.
- **Chỉ tiêu nhắm tới & lãi kỳ vọng:** `Mối thay Zalo vi` từ **×0,54 lên ×0,62–0,68 (ĐẠT ≥ ×0,60)**; `Mối xoá qua kênh app` tăng **+0,12 đến +0,20** vào tỷ số giữ vết (`en` từ ×0,28–0,48 lên **×0,45–0,62**; `vi` từ ×0,17–0,33 lên **×0,35–0,50**, chạm sát trần vật lý $1-\alpha$ đã chứng minh ở §1.3).
- **Bước 0 định giá rẻ (< 2 giờ trên 1 GPU / 4 nhân CPU):** Dựng script biến đổi $\mathcal{T}_{\text{VoIP}}$ bằng `ffmpeg` (`libopencore_amrwb`, `libopus -application voip`) + bộ khử ồn/AGC chuẩn; tạo một tập val VoIP giả lập **chỉ từ fold val OOF** (tuyệt đối không chạm `bộ điều kiện kênh`!).
  1. *(20 phút CPU)* Thêm 8 đặc trưng Modulation/Cepstral RIR thuần hữu thanh vào HGB `ghép` + học kèm dữ liệu $\mathcal{T}_{\text{VoIP}}$.
  2. *(75 phút trên 1 GPU)* Tinh chỉnh nhanh 1 500 bước trên 2 tầng cuối của 1 seed `LoRA xoá` với $\mathcal{L}_{\text{cons}}$ + mẫu âm PLC.
  - *Cổng qua:* Trên tập val OOF qua $\mathcal{T}_{\text{VoIP}}$, tỷ số bắt so với bản sạch tăng **≥ +0,08** cho `thay` và **≥ +0,12** cho `xoá`, trong khi điểm OOF kênh gốc tụt **≤ 0,003** và tệp `01` bị báo ≤ nền + 0.
- **Chi phí:** ~10–14 GPU-giờ khi gộp chung vào đợt huấn luyện Phương pháp 6; **+0,001 CPU-RTF** (8 đặc trưng hữu thanh cho HGB); RAM không đổi.
- **Rủi ro chính:** Nếu trộn tỷ lệ mẫu VoIP quá nặng (> 50 %) có thể làm đầu mạng bỏ qua các dấu vết tần số cao sắc nét trên tệp WAV sạch $\implies$ giữ tỷ lệ 30 % VoIP + dùng cổng điều kiện băng thông tự động (tệp có năng lượng thực trên 6,5 kHz dùng trọn nhánh vi mô Phương pháp 4; tệp dải thoại/bị NS làm rỗng khoảng lặng tăng trọng số nhánh ngữ điệu-hữu thanh).
- **Tài liệu tham khảo:** Falk, T. H. & Chan, W.-Y. (2010), *Modulation spectral features for room reverberation / speech quality*, IEEE TASLP; RFC 6716 (Opus SILK/CELP) & 3GPP TS 26.190 (AMR-WB); Luo, D. et al., codec-robust speech tampering detection, IEEE TIFS.

---

### Phương pháp 8 (Hạng 8 ROI): Phần Dư Độ Dốc Cắt Phổ Cao Tần Bù Ngữ Âm & Pha Nhiễu Lượng Tử Nén Kép (Cho Tệp Đã Nén Lại Sau Sửa Trong 1 749 Tệp Không Lưới)
- **Một câu ý tưởng:** Khai thác phần thông tin còn sót trên nhóm tệp **«đã nén lại toàn tệp sau khi sửa»** hoặc **«ghép từ thiết bị/tần số lấy mẫu khác rồi xuất phẳng 16 kHz»** (nằm trong 1 749 tệp mà `MULCQG` hiện bó tay) bằng cách đo **phần dư năng lượng dải cao 5,5–7,8 kHz sau khi đã trừ dự báo ngữ âm từ XLS-R** và **độ lệch chu kỳ nhiễu lượng tử bậc hai**.
- **Cơ chế & khác biệt so với §5 (dòng 14 — Dải 8 kHz, lặng số):**
  - *Vì sao §5 dòng 14 («Dải 8 kHz») đóng:* Đo trực tiếp năng lượng hay ngưỡng cắt cứng quanh 7–8 kHz thất bại vì phổ tiếng nói biến thiên cực mạnh theo âm vị (âm xát `/s, x/` vọt năng lượng tới 8 kHz trong khi nguyên âm `/u, o/` tắt lịm từ 4 kHz), dẫn tới báo nhầm theo nội dung lời nói!
  - *Khắc phục bằng Bù Ngữ Âm (Phoneme-Compensated Bandwidth Residual):* Vì tầng 12 của `XLS-R` P0 đã mã hoá chính xác danh tính âm vị tại từng khung $t$, ta khớp một bộ hồi quy tuyến tính nhẹ (Ridge) trên các tệp thật `01` băng rộng để **dự báo hình dáng phổ dải cao $[5,0\text{–}7,9\text{ kHz}]$ từ vector ngữ âm $\mathbf{h}_{12}(t)$**:
    $$\mathbf{r}_{\text{HF}}(t) = \mathbf{E}_{[5,0\text{–}7,9\text{kHz}]}(t) - W\,\mathbf{h}_{12}^{\text{XLS-R}}(t)$$
    Phần dư $\mathbf{r}_{\text{HF}}(t)$ triệt tiêu biến thiên âm vị và phơi bày **đặc tính bộ lọc chống chồng phổ (anti-aliasing roll-off), lịch sử lấy mẫu lại (resampling) hoặc bậc cắt tần low-pass của codec lần 1**! Khi một đoạn ghép (hoặc hai phía vết cắt của bản ghi ghép kênh) từng đi qua bộ lọc low-pass 6,8 kHz hoặc AAC 64 kbps trước khi được nối vào tệp gốc 16 kHz rồi nén lại chung một lượt, $\mathbf{r}_{\text{HF}}(t)$ nhảy bậc rõ rệt suốt đoạn đó dù lưới MDCT lần 2 đã phủ đều toàn tệp. Kết hợp thêm pha điều chế phương sai sai số lượng tử bậc hai (Bianchi et al., 2014) cho các tệp nén kép $B_2 \ge B_1$.
  - *Sống qua codec thoại:* Sống qua nén lại MP3/AAC/Opus băng rộng ($\ge 32\text{ kbps}$, băng thông $\ge 7\text{ kHz}$); **không sống** qua AMR-WB 12,65 kbps (cắt ở 6,4 kHz) trừ trường hợp ghép chéo giữa nguồn 6,4 kHz và nguồn 8 kHz.
- **Chỉ tiêu nhắm tới & lãi kỳ vọng:** `7a` & `Req 10 vi` **+0,008 đến +0,015** (tập trung vào nhóm tệp nén lại sau sửa & `bộ sửa tay` khác nguồn).
- **Bước 0 định giá rẻ (< 1,5 giờ CPU, 0 GPU):** Khớp ma trận Ridge $W$ trên tệp `01` của từng fold train (10 phút CPU trên đặc trưng XLS-R tầng 12 + STFT 16 kHz), tính thống kê kiểm định hai phía $t$-test trượt của $\mathbf{r}_{\text{HF}}(t)$ đưa bổ sung vào HGB 44 đặc trưng của cột `ghép` và nhánh biên `xoá`.
  - *Cổng qua:* Trên tập con 1 749 tệp `vi` không có lưới `MULCQG`, bắt thêm ròng **≥ 15 thao tác** (`7a` hoặc `Req 10 vi` toàn tập **≥ +0,010** khi kết hợp cùng Phương pháp 4), tệp `01` bị báo ≤ nền + 0.
- **Chi phí:** 0 GPU-giờ; **+0,002 CPU-RTF**; RAM < 20 MB.
- **Rủi ro chính:** Codec VBR tự động hạ băng thông dải cao ở đoạn nói nhỏ trên tệp `01` $\implies$ chỉ tính $\mathbf{r}_{\text{HF}}(t)$ trên các khung có SNR cục bộ > 15 dB và đưa mức năng lượng dải cơ sở $[0,3\text{–}3,5\text{ kHz}]$ làm biến đồng kiểm soát trong hồi quy Ridge.
- **Tài liệu tham khảo:** Bianchi, T., De Rosa, A., Fontani, M., Rocciolo, G., & Piva, A. (2014), *"Detection and localization of double compression in MP3 audio tracks"*, EURASIP J. Info. Security / IEEE TIFS; Liu, Q., Sung, A. H., & Qiao, M. (2010),衍生 đặc trưng phần dư phổ cao tần trong pháp chứng âm thanh.

---

### Lộ trình ghép nối Bước 0 đề nghị (tối ưu thời gian thực nghiệm)
1. **Chặng A — Chỉ chạy CPU trên điểm & đặc trưng OOF sẵn có (~3 giờ tổng cho cả 3 Bước 0):** Chạy nối tiếp **Phương pháp 3** (bịt rò `LEN` + ổn định `Req 4`) $\to$ **Phương pháp 1** (định tuyến tô-pô $(L,M,R)$ gỡ xoá giả ở mép ghép + 80 ca sai loại) $\to$ **Phương pháp 2** (`A1R` cổng 500 ms + SSM). Chi phí 0 GPU, rủi ro thấp nhất, kỳ vọng thu ngay **+0,025 đến +0,045** trên `7b vi` & `Req 10 vi` đồng thời ổn định `Req 4` xuống ~2,1–2,3 %.
2. **Chặng B — Cắt RTF & Mở điểm mù Tầng 1 (~3 giờ CPU cho Bước 0):** Chạy Bước 0 của **Phương pháp 5** (gộp `LoRA-Soup` + lưới pha Goertzel 16 kHz + lọc thác cửa sổ 2,8 s) và **Phương pháp 4** (24 đặc trưng DSP vi mô 16 kHz cứu đề cử đỉnh tầng 1).
3. **Chặng C — Mở trần Recall Xoá Tiếng Việt, Sửa Tay & Kênh App (dùng GPU sau khi qua Bước 0):** Triển khai **Phương pháp 6** (tách nhãn `rút lặng` + ngữ điệu-thanh điệu neo tiếng nói + cross-fade 5–40 ms) kết hợp chung đợt fine-tune với **Phương pháp 7** (chuỗi WebRTC-APM + VoIP + vang hữu thanh).

---

## 3. Những câu hỏi cần đo thêm (chỉ đo trên tập OOF 5 fold, tuyệt đối không chạm tập đánh giá)

Để khóa chặt trần vật lý và chọn đúng tham số cổng trước khi chạy GPU, nhờ bạn chạy script kiểm toán nhanh (< 20 phút CPU) trên **OOF 5 fold hiện tại** trả về 5 con số sau:

1. **Tỷ lệ lọt đề cử đỉnh Tầng 1 của Cột Xoá (trên OOF `vi`):**
   - Trong toàn bộ các mối `xoá` thật của OOF `vi` (và riêng trong nhóm bị bỏ sót), có **bao nhiêu %** rơi vào *bên trong* các cửa sổ 6 s được chọn đưa vào `LoRA w2v-BERT 2.0` và `MULCQG`?
   - Với những mối xoá *đã được* `w2v-BERT` chấm nhưng vẫn trượt ngưỡng P0, phân vị điểm `w2v-BERT` của chúng nằm ở đâu so với phân phối khung/tệp `01` (ví dụ p50, p90 hay p98 của tệp `01`)? *(Con số này phân định chính xác bao nhiêu % lỗi `không có đỉnh` nằm ở Tầng 1 `XLS-R + Zipformer` vs nằm ở Tầng 2 `w2v-BERT`).*
2. **Ước lượng tham số trần vật lý $\alpha$ cho `mối xoá qua kênh app` (trên nhãn metadata & VAD của OOF `vi` và `en`):**
   - Trong số các mối `xoá` đang **bắt được** ở kênh gốc trên OOF `vi` (và `en`), có bao nhiêu % là: (a) cắt hoàn toàn nằm trong khoảng lặng/nghỉ > 120 ms giữa hai cụm âm tiết; (b) bắt được *chỉ* khi bật `MULCQG` / `LEN`? Tỷ lệ này trên các mối xoá đang **bị bỏ sót** là bao nhiêu, và trong tập train/OOF hiện có bao nhiêu % mối nối dùng cross-fade > 5 ms so với nối cứng 0 ms? *(Trực tiếp xác định trần lý thuyết $1 - \alpha$ của chỉ tiêu `≥ ×0,6` qua kênh app).*
3. **Bảng nhầm lẫn chi tiết `(TP, FP, FN)` của `7b vi` và giải phẫu 80 ca «sai loại» + 60 ca «lệch mép > 500 ms» (trên OOF `vi`):**
   - Trong tổng số dòng `xoá` dự đoán sai (`FP` của `7b vi`), bao nhiêu % nằm cách mép một dòng `ghép` thật $\le 250\text{ ms}$, bao nhiêu % nằm trên tệp nhãn `02` (lane khác), và bao nhiêu % nằm lơ lửng giữa tệp `03`?
   - Trong **80 ca đúng chỗ sai loại**: tỷ lệ chia giữa *(xoá thật $\to$ đoán thành ghép)* vs *(ghép thật $\to$ đoán thành xoá)* là bao nhiêu, và có bao nhiêu ca ghép thật trong đó là **ghép nội tệp (lấy từ chỗ khác của cùng tệp)**?
   - Trong **60 ca lệch mép > 500 ms**: có bao nhiêu ca mà trong tập **24 đề cử mép hiện tại của `A1R`** đã tồn tại sẵn ít nhất 1 đề cử đạt cả hai mép lệch $\le 500\text{ ms}$ (tức chỉ do HGB `A1R` xếp hạng sai)?
4. **Giải phẫu danh sách tệp thật `01` bị báo ở `Req 4` (trên OOF `vi` 581 tệp và `en` 679 tệp, cả 3 nền):**
   - Cụ thể số tệp `01` bị báo mỗi nền đến từ: (a) riêng kênh `ghep`, (b) riêng kênh `xoa` trước `LEN`, (c) **riêng `LEN` chèn thêm sau giải mã**, và (d) phần giao giữa chúng? Trong các tệp `01` bị `xoa`/`LEN` báo nhầm, có bao nhiêu tệp thuộc nhóm có nhãn/nguồn **«rút lặng»** hoặc tệp dài > 2 phút?
5. **Quy ước đo RTF & Khả năng truy xuất Tensor từ P0:**
   - Lúc chạy thực tế, lane P4 có được nhận trực tiếp **tensor ẩn của 12 tầng XLS-R** mà P0 vừa chạy xong (0,32 RTF) trong bộ nhớ không, và chỉ tiêu `RTF ≈ 0,06` được P0 bấm giờ theo **trung bình trên toàn bộ tập tệp chuẩn** (tỷ lệ tệp `01`/`02`/`03` và độ dài tệp trung bình là bao nhiêu?) hay ép **mọi tệp đơn lẻ trong trường hợp xấu nhất** đều phải $\le 0,06$?
   - Ba seed của `LoRA xoá w2v-BERT 2.0` hiện tại có dùng chung đúng một thân `w2v-BERT` đóng băng và cùng cấu hình vị trí gắn LoRA không (để có thể chạy thử gộp trọng số $\overline{\Delta W} = \frac{1}{3}\sum B_s A_s$ ngay trong 15 phút đầu của Bước 0)?
