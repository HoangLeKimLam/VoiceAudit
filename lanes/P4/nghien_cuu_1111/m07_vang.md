# m07_vang — điều kiện vang ×0,6 (11/11/2026)

> Chỉ nghiên cứu + thăm dò CPU trên OOF có sẵn (không học mạng, không GPU, không `ghep_thu`).
> Mã + số thô: scratchpad `n1111/m07_vang/` (`tuongphan.py`, `wh_vang.py`, `oracle_tep.py`, `rt2.py`, `router_sep.py`, `*.out`).
> Mọi tỉ lệ «×» = bắt đúng ở dk / bắt đúng ở gốc **của chính cấu hình đó**, ngưỡng tệp thật khô fold khác @ 0,5 % (`do_dieu_kien.nguong` / `cham_tep`), trừ khi ghi «oracle».
> «ghép» = thay + chèn gộp (240 tệp vi / 235 en mỗi dk); xoá 120 / 119.

## 1. Chẩn đoán từ số có sẵn

### 1.1 Lỗ ở đâu (vft4v, @ 0,5 %)
| dk | vi ghép | vi xoá | en ghép | en xoá |
|---|---|---|---|---|
| vang03 | ×0,20 | ×0,00 | ×0,39 | ×0,00 |
| vang06 | ×0,04 | 0 | ×0,14 | 0 |
| vang10 | ×0,01 | 0 | ×0,04 | 0 |
| chong | ×0,01 | 0 | ×0,08 | 0 |

Thiếu đến ×0,6: vang03 ghép vi ≈ 96 tệp, en ≈ 50 tệp; vang06/10/chong ghép 130–150 tệp mỗi ngôn ngữ.

### 1.2 Mất MỨC, không mất THỨ HẠNG — đo ở mức ỨNG VIÊN (thăm dò `wh_vang.py`, vi, ứng viên đỉnh fu của k01, nhãn ≤ 0,1 s, OOF)
| điểm | dk | AUC ứng viên | TPR @ ngưỡng CHUNG (p99 âm gốc) | TPR @ p99 âm CÙNG dk (oracle hiệu chuẩn) | ×gốc (oracle) |
|---|---|---|---|---|---|
| FT-4v | gốc | 0,899 | 0,36 | 0,36 | 1 |
| FT-4v | vang03 | 0,850 | **0,06** | 0,21 | 0,58 |
| FT-4v | vang06 | 0,829 | 0,02 | 0,19 | 0,53 |
| FT-4v | vang10 | 0,787 | 0,01 | 0,22 | 0,59 |
| fu | vang03 | 0,819 | 0,05 | 0,21 | 0,66 |
| fu | vang10 | 0,712 | 0,01 | 0,09 | 0,27 |

- FT-4v giữ thứ hạng (AUC −0,05…−0,11) nhưng ở ngưỡng chung TPR rơi 6–36×. **Phần lớn lỗ là hiệu chuẩn mức**, đúng như k02 §6 (AUC cục bộ 0,985 ≈ 0,986).
- TCN làm hỏng cả thứ hạng (fu vang10 0,712 < FT-4v 0,787) → fu không nên là điểm của nhánh vang.

### 1.3 Trần cấp TỆP khi BIẾT điều kiện (`oracle_tep.py`, ngưỡng = max tệp thật cùng dk, in-sample, n 120/ngôn ngữ)
| tầng | vang03 vi ghép / xoá | vang03 en ghép / xoá | vang06 vi / en ghép | vang10 vi / en ghép | chong vi / en ghép |
|---|---|---|---|---|---|
| FT-4v riêng | ×0,55 / 0,13 | **×0,73** / 0,48 | 0,18 / 0,45 | 0,05 / 0,34 | 0,15 / 0,44 |
| fu | 0,72 / 0,15 | 0,49 / 0,33 | 0,17 / 0,21 | 0,05 / 0,11 | 0,15 / 0,06 |
| vft4v | **0,75** / 0,25 | 0,46 / 0,38 | 0,17 / 0,22 | 0,03 / 0,06 | 0,10 / 0,08 |
| k02_vang_a8 | 0,74 / 0,27 | 0,47 / 0,32 | 0,13 / 0,27 | 0,10 / 0,18 | 0,27 / 0,17 |

⇒ Với biểu diễn hiện có, **chỉ vang03 ghép** có trần ≥ ×0,6 (vi qua vft4v, en qua FT-4v). vang03 xoá ≤ ×0,48; vang06 / vang10 / chong ≤ ×0,45 kể cả khi biết điều kiện và đặt ngưỡng in-sample.

### 1.4 K3 chết vì đâu (tái lập K3 bit-khớp bằng `rt2.py lr:bank`, rồi tách từng nguyên nhân)
| cấu hình (thay 1 thứ mỗi lần) | định tuyến: thật khô / vang03 / vang06 / ICSI / amilong | gốc vi ghép | vang03 vi / en ghép | vang06 vi / en | chong vi / en | vu oan ICSI / amilong |
|---|---|---|---|---|---|---|
| vft4v (không định tuyến) | – | 134/240 | ×0,20 / 0,39 | 0,04 / 0,14 | 0,01 / 0,08 | 8 / 55 |
| K3 gốc (LR 9 đặc trưng bao sóng, p ≥ 0,5; ánh xạ `rir_bank_day`) | 0,12 / 0,82 / 0,98 / 0,03 / 0,71 | **112** | 0,17 / 0,51 | 0,07 / 0,25 | 0,05 / 0,15 | 8 / 50 |
| định tuyến **ORACLE** + ánh xạ `rir_bank_day` | 0 / 1 / 1 / 0 / 0 | 134 | 0,52 / 0,54 | 0,20 / 0,25 | 0,13 / 0,14 | 8 / 55 |
| định tuyến **ORACLE** + ánh xạ **đúng họ RIR bộ chấm** (*) | 0 / 1 / 1 / 0 / 0 | 134 | **0,66 / 0,66** | 0,33 / 0,37 | 0,21 / 0,31 | 8 / 55 |
| HGB bao sóng + **mức FT-4v cả tệp** (24 phân vị), ngưỡng p99 thật khô OOF; ánh xạ (*) | **0,01** / 0,20 / 0,67 / 0,00 / 0,01 | 134 | 0,21 / 0,44 | 0,10 / 0,23 | 0,04 / 0,18 | 8 / 55 |

(*) ánh xạ phân vị lấy từ tệp thật `p4_dieukien` vang* fold KHÁC — **chỉ là cận trên** cho «ánh xạ học trên tệp thật ⊛ `rir_k02`»; cổng 0 của k02 cho thấy `rir_k02` ≡ họ bộ chấm về mức (0,721 so với 0,722).

Đọc:
1. **Lỗi chính của K3 là bộ định tuyến bắn nhầm 12 % tệp thật khô.** Ánh xạ khuếch FT-4v lên mức vft4v, nên tệp thật khô bị định tuyến có max rất cao → kéo ngưỡng vi lên → vi gốc 134 → 112 và vi vang03 cũng tụt (×0,17). Định tuyến đúng thì vi vang03 ×0,52 ngay với ánh xạ cũ.
2. **Lỗi thứ hai: ánh xạ học trên `rir_bank_day`** (DRR −0,4 dB) thiếu khuếch so với bộ chấm (DRR −8,6): ×0,52 → ×0,66 (vi), ×0,54 → ×0,66 (en).
3. **Thêm mức FT-4v cả tệp vào bộ định tuyến hạ nhầm khô 12 % → 1 %, amilong 0,71 → 0,01, ICSI 0** (gốc giữ 134, ICSI / amilong không tăng). Nhưng bộ định tuyến học trên `rir_bank_day` chỉ nhận ra 20 % vang03 (họ nhẹ, đuôi ngắn) → lỗ còn lại là **recall định tuyến ở vang03**.

## 2. Ý tưởng (xếp hạng)

| # | ý tưởng | trần thăm dò | chi phí | xếp |
|---|---|---|---|---|
| **V1** | **Định tuyến K3b: đặc trưng mức của chính mô hình (FT-4v ± TCN) + học trên tệp thật ⊛ `rir_k02` + ánh xạ mức họ `rir_k02`**, ngưỡng định tuyến đặt ở p99 tệp thật khô | vang03 ghép **×0,66 / ×0,66** (oracle định tuyến); xoá ×0,31 / 0,45; vang06 ≤ 0,37 | ~0,6 GPU-giờ (chấm FT-4v / FT-2 / fuse1 trên 1 618 tệp thật × 2 bản `rir_k02`), CPU 30 phút; RTF ≈ +0,002 | **đáng thử nhưng không tới ×0,6**: §4.3 cho recall định tuyến vang03 chỉ 0,25 @ nhầm khô 1 % ⇒ vi ×0,31, en ×0,46 |
| V2 | Đầu «điều kiện» 4 lớp (thật/sửa × khô/vang) trên FT-4v — kiểu 2512.13744 — thay bộ định tuyến ngoài; nhãn vang miễn phí từ tăng cường | ≈ V1 (cùng trần hiệu chuẩn) | 1 lượt FT 5 fold ≈ 8–15 GPU-giờ | thấp (V1 rẻ hơn, cùng trần) |
| V3 | Học lại biểu diễn: FT từ đầu mở CNN + L0–6 với `rir_k02` (I1 đủ của h06, khác K1 2 epoch LoRA) — mục tiêu duy nhất có thể chạm vang06+ | không đo được trước; h06: «trực tiếp + đuôi > 50 ms» ≈ ×0,4 | 15 GPU-giờ / seed | thấp cho ×0,6; chỉ nếu Long muốn vang06 |
| V4 | Đổi nền / thêm whisper làm nhân chứng bền vang | **đã thăm dò = âm** (dưới) | – | bỏ |
| V5 | Chuẩn hoá tương phản theo tệp (logit − nền tệp), một ngưỡng chung | **đã thăm dò = âm** | – | bỏ |

## 3. Cơ chế V1

- Vang làm FT-4v mất **mức** (×0,7–0,8 tại mốc) nhưng giữ thứ hạng. Mức chỉ sửa được khi **biết** tệp đang vang; biết sai trên tệp khô là thảm hoạ (§1.4 đọc 1).
- Thêm **mức của chính mô hình** (phân vị logit FT-4v cả tệp) vào bao sóng: dưới vang tổng hợp toàn bộ khối xác suất co lại (k02 §1.2: khối ±0,3 s 6,1 → 1,5). Đo được: nhầm khô 12 % → 1 %. Chênh FT-4v − TCN **không** thêm gì (§4.3).
- Micro xa thật (ICSI, amilong) **không** cho chữ ký này (detector bắn chứ không im, h06 §1c) → định tuyến 0–1 % (đo ở §1.4 hàng cuối). Đây là điểm khác cốt lõi với K3 (bao sóng gọi amilong là vang 71 %).
- Ánh xạ mức cho nhánh vang lấy từ tệp thật ⊛ `rir_k02` → ngưỡng chung (tệp thật khô) giữ tỉ lệ vu oan, không chạm `p4_dieukien`.

## 4. Bằng chứng

### 4.1 Thăm dò (đều OOF theo person_fold, n ghi kèm)
- `wh_vang.py` (vi, 2 634 ứng viên gốc / 1 663 vang03 …): whisper-small L4 diffv AUC gốc 0,682 → vang03 0,610 → vang10 0,560; trượt cùng nhịp fu (0,889 → 0,819 → 0,712); ghép vào fu/FT-4v **hạ** AUC (0,85 → 0,71 ở vang03). ⇒ whisper không phải nhân chứng bền vang (V4 bỏ).
- `tuongphan.py`: logit − {median, p75, p90} của tệp, λ 0,5 / 1, trên FT-4v / fu / vft4v: vang03 vi ×0,13–0,24, en ×0,36–0,42 (gốc FT-4v ×0,27 / 0,44) — **không ô nào lên**, gốc vi tụt tới −0,19. ⇒ nền tệp co theo vang khác nhau giữa tệp thật và tệp sửa (V5 bỏ).
- `oracle_tep.py`, `rt2.py`: §1.3, §1.4.
- `router_sep.py` (job `00_m07_vang_router`): xem §4.3.

### 4.2 Tài liệu 2023–2026
| nguồn | năm | kết quả chính | liên quan |
|---|---|---|---|
| Speech DF Arena, [arXiv 2509.02859](https://arxiv.org/abs/2509.02859) | 2025 (OJSP 2026) | vang là tăng cường hại nhất: EER +50 % tương đối trên ASVspoof 2024 | vang là điểm yếu chung của SOTA, không riêng ta |
| Spoof-SUPERB, [arXiv 2603.01482](https://arxiv.org/html/2603.01482v1) (CC BY 4.0) | 2026 | 20 SSL đóng băng, ồn babble 10 dB + vang: **XLS-R tốt nhất** (EER 9,4 %), WavLM-L 12,1, wav2vec2-L 30,4 | đổi nền SSL không cứu vang; XLS-R đã là nền bền nhất |
| Noise-aware ADD, [arXiv 2512.13744](https://arxiv.org/abs/2512.13744) | 2025 | mô hình nhầm «thật+nhiễu» với «giả+nhiễu»; giám sát 4 lớp (thật/giả × sạch/nhiễu) gỡ được | cùng cơ chế với V1/V2: tách «điều kiện» khỏi «thật/giả» rồi hiệu chuẩn |
| RADAR Challenge 2026, [arXiv 2605.09568](https://arxiv.org/abs/2605.09568) | 2026 | >100k câu, nén / ồn / vang: phát hiện bền vẫn «thách thức lớn» | không có lời giải sẵn |
| Luong+ localization OOD, [arXiv 2507.03468](https://arxiv.org/abs/2507.03468) | 2025 | CFPRF EER 20 ms 7,6 % trong miền → 27–43 % ngoài miền; tăng cường sóng không đảm bảo OOD | định vị partial-spoof chưa bền ngay cả không vang |
| HQ-MPSD, [arXiv 2512.13012](https://arxiv.org/abs/2512.13012) | 2025 | partial-deepfake 8 ngôn ngữ có nền âm học: mọi mô hình tụt > 80 % | trần ngành rất thấp dưới điều kiện thật |
| Segment-aware / boundary detector, [2601.21925](https://arxiv.org/abs/2601.21925), [2604.02913](https://arxiv.org/abs/2604.02913) | 2026 | mô hình khung học lối tắt mép; đề xuất trộn đoạn / dò mép riêng | không đo vang |
| Capoferri+ WIFS 2020 (RT60 bất nhất) | 2020 | dò ghép nhờ RT khác nhau giữa 2 bản ghi | **không áp được**: bộ chấm áp vang SAU khi sửa, một RIR cho cả tệp |

**Chưa thấy bài 2023–2026 nào định vị ghép/partial-spoof dưới vang áp sau khi sửa.** Bằng chứng gián tiếp nhất quán: vang là điều kiện tệ nhất, SSL lớn đã là nền bền nhất, hiệu chuẩn theo điều kiện (4 lớp) là thứ có lợi đo được.

### 4.3 Bộ định tuyến tách vang tốt đến đâu — CẬN TRÊN (`router_sep.py`, `router_curve.py`, job `00_m07_vang_router` / `_curve`, rc 0)
HGB học **thẳng trên nhãn dk của `p4_dieukien`** (đúng 3 RIR bộ chấm, fold người nói khác) — lạc quan hơn mọi bộ định tuyến hợp lệ. Recall định tuyến theo mức nhầm tệp thật khô (OOF, n 1 618 thật khô, 952 tệp mỗi dk):

| nhầm thật khô | vang03 | vang06 | vang10 | chong | on10 | ICSI | amilong |
|---|---|---|---|---|---|---|---|
| 1 % (bao sóng + mức FT-4v) | **0,24** | 0,76 | 0,91 | 0,77 | 0,00 | 0,00 | 0,00 |
| 1 % (+ mức TCN, FT-4v − TCN) | 0,25 | 0,72 | 0,88 | 0,75 | 0,00 | 0,00 | 0,00 |
| 4 % | 0,52 | 0,91 | 0,96 | 0,92 | 0,02 | 0,00 | 0,11 |
| 5 % | 0,68 | 0,95 | 0,98 | 0,95 | 0,05 | 0,01 | 0,24 |
| 10 % | 0,90 | 0,99 | 0,99 | 0,99 | 0,12 | 0,03 | 0,41 |

- **TCN không thêm gì** (0,24 → 0,25). Giả thuyết «chênh FT-4v − TCN là dấu vang miễn phí» bị bác.
- **vang03 (RT 0,3 s) chồng lấn tệp thật khô**: nhiều tệp «khô» của natvi / naten (YouTube, AMI) vốn có vang phòng thật. Muốn bắt 68–90 % vang03 phải định tuyến nhầm 5–10 % tệp thật khô — đúng vùng K3 đã chết (12 %).
- vang06 / vang10 / chong thì tách tốt (≥ 0,75 @ 1 %), nhưng trần §1.3 ở đó ≤ ×0,37 nên định tuyến tốt cũng vô ích.

## 5. Khác gì các hướng đã đóng
- **K3:** cùng khung «định tuyến + ánh xạ», khác 3 chỗ, mỗi chỗ có số đo riêng ở §1.4: (a) đặc trưng mức của mô hình thay bao sóng → nhầm khô 12 % → 1 %, amilong 71 % → 1 %; (b) học / ánh xạ trên `rir_k02` thay `rir_bank_day` → +0,12–0,14 ×; (c) ngưỡng định tuyến đặt theo vu oan tệp thật khô (p99), không 0,5.
- **K1 / FT-4v / ft4v2 / D3 / S3:** V1 không học lại FT hay verify; chỉ thêm bộ định tuyến nhỏ + ánh xạ đơn điệu.
- **Dời ngưỡng theo vang mù (I3 h06, K3 bỏ):** h06 bị chặn vì ICSI bắn; ở đây ICSI / amilong **không bị định tuyến** (0 / 1 %) nên nhánh khuếch không chạm chúng.

## 6. Cách làm trong khung P4
1. **Dữ liệu (GPU ≈ 0,6 h):** 1 618 tệp thật natvi / naten khô × 2 bản `rir_k02` (RT 0,2–1,1, đã có `cache/n1011_k02_vang/rir_k02.npz`) → chấm FT-4v **và** FT-2 + fuse1 (để có TCN) bằng model fold của chính người nói (OOF). Mẫu: `dinh_tuyen.py cham` của K3 (thêm FT-2 / fuse1).
   - Thêm cho độ phủ: 1 bản `rir_bank_day` (đã có `vang_that_chinh.pkl` cho FT-4v).
2. **Bộ định tuyến (CPU):** HGB trên 9 đặc trưng bao sóng + 24 phân vị logit FT-4v + 16 phân vị TCN / FT-4v − TCN; dương = tệp thật vang, âm = tệp thật khô; OOF theo fold; ngưỡng = p99 điểm tệp thật khô fold khác.
3. **Ánh xạ:** phân vị max FT-4v (cột ghép / xoá) trên tệp thật ⊛ `rir_k02` → phân vị max vft4v trên tệp thật khô, mỗi (fold, ngôn ngữ). Tuỳ chọn: ánh xạ 2 bậc theo p_vang (nhẹ / nặng).
4. **Chấm:** tái dùng `rt2.py` (đã khớp bit K3) → `do_dieu_kien` p4_dieukien + kênh + ICSI + amilong; rồi `ghep_thu` 7a/7b dòng (b)/(b1) trong job chuẩn.
5. **RTF:** STFT 9 đặc trưng + HGB + quantile: ≈ +0,002 (FT-4v / TCN đã có trong vft4v). Một FT (FT-4v), ngưỡng chung.

## 7. Ước lượng tăng điểm
- Cận trên (định tuyến oracle + ánh xạ họ bộ chấm): vang03 ghép **vi ×0,66, en ×0,66**; xoá vi ×0,31, en ×0,45; vang06 ×0,33 / 0,37; vang10 ×0,12 / 0,16; chong ×0,21 / 0,31.
- Cận dưới đo được (định tuyến hiện tại, nhầm khô 1 %): vang03 ghép vi ×0,21, en ×0,44.
- Thực tế phụ thuộc recall định tuyến r ở vang03: vi ≈ ×0,20 + r·0,46, en ≈ ×0,39 + r·0,27. Cần r ≥ 0,87 (vi) và r ≥ 0,78 (en).
- §4.3 (cận trên, học trên nhãn dk): r = 0,25 @ nhầm khô 1 % → **vi ×0,31, en ×0,46**. r = 0,68 @ 5 % → vi ×0,51, en ×0,57, **nếu** nhánh khuếch không làm vu oan trên 5 % tệp khô bị nhầm (K3 cho thấy có: vi gốc −22 tệp ở 12 %).
- **Xác suất:** vang03 ghép cả vi lẫn en ≥ ×0,6: **~10 %**. vang03 xoá ≥ ×0,6: < 5 %. vang06 / vang10 / chong ≥ ×0,6: **< 3 %** với mọi hướng trong khung (trần §1.3 ≤ ×0,45 kể cả oracle). ⇒ Chỉ tiêu «không nhóm vang nào < ×0,6» **không khả thi** trong khung nộp hiện tại; khả thi một phần (vang03 ghép).

## 8. Cổng đặt trước (V1)
- **Cổng A (CPU, sau bước 1–2):** trên tệp thật khô OOF định tuyến ≤ 1,5 %; ICSI ≤ 3 %, amilong ≤ 5 %; recall định tuyến vang03 (p4_dieukien, chỉ đo) ≥ 0,25, tức bằng cận trên §4.3 của bộ học trên nhãn dk. BẠI ⇒ dừng.
- **Cổng B (`rt2.py`, cả 3 seed vft4v / vft4vs1 / vft4vs2):** vang03 ghép vi ≥ ×0,28 và en ≥ ×0,44 ở ≥ 2/3 seed; gốc ghép / xoá không tụt > 2 điểm; vu oan dk thật / ICSI / amilong không tăng > 1 tệp/100; 7a / 7b (b)/(b1) @ 0,4 % và 1 % không tụt quá 1 SD seed.
- Thành ⇒ báo vang03 ghép như thành tích; vang06+ ghi «giới hạn khung» với số §1.3.

## 9. Rủi ro
1. Recall định tuyến vang03 thấp đã được **đo** (0,25 @ 1 %), không còn là rủi ro mà là trần của V1: vi ~×0,3, en ~×0,46.
2. Bộ chấm lockbox có thể dùng RIR khác: ánh xạ một họ có thể khuếch quá/thiếu. `rir_k02` cố ý không dùng phòng 6×5×3, nên ít học vẹt hơn ánh xạ (*) ở §1.4.
3. Vu oan tệp thật vang tăng theo đúng thiết kế lên bằng mức tệp khô (vi vang03 thật 0 → 7/120 ở oracle (*), bằng gốc 7/120): nếu P0 tính ngân sách vu oan riêng cho tệp vang thì phải báo.
4. Số `p4_dieukien` là 1 RIR / mức: SE ±3 điểm / ô; 1 tệp = 0,4 điểm ghép.

## 10. Kết luận
- **V1 (K3b: định tuyến bằng mức của chính mô hình + họ `rir_k02`): đáng thử nếu muốn nâng vang03**, rẻ (~0,6 GPU-giờ). Kỳ vọng vang03 ghép vi ×0,2 → ~0,3, en ×0,39 → ~0,46, giữ gốc / ICSI / amilong. **Không** tới ×0,6, vì vang03 chồng lấn tệp thật khô (§4.3). Không giải vang06 / vang10 / chong.
- V2, V3: thấp. V4 (whisper), V5 (tương phản theo tệp): **đã thăm dò, âm — bỏ**.
- Kết luận khả thi cho Long: «×0,6 mọi nhóm vang» **không khả thi** trong khung (một FT XLS-R, ngưỡng chung, RTF 0,06); trần đo được ≤ ×0,45 ở vang06+ kể cả biết điều kiện. Đề xuất báo vang06 / vang10 / chong như giới hạn vật lý (C50 1–5 dB, DRR −13…−16 dB) kèm bảng §1.3.

## 11. PHA CHẠY (11/11 11:45, theo BRIEF §7) — V1 / K3b đã viết mã + xếp job
- **Mã:** `experts/P4/n1111/m07_vang/k3b.py`, gồm các bước `cham` / `dung` / `cong` / `selftest`, và `ghepthu.sh`.
- Không sửa tệp có sẵn; chỉ import `dinh_tuyen.dac_trung / doc / tep_that` và `sinh_dieu_kien.vang`.

**Job:**

| job | việc | GPU | ETA |
|---|---|---|---|
| `00_m07_vang_smoke` ✅ «SMOKE XANH» | selftest + 8 tệp ⊛ `rir_k02` + dung | 3 500 | 5 phút |
| `00_m07_vang_bank2` | chạy thử dung trên bản `rir_bank_day` của K3 (chỉ kiểm mã, không cổng). Lần 1 lỗi IndexError ở manifest ICSI, đã sửa. | 0 | 6 phút |
| `10_m07_vang_a_cham` | FT-4v 3 seed trên 1 618 tệp thật khô ⊛ `rir_k02` | 3 500 | 15 phút |
| `10_m07_vang_b_cong` | dung 3 seed → OOF `experts/P4/oof/m07_vang_k3b_<seed>*.pkl` → cổng → `experts/P4/dem/N1111_M07_VANG.md` + tự ghi CONTEXT | 0 | 15 phút |
| `30_m07_vang_c_ghepthu` | chỉ tự xếp khi cổng 10_ ĐẠT; ghep_thu 3 seed @ 0,5 % + dải 0,2 / 2 % → cổng C | 0 | ~120 phút |

**Cổng 10_** (đổi từ §8 theo yêu cầu đo @ 0,5 %, so đúng seed nền): cần đạt đủ A + B1–B4 ở ≥ 2/3 seed.
- **A:** định tuyến nhầm tệp thật khô ≤ 1,5 %, ICSI ≤ 3 %, amilong ≤ 5 %, vang03 ≥ 0,25.
- **B1:** vang03 ghép vi ≥ ×0,28 và en ≥ ×0,44.
- **B2:** gốc ghép / xoá không tụt > 2 điểm.
- **B3:** vu oan thật khô ≤ +1 %; ICSI / amilong ≤ +1 tệp.
- **B4:** vu oan tệp thật trong dk vang ≤ mức gốc + 2.

**Cổng C (30_):** @ 0,5 %, 7a / 7b vi (b) và en (b1) không tụt > 0,02; vu oan không tăng > 2 tệp; ≥ 2/3 seed.

**GPU:** ≈ 0,3 giờ.

**Trạng thái 11/11 14:00:**
- smoke ✅; bank2 ✅ (dữ liệu thật, họ `rir_bank_day`, ft4v; chỉ kiểm mã, không phải cổng):
  - định tuyến nhầm khô 1,3 %, ICSI 0, amilong 1,3 %; bắt vang03 0,20, vang06 0,67;
  - gốc giữ 134 / 202; vang03 en ×0,39 → 0,40, vang06 en 0,14 → 0,16.
- `10_m07_vang_a_cham` OOM ở seed ft4vs2, vì GPU 0 bị process khác chiếm 6,9 GB. ft4v / ft4vs1 đã xong.
- `10_m07_vang_a2_cham` (chỉ ft4vs2) ✅.
- `10_m07_vang_b_cong` đã đủ DEP, đang chờ hàng đợi phát. Hàng đợi không phát job nào từ 13:02.
