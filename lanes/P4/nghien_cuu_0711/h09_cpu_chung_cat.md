# h09 — Đưa mô hình mạnh vào ngân sách CPU RTF ≤ 0,06 (chưng cất · int8 / ONNX · tầng hai chỉ trên ứng viên · early exit)

> Đợt nghiên cứu 07/11/2026, lane P4. Số thăm dò ở §4 là **thăm dò** (CPU 2 luồng, máy đang tải 20–80 / 40 lõi, n nhỏ), không phải số chính thức. Mã + số thô: `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/nc0711/h09_cpu_chung_cat/` (`bench.py`, `bench.json`, `probe.py`, `analyze.py`, `analyze.txt`).

## 1. Ý tưởng
Giữ kiến trúc thác (cascade) của `verify_v1`, nhưng thay HGB 44 đặc trưng ở tầng hai bằng một mô hình «mạnh» (SSL lớn / đầu học sâu), và tìm cách cho nó chạy được trong 0,06 × độ dài tệp trên CPU 4 nhân bằng một trong bốn cách: (a) chỉ chạy trên cửa sổ quanh ứng viên, (b) int8 / ONNX, (c) early exit: chỉ gọi tầng hai cho ứng viên ở vùng xám quanh ngưỡng ngân sách, (d) chưng cất mô hình mạnh (học trên GPU) thành học sinh nhỏ chạy cả tệp.

## 2. Cơ chế (vì sao có thể bắt được cái verify_v1 bỏ sót) — và chỗ nó gãy
- Hướng này **không tạo ra tín hiệu mới**; nó chỉ gỡ ràng buộc tính toán. Nó chỉ có giá trị nếu đã có một mô hình (thầy) **thắng verify_v1 trên đúng các lỗ của P4** mà chỉ bị chặn vì RTF.
- Hiện **không có thầy như vậy**: mọi mô hình mạnh P4 đã học trên GPU đều thua hoặc bằng nền (LoRA XLS-R mọi biến thể; detector chỉ biên v2g / v2a / v2k; TRACE tầng 3–24; kpcombo; CONTEXT §14.5, §19, §20). Các lỗ (nối khớp 4–30 %, cắt ở chỗ lặng, vang ×0–0,14, codec ×0,26–0,80) là **tín hiệu bị xoá**, không phải mô hình quá nhỏ — bằng chứng: chính các mô hình GPU không bị giới hạn RTF cũng không bắt được.
- Một điểm cơ chế thật đáng ghi: **sản phẩm đã tính sẵn XLS-R tầng 0–16, 1 024 chiều, mỗi khung** (`he_thong_p1/v6/product/pipeline.py`: `LAYERS = (8, 12, 16)`, cắt ở tầng 16, int8; FT-2 dùng bản sao tầng 6–11), nhưng P4 chỉ nhận `ctx["z"]` = PCA 64 của tầng 12 (≈ 6 % số chiều của một tầng) và `ctx["p6"]`. «Mô hình mạnh» đầu tiên P4 có thể dùng với RTF ≈ 0 là **trạng thái ẩn đầy đủ tại ≤ 16 ứng viên** (16 × 21 khung × 1 024 × 4 tầng ≈ 5 MB/tệp) — cần đổi hợp đồng `ctx` (P0), không cần tính thêm.

## 3. Bằng chứng (tài liệu + mã)
| Nguồn | Năm | Kết quả chính | Ghi chú cho P4 |
|---|---|---|---|
| DistilHuBERT, [arXiv 2110.01900](https://ar5iv.labs.arxiv.org/html/2110.01900) | 2021 (ICASSP 22) | −75 % tham số, nhanh hơn 73 %, giữ phần lớn SUPERB | **giữ nguyên CNN front-end** của HuBERT → không giảm phần sàn chi phí (xem §4: CNN một mình RTF 0,13–0,20) |
| DPHuBERT, [arXiv 2305.17651](https://arxiv.org/abs/2305.17651), [ISCA](https://www.isca-archive.org/interspeech_2023/peng23c_interspeech.html), checkpoint [HF pyf98/DPHuBERT](https://huggingface.co/pyf98/DPHuBERT) | 2023 | chưng cất + tỉa có cấu trúc, hơn distill thuần ở gần mọi tác vụ SUPERB, ít dữ liệu | tỉa được cả CNN; chưa có số cho biên ghép |
| Chưng cất wav2vec2, [arXiv 2207.00555](https://arxiv.org/pdf/2207.00555.pdf) | 2022 | còn 23,8 % tham số, nhanh ×2,8 | — |
| One-class KD chống giả mạo (Lu+), [arXiv 2309.08285](https://arxiv.org/pdf/2309.08285) | 2023 | thầy XLS-R 24 tầng + AASIST → trò 8 tầng; EER gộp 6,36 → 5,88 % (trò ≥ thầy) | mức cả câu, không phải định vị; cosine loss > MSE |
| DK-CAST, [Springer 2025](https://link.springer.com/article/10.1007/s10791-025-09746-4) | 2025 | thầy XLS-R sạch dạy trò nhỏ trên âm suy giảm (codec) | mức cả câu; chưa thấy số RTF |
| Hybrid pruning chống giả mạo, [arXiv 2508.16232](https://arxiv.org/abs/2508.16232v1), [HF WavLM-base pruning](https://huggingface.co/JYP2024/Wedefense_ASV2025_WavLM_Base_Pruning) | 2025 | tỉa trong lúc tinh chỉnh, EER 3,7 % ASVspoof5 | mức cả câu, WavLM-base |
| Wav2Small, [arXiv 2408.13920](https://arxiv.org/abs/2408.13920v4) | 2024 | trò VGG7 **log-mel** 72 K tham số (≈ 120 KB ONNX int8), học nhãn mềm của thầy wav2vec2 / WavLM; CCC arousal 0,66 | mẫu đúng cho học sinh CPU: **bỏ CNN raw-wave**, front-end log-mel |
| HuBERT-EE, [arXiv 2204.06328](https://arxiv.org/abs/2204.06328v2) | 2022 / v2 2024 | thoát sớm ở tầng giữa khi tự tin, đánh đổi WER–độ trễ | early exit theo tầng chỉ có lợi khi tầng sâu có ích; với P4 tầng thấp đã tốt hơn (El Kheir+ 2025, [2502.03559](https://arxiv.org/html/2502.03559v1)) |
| TDL (Xie+), [arXiv 2309.03036](https://arxiv.org/pdf/2309.03036) | 2023 / ICASSP 24 | định vị biên, back-end 8,7 M trên XLS-R đóng băng; «hiệu quả tham số» | không báo RTF CPU; front-end vẫn là XLS-R |
| ONNX Runtime int8 trên CPU (thẻ mô hình cộng đồng, vd [IndicConformer int8](https://huggingface.co/hazardscarn10/indic-conformer-600m-int8); [đo chéo nền tảng 2609.16085](https://arxiv.org/pdf/2609.16085)) | 2025–26 | lợi int8 **phụ thuộc phần cứng**: 0,319 → 0,286 s / giây âm (×1,1) đến chậm hơn fp32 | không có số wav2vec2 công bố; phải tự đo |

**Chỗ trống của tài liệu:** không tìm thấy bài định vị ghép / biên partial-spoof nào báo RTF CPU hay dùng chưng cất cho định vị khung (tra 3 truy vấn). Mọi bài chưng cất chống giả mạo là mức cả câu.

## 4. Thăm dò (CPU, OMP 2 luồng, ~9 phút tổng; máy tải 20–80 / 40 lõi → số thời gian bi quan)

### 4A. Thời gian (Xeon Silver 4210, torch 2.14 chạy CPU, int8 = `quantize_dynamic` Linear; RTF 2 luồng; 4 nhân ước ×0,6, chưa đo)
| Mô hình | cửa sổ 1 s | cửa sổ 2 s | cả tệp 10 s (RTF) |
|---|---|---|---|
| XLS-R (Gustking) tới L12 fp32 | 0,88 s | 1,13 s | 5,13 s (0,51) |
| XLS-R tới L12 **int8** | 0,30 s | 0,57 s (0,73 s trung vị trong vòng thăm dò 4B) | 3,60 s (0,36) |
| XLS-R tới L4 int8 | 0,26 s | 0,42 s | 2,09 s (0,21) |
| **chỉ CNN front-end XLS-R** | — | 0,25 s (0,13) | 2,04 s (**0,20**) |
| wav2vec2-base (vi 250h) tới L6 int8 | — | 0,40 s | 1,78 s (0,18) |
| wav2vec2-base tới L12 int8 | — | 0,58 s | 2,67 s (0,27) |
| CNN 1D log-mel 6 tầng, 0,45 M tham số | — | 0,011 s (0,005) | 0,027 s (**0,003**) |
| `verify_v1` hiện tại (gói, 4 luồng, 300 s) | | | **0,0013** |

**Đọc:**
1. **Sàn chi phí là CNN raw-wave, không phải transformer**: riêng CNN front-end của XLS-R đã RTF 0,13–0,20 (2 luồng) ≈ 0,08–0,12 (4 nhân, ước) > 0,06. int8 động không lượng tử hoá Conv1d. ⇒ **mọi mô hình họ wav2vec2 / HuBERT / WavLM chạy lần thứ hai trên cả tệp đều vượt ngân sách**, kể cả bản base, bản chưng cất giữ CNN (DistilHuBERT), bản int8.
2. Chỉ trên ứng viên, ngân sách B = 0,06 × D giây; cửa sổ 2 s XLS-R L12 int8 ≈ 0,35 s (4 nhân, ước). Số cửa sổ chạy được: D = 3 s → **0**; 10 s → **1**; 30 s → 5; 60 s → 10; ≥ 120 s → đủ 16 (= 8 đỉnh × 2 kênh). natvi / naten dài 3–28 s ⇒ trên đúng bộ chấm OOF, tầng hai SSL lớn chỉ chạy được cho 0–2 ứng viên / tệp.
3. Học sinh log-mel cỡ 0,5 M tham số chạy **cả tệp** RTF ≈ 0,003 → còn ~20× dư ngân sách. Đây là đường duy nhất thoải mái cho mọi độ dài.

### 4B. Tín hiệu: trạng thái ẩn XLS-R đầy đủ tại ứng viên có thêm gì ngoài verify_v1 không?
- **Bộ:** natvi / naten `goc`, ứng viên fuse1 trong `experts/P4/cache/verify_feats.pkl`; dương = ứng viên cách mốc thật ≤ 100 ms; âm = ứng viên trên **tệp thật** (phía vu oan). Lấy mẫu ngẫu nhiên (seed 0), dừng ở 250 s: **n = 271** (xoá 82 / 86, ghép 50 / 53). Không dùng `p4_suatay_claude`, không mở bộ nghe.
- **Đặc trưng:** cửa sổ 2 s quanh ứng viên → XLS-R int8 tới L12; mỗi tầng 2/4/6/8/10/12: cos(L, R) và ‖L−R‖ chuẩn hoá (trung bình 10 khung hai phía, bỏ ±1 khung), «bước nhảy» khung tâm / trung vị cửa sổ (18 số); và |L−R| 1 024 chiều × tầng 4/8/12 (3 072 chiều). LR chuẩn hoá trong fold, **CV 5 fold theo fold người nói**. So với điểm OOF `verify_v1` tại cùng ứng viên.

| AUC (dương vs ứng viên tệp thật) | xoá (n 168) | ghép (n 103) | chung (n 271) |
|---|---|---|---|
| **verify_v1 OOF** [CI 95 % bootstrap] | **0,898** [0,848–0,942] | **0,925** [0,869–0,968] | **0,908** [0,873–0,941] |
| XLS-R đầy đủ, 18 số, LR | 0,606 | 0,679 | 0,648 |
| |L−R| 3 072 chiều, LR C = 0,01 | 0,531 | 0,671 | 0,582 |
| verify + 18 số (LR) | 0,856 | 0,917 | 0,881 |
| tốt nhất một số đơn: bước nhảy tầng 2–8 | 0,66–0,69 | 0,72–0,75 | 0,69–0,71 |
| xoá **kỹ** (10 dương) vs âm | verify 0,885; cos tầng 8: 0,590 | | |

**Đọc:** tại ứng viên, `verify_v1` đã tách 0,90–0,93; đọc tuyến tính trạng thái ẩn đầy đủ (cửa sổ 2 s) chỉ 0,58–0,68 và **ghép vào verify làm giảm** (0,898 → 0,856; n nhỏ nên phần giảm chủ yếu là quá khớp, nhưng không có dấu hiệu lợi). Tầng thấp (2–8) hơn tầng 10–12 ở «bước nhảy», khớp El Kheir 2025, nhưng vẫn xa verify. cos(L, R) ở ghép AUC 0,35 (ngược): ứng viên sai trên tệp thật nằm ở chuyển lời↔lặng nên hai phía khác nhau hơn mối ghép thật (lời↔lời cùng người). Giới hạn: n = 271 không phát hiện được lợi < ~0,03 AUC; cửa sổ 2 s khác ngữ cảnh khúc 32 s của sản phẩm; không có mô hình được học. **Kết luận thăm dò: ở bộ sạch, tầng hai không thiếu sức mạnh; không thấy tín hiệu dư để một tầng hai lớn hơn khai thác.**

## 5. Khớp lỗ nào của P4
Gián tiếp, yếu. Ngân sách tính toán **không phải ràng buộc đang chặn** lỗ nào: xoá kỹ / nối khớp / vang / kênh ứng dụng hỏng vì tín hiệu bị xoá (mô hình GPU không giới hạn RTF cũng hỏng); tệp dài hỏng vì hiệu chuẩn max-of-T và xoá AUC ≈ 0,5. Chỗ duy nhất kiến trúc thác «rộng rãi» là **tệp dài** (≥ 120 s đủ chỗ cho 16 cửa sổ SSL lớn) — nhưng ở đó cũng chưa có mô hình nào có tín hiệu để chạy. Hướng này là **hạ tầng** cho các hướng khác (h08, h10, h11, h12, h19) khi chúng tìm ra thầy.

## 6. Khác gì các hướng đã đóng
- Không phải LoRA XLS-R / detector chỉ biên / TRACE / đổi tầng: những hướng đó hỏi «có tín hiệu không»; h09 hỏi «nếu có, chạy được không». Phần trả lời «có tín hiệu không» của §4B lặp lại kết luận đóng (đặc trưng SSL tại ứng viên không hơn verify) bằng một cơ chế khác (1 024 chiều, 6 tầng, không PCA) — cùng kết quả.
- Mới so với các đợt trước: (i) bảng RTF đo trên máy nhóm, chỉ ra **sàn CNN raw-wave 0,13–0,20** ⇒ mọi SSL lần hai trên cả tệp là ngoài ngân sách; (ii) quan sát hợp đồng: trạng thái ẩn L0–L16 đã được tính trong sản phẩm, chỉ không được chuyển cho P4.

## 7. Cách thử trong khung P4 (nếu một hướng khác tìm ra thầy)
1. **Thầy trước, tốc độ sau** (CHUNG §3.3 mục 3, quyết định 5): thầy học trên GPU, chấm OOF 5 fold theo người trên natvi / naten + bộ dev (`p4_xoakhop_mophong`, `p4_dieukien*`, dev dài); chỉ khi thầy qua `ghep_thu` ở ngansach3 mới làm bước nén.
2. **Tầng hai dùng lại trạng thái ẩn sản phẩm** (RTF ≈ 0): đề xuất P0 thêm `ctx["hs"] = {k: (T, 1024) tại ±10 khung quanh ≤ 16 đỉnh}` cho k ∈ {4, 6, 8, 12, 16}. Kiểm: cùng mã `lane/p1` @ `554b7a1` trích hs (GPU), so z tương quan với khung đã lưu = 1,0000 như §13.
3. **Học sinh log-mel cả tệp** (Wav2Small-style, 0,1–0,5 M tham số, int8 ONNX ≤ 1 MB): học nhãn mềm khung 20 ms của thầy (KL + nhãn cứng, nhãn ±4 khung), cùng fold người nói; đo AUC khung, % bắt ở ngansach3, RTF bằng `do_rtf.py` (300 s, 4 luồng). Dừng nếu trò mất > 30 % phần thầy thắng nền.
4. **Early exit theo vùng xám:** tầng hai đắt chỉ chạy cho ứng viên có điểm `verify_v1` trong [ngưỡng − δ, ngưỡng + δ] (ngưỡng = phân vị 99,5 % tệp thật fold khác); chọn δ sao cho chi phí trung bình ≤ 0,05 × D trên natvi / naten; điểm ngoài vùng xám giữ `verify_v1`. Ngưỡng tính lại trên điểm sau thác (tệp thật cũng đi qua thác).
5. Chỉ trên ứng viên cho tệp > 60 s: SSL lớn int8 trên cửa sổ 2 s, ≤ 16 cửa sổ; tệp ngắn rơi về đường 3 hoặc 4.

## 8. Chi phí
- Đổi hợp đồng `ctx["hs"]`: P0, ~0,5 ngày mã + kiểm bit; RTF thêm ≈ 0, bộ nhớ +5 MB/tệp.
- Chưng cất một thầy sẵn có: 1 GPU × 2–4 giờ + 0,5 ngày đo; gói +≤ 1 MB.
- Early exit: 0 GPU, 0,5 ngày (chỉ đếm ứng viên vùng xám trên OOF).
- Không thầy thì chi phí = 0 vì không nên làm.

## 9. Rủi ro
- **Không có payload** (rủi ro chính): tối ưu tốc độ cho mô hình chưa tồn tại.
- Học sinh log-mel mất đúng thứ thầy dựa vào (bất liên tục băng rộng tại seam > 3,4 kHz cần độ phân giải thời gian < 10 ms; log-mel hop 10 ms làm mờ) — cần thêm kênh raw-wave nhỏ hoặc hop 5 ms (RTF vẫn < 0,01).
- Cửa sổ ngắn ≠ khúc 32 s: đặc trưng lệch phân bố giữa học (cả tệp) và chấm (cửa sổ) nếu không học trên đúng cửa sổ.
- int8 động: lợi ×1,4–2,9 ở transformer nhưng 0 ở CNN; ONNX Runtime int8 có thể chậm hơn fp32 tuỳ CPU (tài liệu) — phải đo trên máy đích của P0.
- Early exit: ngưỡng ngân sách tính trên điểm sau thác; nếu vùng xám hẹp quá, tầng hai không đổi được thứ hạng; rộng quá thì vượt RTF trên tệp ngắn.

## 10. Kết luận: **thấp** (không đóng)
Ràng buộc RTF không phải thứ đang chặn P4: (1) không có thầy nào thắng `verify_v1` / fuse1 trên các lỗ, kể cả khi chạy GPU không giới hạn; (2) thăm dò cho thấy tại ứng viên `verify_v1` đã tách 0,90–0,93 trên bộ sạch và trạng thái ẩn XLS-R đầy đủ không thêm gì thấy được (0,58–0,68; ghép vào còn giảm); (3) đo cho thấy mọi SSL lần hai trên cả tệp vượt 0,06 chỉ vì CNN front-end (0,13–0,20), và chỉ-trên-ứng-viên chỉ vừa cho 0–2 cửa sổ ở tệp 3–28 s. Giữ lại như **công cụ cho hướng khác**: (a) đề xuất P0 chuyển trạng thái ẩn tại ứng viên qua `ctx` (RTF ≈ 0), (b) mẫu học sinh log-mel ~0,5 M tham số RTF 0,003, (c) early exit theo vùng xám — dùng khi một hướng h08 / h10 / h11 / h12 tìm ra thầy qua `ghep_thu`.
