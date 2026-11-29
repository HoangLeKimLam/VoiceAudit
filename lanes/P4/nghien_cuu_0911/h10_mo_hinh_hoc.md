# h10 — Tầng mô hình và cách học: nâng đồng thời 7a vi, 7b vi / en

Agent h10, 09/11/2026. Mọi số ở §1 và §4 có nhãn «thăm dò» là **số thăm dò**: CPU 2 luồng, `nice 19`, ≈ 14 phút tổng, OOF có sẵn, **không** chạy `ghep_thu`. Không dùng `p4_suatay_claude`, VSS, lockbox. Mã và số thô (thư mục tạm, có thể bị dọn): `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/nc0911/h10/` (`curve.py` → `curve.txt`, `boot.py` → `boot.txt`, `deploy.py` → `deploy.txt`, `rtf.py` → `rtf.txt`, `tailoverlap.txt`).

**Giao thức thăm dò chung.** Ứng viên = đỉnh fuse1 trong `experts/P4/cache/verify_feats.pkl` (9 010 tệp natvi / naten `goc`; 14 667 ứng viên ghép, 7 170 ứng viên xoá; nhãn dương = cách mốc thật ≤ 100 ms). Đặc trưng thành viên lấy đúng như `cham_bo_moi.dt_ft`: logit tại đỉnh, max ±3 khung, z ±50 khung, cộng trung bình và độ lệch. HGB dùng cùng siêu tham số với `hoc_fold`, nhưng chỉ 1 seed. OOF 5 fold theo người nói. Có ba thước:
- **AUC tại ứng viên**: đo phần thân phân bố.
- **TPR @ 0,4 %**: tệp sửa được tính là bắt khi có một ứng viên dương vượt ngưỡng. Ngưỡng = phân vị 99,6 % của điểm max trên tệp thật (vi bỏ VSS, tức dòng b; en lấy mọi tệp thật) ở các fold khác. Mẫu: 581 tệp thật vi, 679 tệp thật en.
- **Dải đuôi**: TPR trung bình tại 6 mức FPR, chia log từ 0,2 % đến 2 %.

Proxy này bỏ qua giải mã dòng và precision nên mức tuyệt đối khác 7a / 7b. Nó chỉ dùng để so sánh tương đối.

## 0. Kết luận ngắn

1. **t5 / vfdt5 hiện vượt ngân sách RTF khoảng 3–5 lần.** Mỗi thành viên FT-3r thêm là một chồng 6 tầng XLS-R (tầng 7–12) chạy trên trạng thái ẩn tầng 6 dùng chung. Đo bằng int8: RTF **0,072** ở 2 luồng (máy đang tải 34/40), tức khoảng 0,04–0,05 ở 4 nhân. Bản fp32 tốn 0,155. Kênh ghép của t5 cần 4 chồng thêm (B, D′, B s1, D′ s1); kênh xoá (trung bình 7 bản verify) cũng cần chừng ấy. Tổng ≈ 0,17–0,29 so với ngân sách 0,06. → Việc số 1 ở tầng mô hình là **nén ensemble về ≤ 1 chồng** (soup trọng số / chưng cất). Nếu không, t5 chỉ là số OOF chứ không nộp được.
   - Thăm dò §1.6: FT-2 (có sẵn) cộng **một** thành viên «soup~» (trung bình 3 seed B) cho **cùng AUC với vfdt5**: ghép vi 0,930 = 0,930; xoá vi 0,863–0,865 so với 0,865. Dải đuôi không kém. Nghĩa là nén về một chồng gần như không mất gì.
2. **Thước đuôi 0,4 % rất nhiễu, nên «phương sai seed» phần lớn là nhiễu của thước.** Ngưỡng do 2–3 tệp thật quyết định (0,4 % × 581 ≈ 2,3 tệp).
   - SD bootstrap của TPR @ 0,4 %: 3–9 điểm cho mỗi mô hình. SD của hiệu cặp giữa hai mô hình: 3–7 điểm.
   - vfdt5 − vctl trên proxy: vi **+0,3 ± 5,7**, en −3,0 ± 3,6 điểm TPR. Cả «+0,022 7a vi» chính thức lẫn chênh xoá en 22 / 31 % giữa hai seed đều nằm trong khoảng 1–2 SD.
   - Thước dải đuôi FPR 0,2–2 % có SD hiệu cặp chỉ 2–3 điểm. Nên dùng nó để **chọn**; 0,4 % chỉ để báo.
3. **Ensemble nâng phần thân phân bố, gần như không nâng đuôi ghép.**
   - AUC ứng viên ghép vi: 0,886 (một thành viên) → 0,903 (k = 2) → 0,910 (k = 5) → 0,911 (k = 8). Với HGB + đặc trưng thành viên: 0,916 → 0,930 (k = 5) → 0,931 (k = 8). Tức **bão hoà ở k ≈ 3–5**.
   - TPR @ 0,4 % gần như phẳng.
   - Lý do: các thành viên FT-3r tương quan 0,89–0,91 tại ứng viên ghép (FT-2: 0,81–0,83). Mười tệp thật có điểm cao nhất **trùng 7/10** giữa hai thành viên bất kỳ (vi: celeb / vox; en: EDACC). Xoá trùng ít hơn (4,6–5,7/10), nên ensemble giúp kênh xoá nhiều hơn kênh ghép. Điều này khớp với t5: kênh xoá lấy trung bình mới cho +0,03–0,04 ở 7b.
4. **SSL mới không có chỗ trong gói.**
   - Mọi lần chạy SSL thứ hai trên cả tệp đều vượt 0,06, chỉ riêng CNN front-end đã tốn 0,13–0,20 (h09).
   - Nền mở và đủ mạnh: WavLM-Large (mã MIT, chỉ tiếng Anh), w2v-BERT 2.0 (MIT, 580 M, đầu vào fbank), XLS-R 1B / 2B (Apache).
   - MMS, mHuBERT-147, XEUS, wav2vec2 tiếng Việt của VietAI, AntiDeepfake: đều NC. Không có SSL tiếng Việt nào có giấy phép mở rõ ràng.
   - Trên PartialSpoof, đổi nền chỉ lợi khoảng 13 % tương đối trong miền (BAM: WavLM 3,58 so với XLS-R 4,12 EER). Ngoài miền mọi nền đều sập (EER 20 ms 27–46 %).
   - → Nền mới chỉ đáng dùng làm **thầy** để tăng độ đa dạng, rồi chưng cất.

**Xếp hạng:**
- **(1)** Nén ensemble → 1 chồng: **đáng thử, bắt buộc nếu muốn nộp t5**.
- **(2)** Quy trình chọn ít nhiễu (thước dải đuôi + ≥ 3 seed + trung bình trọng số trong một lần chạy): **đáng thử, ≈ 0 GPU**.
- **(3)** Thầy khác nền (XLS-R 1B / WavLM-L) để đa dạng phần đuôi: **thấp**.
- **(4)** Nhãn mềm theo khoảng cách, đa nhiệm, pseudo-label, mở rộng dữ liệu cùng kiểu: **thấp** đối với 7a / 7b.
- Không hướng nào ở tầng mô hình có căn cứ đưa 7b tới 0,65.

## 1. Chẩn đoán từ số có sẵn (thăm dò)

### 1.1 Đường cong theo số thành viên
Trung bình logit của k thành viên, lấy trên mọi tổ hợp của 8 thành viên ft2, ft3b, ft3d, ft3bs1, ft3ds1, ft3v, ft3bs2, ft3ds2. ft3ds2 thiếu fold 3 (chambo chưa xong) và được xử lý bằng nanmean. Số ghi là trung bình [min, max] qua các tổ hợp.

| k | ghép AUC vi / en | ghép TPR @0,4 % vi | xoá AUC vi / en | xoá TPR @0,4 % vi / en |
|---|---|---|---|---|
| 1 | 0,886 / 0,870 | 46,1 [44,4, 49,5] | 0,814 / 0,822 | 12,7 / 24,6 |
| 2 | 0,903 / 0,902 | 46,6 [40,5, 50,3] | 0,837 / 0,856 | 15,3 / 25,1 |
| 3 | 0,907 / 0,907 | 47,0 [42,0, 52,0] | 0,842 / 0,862 | 16,1 / 25,4 |
| 5 | 0,910 / 0,910 | 48,2 [44,9, 52,6] | 0,846 / 0,867 | 16,6 / 25,6 |
| 8 | 0,911 / 0,912 | 48,6 | 0,848 / 0,869 | 15,7 / 26,5 |

Khoảng [min, max] giữa các tổ hợp cùng k (±4–6 điểm) rộng hơn toàn bộ phần lợi từ k = 1 lên k = 8 (+2,5 điểm). Vì vậy **chọn tổ hợp nào quan trọng ngang chọn bao nhiêu thành viên**, và cái chọn đó không phân giải được trên thước 0,4 %.

### 1.2 HGB verify + đặc trưng thành viên (cơ chế của vfdt5, 1 seed)
| cấu hình | ghép AUC vi / en | ghép TPR @0,4 % vi / en | xoá AUC vi / en | xoá TPR @0,4 % vi / en |
|---|---|---|---|---|
| vctl (44 đặc trưng) | 0,916 / 0,938 | 49,0 / 77,9 | 0,846 / 0,861 | 25,8 / 24,8 |
| + ft2 | 0,920 / 0,940 | 46,9 / 78,3 | — | — |
| + ft2, B, D′ | 0,928 / 0,948 | 49,7 / 75,2 | — | — |
| + 5 (= vfdt5) | 0,930 / 0,948 | 48,6 / 75,1 | 0,865 / 0,890 | 29,2 / 29,5 |
| + 7 | 0,932 / 0,950 | 49,0 / 77,9 | — | — |
| + 8 | 0,931 / 0,948 | 50,0 / 76,7 | 0,866 / 0,890 | 25,4 / 24,3 |
| + B, B s1, B s2 | 0,929 / 0,948 | **54,7** / 77,6 | — | — |
| + D′, D′ s1, D′ s2 | 0,930 / 0,947 | 47,5 / 77,9 | — | — |

AUC tăng đều (+0,014 ghép vi, +0,019–0,029 xoá), nhưng TPR đuôi dao động ±3–5 điểm mà không có xu hướng.

### 1.3 Nhiễu của thước (bootstrap 400 lần, lấy lại tệp thật và tệp sửa)
| | SD TPR @0,4 % | SD dải 0,2–2 % | Δ so vctl, cặp (TPR @0,4 % · dải) |
|---|---|---|---|
| ghép vi vctl / vfdt5 | 7,2 / 4,4 | 4,9 / 3,8 | vfdt5: **+0,3 ± 5,7** (P(>0) 0,49) · +0,0 ± 3,1 |
| ghép en vctl / vfdt5 | 3,8 / 5,7 | 3,5 / 4,6 | vfdt5: −3,0 ± 3,6 · −2,0 ± 2,2 |
| ghép vi B3 vs D3 | 4,6 / 5,7 | 3,8 / 4,6 | B3 − D3: +5,0 ± 5,1 (P 0,84) · +3,4 ± 3,1 (P 0,87) |
| ghép en, một thành viên: ft3b vs ft3bs1 (hai seed cùng công thức) | 9,0 / 7,0 | 5,6 / 4,8 | −3,7 ± 4,9 · −1,2 ± 2,4 |
| ghép, trung bình 8 vs ft3b | — | — | vi −0,5 ± 2,8; en +4,2 ± 5,2 |

Đọc bảng:
- **Thước 0,4 % trên khoảng 600 tệp thật không phân giải được chênh lệch < 0,05 F1.** SD hiệu cặp 3–7 điểm TPR ứng với ≈ 0,03–0,05 F1, nếu lấy dF1/dR ≈ 0,85 ở P ≈ 0,85, R ≈ 0,5.
- **Hai seed cùng công thức chênh nhau tới 9 điểm**, đúng cỡ «B 31 % / B s1 22 %» ở `FT3_SO_5F.md`.

### 1.4 Đuôi có chung giữa các thành viên không? (top-10 tệp thật không VSS theo max logit ứng viên, 7 thành viên)
| kênh | số tệp trùng giữa 2 thành viên (trung bình [min, max]) | trùng ở cả 7 | nguồn top-10 của trung bình 7 |
|---|---|---|---|
| ghép vi | 7,0 [6, 9] | 3 | celeb ×5, vox ×5 |
| ghép en | 6,8 [4, 9] | 4 | EDACC ×9, VoxPopuli ×1 |
| xoá vi | 4,6 [2, 7] | 1 | vox ×6, celeb ×4 |
| xoá en | 5,7 [4, 8] | 2 | VoxPopuli ×7, EDACC ×3 |

Tương quan logit tại ứng viên, theo cặp:
- ghép: FT-3r với FT-3r 0,89–0,91, kể cả giữa hai seed hay giữa B với D′; FT-2 với FT-3r 0,81–0,83;
- xoá: FT-3r với FT-3r 0,82–0,86; FT-2 với FT-3r 0,70–0,72.

→ **Đa dạng do seed ≈ đa dạng do công thức** (B ↔ D′ ↔ D3). Thành viên khác biệt nhất là FT-2 (LoRA). Đuôi ghép là «đuôi chung», nghĩa là cùng các tệp thật khó (đúng những nguồn mà E6b đã cho thấy học âm không gỡ được). Thêm thành viên cùng dữ liệu và cùng nền chỉ hạ phương sai ở thân phân bố.

### 1.5 Chi phí CPU (thăm dò, `rtf.py`, Gustking, 30 s âm, 2 luồng, máy tải 34/40)
| chồng thêm trên trạng thái ẩn tầng 6 | fp32 | int8 động |
|---|---|---|
| 6 tầng (= 1 thành viên FT-3r) | 0,155 | **0,072** |
| 3 tầng | 0,075 | 0,033 |
| 1 tầng | 0,021 | 0,011 |

Ước lượng 4 nhân: ×0,6 (theo h09, chưa đo). Một thành viên int8 ≈ 0,043, tức vừa ngân sách 0,06 nhưng sát. Trường hợp ≥ 2 thành viên thì vượt. verify_v1 hiện chỉ tốn RTF 0,0013. Số này khớp ước lượng ở CONTEXT §25: «một nhánh 6 tầng thứ hai ≈ +50 % chi phí nhánh FT, vượt 0,06».

### 1.6 Cấu hình nộp được (1 chồng thêm) — thăm dò `deploy.py`
Cấu hình: HGB verify + đặc trưng của FT-2 (có sẵn trong p6, 0 RTF) + **một** thành viên FT-3r. «soupB~» là trung bình logit của 3 seed B, xem như một thành viên. Đây là **xấp xỉ lạc quan** của một bản soup / chưng cất lý tưởng. «soup6~» là B ×3 + D′ ×2 + D3. Δ dải đuôi tính so với vctl, bootstrap cặp 300 lần.

| cấu hình | ghép vi AUC · dải Δ | ghép en AUC · dải Δ | xoá vi AUC · dải Δ | xoá en AUC · dải Δ |
|---|---|---|---|---|
| vctl | 0,916 · 0 | 0,938 · 0 | 0,846 · 0 | 0,861 · 0 |
| ft2 + ft3b | 0,926 · +1,6 ± 2,4 | 0,946 · −2,4 ± 2,2 | 0,858 · **+4,8 ± 2,8** | 0,882 · +1,5 ± 2,1 |
| ft2 + ft3bs1 | 0,927 · −0,2 ± 3,9 | 0,945 · −1,3 ± 2,4 | 0,861 · +2,1 ± 1,7 | 0,878 · +0,7 ± 2,7 |
| ft2 + soupB~ | **0,930** · +2,9 ± 3,5 | 0,949 · −2,5 ± 2,6 | 0,863 · +2,7 ± 2,6 | 0,885 · +2,5 ± 3,3 |
| ft2 + soup6~ | 0,930 · +2,4 ± 3,0 | 0,950 · −2,4 ± 2,1 | **0,865** · +3,9 ± 2,3 | 0,888 · +2,0 ± 2,4 |
| vfdt5 (5 thành viên = 4 chồng thêm) | 0,930 · +0,0 ± 3,2 | 0,948 · −2,1 ± 2,1 | 0,865 · +3,1 ± 2,9 | 0,890 · +2,9 ± 2,3 |

→ **FT-2 cộng một thành viên «soup» đạt AUC bằng vfdt5** (ghép vi 0,930 = 0,930; xoá vi 0,865 = 0,865; xoá en 0,888 so với 0,890). Dải đuôi cũng không kém. Như vậy nén về một chồng **gần như không mất gì** trên proxy, với điều kiện soup / chưng cất thật đạt mức trung bình logit của các seed.

Ngay cả một thành viên đơn (ft2 + ft3b) cũng đã lấy được ≈ 70 % phần AUC mà vfdt5 lợi được ở kênh ghép vi. Kênh xoá là nơi đặc trưng thành viên có ích rõ nhất (vi +2…+5 điểm dải, ≈ 1,5 SD). Ghép en âm nhẹ ở mọi cấu hình (−1…−2,5), khớp với 7a en của vfdt5 / t5 không tăng.

## 2. Ý tưởng (xếp hạng)

### Ý tưởng 1 — Nén ensemble về một chồng: soup trọng số → chưng cất (KD) — **đáng thử, ưu tiên 1**
**Cơ chế.**
- Các thành viên FT-3r đều xuất phát từ cùng trọng số Gustking ở tầng 7–12, học ở lr 3e-5 trong 8 lượt. Trong tinh chỉnh từ cùng điểm tiền huấn luyện, các nghiệm thường nằm chung một lòng chảo. Vì vậy trung bình trọng số («soup») thường đạt gần mức trung bình logit mà chi phí suy luận chỉ bằng một mô hình (Wortsman+ 2022).
- Riêng đầu `proj` + TCN được khởi tạo ngẫu nhiên theo seed, nên không trung bình thẳng được. Cách xử lý: soup phần thân rồi học lại đầu 1–2 lượt (thân đóng băng); hoặc từ nay cố định seed khởi tạo đầu, chỉ đổi thứ tự lô.
- KD: một học trò có đúng kiến trúc FT-3r học theo xác suất khung trung bình của k thầy (CE cứng + KL, T = 1–2). Theo Hinton+ 2015, học trò chưng cất từ ensemble 10 mô hình đạt frame acc 60,8 % so với 61,1 %, WER bằng nhau (10,7 %).
- Thăm dò §1.2–1.3 cho thấy thêm thành viên chủ yếu nâng AUC thân (+0,014–0,029) và xoá bớt chênh lệch ngẫu nhiên giữa các seed (hai seed cùng công thức chênh tới 9 điểm TPR). Soup / KD giữ được cả hai lợi ích này mà chỉ tốn một chồng.
- **Bằng chứng trực tiếp (§1.6, thăm dò):** FT-2 cộng một «soup~» đạt AUC bằng vfdt5 ở ghép vi và xoá vi / en. Dải đuôi cũng không kém (xoá vi +3,9 ± 2,3 so với vfdt5 +3,1 ± 2,9). Vậy giả thuyết «nén không mất» đứng vững trên proxy. Điều còn phải chứng minh là soup / KD **thật** có đạt mức trung bình logit hay không.

**Cách làm trong khung P4.**
0. **Ngay, 0 GPU:** `cham_bo_moi --ft-dt ft2,ft3b --ban vfdt2` (và `ft2,ft3bs1`), rồi `ft3_tron` với kênh xoá = trung bình {fcombo, vft3b}, rồi `ghep_thu` @ f03 0,4 % + 3 dòng + en. Đây là bản «t5 nộp được» tạm thời (1 chồng thêm), làm mốc để so soup / KD. Proxy §1.6 dự báo cấu hình này ngang hoặc hơn vfdt5 ở vi (ghép +1,6 so với +0,0; xoá +4,8 so với +3,1 điểm dải) và kém khoảng 1,4 điểm ở xoá en. Mọi chênh đều trong 1 SD.
1. **Soup, ≈ 1–2 GPU-giờ, không học thân.** Với mỗi fold k:
   - soupB = trung bình tầng 7–12 + LN cuối của ft3b, ft3bs1, ft3bs2;
   - soupBD = thêm ft3d, ft3ds1, ft3ds2, ft3v;
   - học lại `proj` + TCN 2 lượt với thân đóng băng (cùng tập học, fold ≠ k), rồi chambo.
   Kiểm trước trên fold 0: loss tập chấm dọc đường nội suy giữa B và B s1 (α = 0, 0,5, 1), không được có «đồi». Mã: một hàm trong lớp bọc `experts/P4/ft3.py`, đọc `ft_<tag>_f<k>.pt`, không sửa `ft.py` của P0.
2. **KD 5 fold, ≈ 5 × 40–95 phút học + chấm thầy trên tập học.** Học trò = công thức B. Đích = 0,5 CE nhãn cứng + 0,5 KL tới trung bình softmax 7 lớp của thầy fold k. **Thầy phải là bản fold k**, tức học trên fold ≠ k và chấm trên chính tập học của học trò, để giữ OOF. Không dùng OOF của fold j ≠ k làm nhãn mềm: mô hình fold j đã học trên fold k nên sẽ rò. Nhãn mềm của thầy trên tập học là trong mẫu, hơi quá tự tin, nên đặt T = 2. Thầy = 5 thành viên của vfdt5, cộng FT-2 cho các cột khử ồn / đổi giọng / giọng máy nếu muốn học trò thay luôn FT-2 trong p6.
3. **Cấu hình nộp:** verify + đặc trưng {FT-2 (đã có trong p6, 0 RTF), học trò / soup (1 chồng int8 ≈ 0,04–0,05)}. Kênh xoá dùng t5-style: trung bình của verify_v1 và verify học trên fuse1′(học trò). Như vậy chỉ có 1 chồng thêm cho cả hai kênh. Phương án thay thế: đề xuất P0 thay FT-2 bằng học trò trong p6 (RTF thêm = 0, nhưng mọi lane phải chấm lại). Nếu RTF còn sát, học trò 3 tầng (tầng 7–9 trên tầng 6 dùng chung, int8 0,033 ở 2 luồng): E3 cho thấy L9 vẫn mang thông tin mối nối (AUC 0,888).
4. **Đo:** `cham_bo_moi --ft-dt ft2,<hoctro>` → ghep_thu @ f03 0,4 % + 3 dòng + `bao_3_dong_en`, so với t5 **và** verify_v1. Chọn bằng thước dải đuôi (Ý tưởng 2).

**Ước lượng tăng điểm.**
- So với t5 trên OOF: ≈ 0 đến −0,01 (đây là nén, không phải tăng).
- So với bản **nộp được** hiện tại (verify_v1 @ 0,4 %: vi (b) 0,622 / 0,364, en ≈ 0,82 / 0,39):
  - nếu học trò giữ 60–90 % phần lợi của t5: 7a vi +0,02–0,04, 7b vi +0,02–0,03, 7b en +0,01–0,02. Lý do: §1.6 cho thấy cấu hình 2 thành viên đã bằng vfdt5 trên proxy; soup / KD trong tài liệu gần ngang ensemble (Hinton: 60,8 so với 61,1 frame acc); một thành viên đơn đã lấy được ≈ 70 % phần AUC;
  - **nhưng** §1.3 cho thấy chính phần lợi của t5 nằm trong nhiễu (±0,03–0,05 F1). Ước lượng đáng tin hơn: «không xấu hơn t5, nộp được».

**Chi phí.**
- Soup: 0,5 ngày mã, 1–2 GPU-giờ.
- KD: 0,5 ngày mã, 5–8 GPU-giờ (1 job / fold, 40 phút nếu chạy một mình, tới 95–115 phút khi chia GPU), cộng ≈ 1 GPU-giờ chấm thầy trên ≈ 17,5 k tệp × 5 thầy × 5 fold.
- Đo: 1 lần `cham_bo_moi` + ghep_thu (người chạy).

**Rủi ro.**
- Soup có thể rơi khỏi lòng chảo vì đầu khác khởi tạo, hoặc vì B và D′ học trên dữ liệu khác. Kiểm đường nội suy trên fold 0 trước khi làm 5 fold.
- Học trò có thể chỉ giữ phần thân mà không giữ đuôi. Nhưng chính ensemble cũng không có đuôi, nên mất ít.
- int8 hoá thành viên mới có thể lệch điểm. Cần đo |Δ max| giữa fp32 và int8 như lần kiểm trích khung (§13: trung vị 0,0002).

**Cổng.**
- Dải đuôi FPR 0,2–2 %: học trò (hoặc soup) ≥ t5 − 1 điểm và ≥ verify_v1 + 2 điểm, trên cả vi (b) và en, kênh ghép và kênh xoá.
- Ít nhất 2 seed học trò.
- RTF đo thật bằng `do_rtf.py` (300 s, 4 luồng) ≤ 0,06 tổng P4.
- ghep_thu @ 0,4 %: vu oan vi (b) ≤ 1 %, en thô ≤ 1 %.

Không qua → giữ verify_v1 làm gói nộp; t5 chỉ là mốc OOF.

### Ý tưởng 2 — Quy trình chọn ít nhiễu: thước dải đuôi + ≥ 3 seed + trung bình trọng số trong một lần chạy — **đáng thử, ≈ 0 GPU**
**Cơ chế.** Lỗi chọn hiện tại không nằm ở mô hình mà ở thước (§1.3).
- Ở 0,4 %, ngưỡng là tệp thật thứ 2–3. Mô hình đổi một chút là đổi tệp đó, ngưỡng nhảy, và TPR nhảy 3–9 điểm.
- Dải FPR 0,2–2 % trung bình qua khoảng 12–60 tệp thật, nên SD hiệu cặp giảm còn 2–3 điểm. Dải này vẫn nằm ở vùng đuôi, nên không lệch sang AUC thân như AUC.
- Cùng lúc đó, mỗi lần học FT-3r nên lưu trung bình trọng số 2–3 lượt cuối (SWA / EMA, cùng một lòng chảo, 0 chi phí suy luận), để hạ phương sai giữa seed ngay từ gốc. h08 đề xuất việc này nhưng `ft.py` chưa làm.

**Cách làm.**
- (a) Thêm vào `bao_3_dong*.py` / `ft3_so.py` một cột «dải 0,2–2 %» và CI bootstrap cặp (như `boot.py`, 400 lần, lấy lại tệp thật và tệp sửa; nên lấy lại theo người nói). Mọi quyết định nhận / bỏ dùng cột này cùng **≥ 2–3 seed**. Số @ 0,4 % chỉ để báo.
- (b) Trong lớp bọc `ft3.py`: lưu checkpoint các lượt 6, 7, 8 rồi trung bình (chỉ thêm IO).
- (c) Báo lại các kết luận đã «đóng» chỉ dựa trên một seed và chênh < 0,04 F1: «B mạnh xoá en», «D′ tụt xoá vi», vft3b so với vft3d. Không mở lại các hướng đã đóng có nhiều seed (E3 bước 2: 3 seed).

**Ước lượng.** Không tăng trực tiếp. Tránh được việc chọn nhầm mà §1.3 cho thấy có thể tới 0,03–0,05 F1 (ví dụ chọn B3 hay D3 cho ghép vi: +5 ± 5 điểm TPR). SWA: tài liệu cho thấy thường lợi nhỏ và ổn định (Generalizable ADD 2025, arXiv 2507.01750: SWA «often gave better scores»).

**Chi phí.** 0,5 ngày mã, 0 GPU (SWA chỉ thêm IO trong job có sẵn).

**Rủi ro.** Thước dải đuôi khác điểm vận hành chính thức. Có thể chọn cấu hình tốt ở 1–2 % mà kém ở 0,4 % nếu hai đuôi khác hình. Kiểm: tương quan hạng giữa dải và 0,4 % trên các bản đã có (vctl, vfdt5, ve3, ve5, vft3b, vft3d, t1–t5).

**Cổng.** Trên các bản sẵn có, Spearman(dải, 7a / 7b @ 0,4 %) ≥ 0,6. Nếu vậy thì dùng dải để chọn.

### Ý tưởng 3 — Thầy khác nền để đa dạng phần đuôi, sau đó chưng cất (không vào gói) — **thấp**
**Cơ chế.** Ensemble chỉ cứu được đuôi khi các thành viên **sai ở những tệp khác nhau**. Thành viên cùng nền và cùng dữ liệu trùng 7/10 tệp đuôi ghép (§1.4). Thầy khác nền (khác dữ liệu tiền huấn luyện, khác kiến trúc) có thể có đuôi khác.

**Ứng viên (giấy phép, kích thước, độ phân giải, có tiếng Việt không):**
| nền | giấy phép | tham số / khung | tiếng Việt khi tiền huấn luyện | ghi chú |
|---|---|---|---|---|
| XLS-R 1B / 2B ([HF](https://huggingface.co/facebook/wav2vec2-xls-r-1b)) | Apache-2.0 | 1 B / 2 B, 20 ms | có (128 ngôn ngữ) | gần Gustking nhất; Fraunhofer 2025: XLS-R 2B làm front-end tốt nhất (EER ITW 0,73 %) |
| WavLM-Large ([HF](https://huggingface.co/microsoft/wavlm-large)) | mã MIT (unilm); thẻ HF không ghi | 316 M, 20 ms | **không** (94 k giờ tiếng Anh) | BAM: 3,58 so với XLS-R 4,12 EER @160 ms PartialSpoof |
| w2v-BERT 2.0 ([HF](https://huggingface.co/facebook/w2v-bert-2.0)) | MIT | 580 M, conformer, fbank 20 ms | có (4,5 M giờ, 143 ngôn ngữ) | chưa tìm thấy bài chống giả / định vị dùng nó (tra 07/11 và 09/11); đầu vào fbank, mà probe mel h08 chỉ 0,53–0,67 |
| Dasheng base / 0.6B ([HF](https://huggingface.co/mispeech/dasheng-base)) | Apache-2.0 | 86 M / 630 M, mel, ≈ 40 ms | âm thanh chung | độ phân giải thô, nền mel |
| MMS-300M / 1B, mHuBERT-147, XEUS, VietAI wav2vec2 (13 k giờ vi), NII AntiDeepfake | **NC** (CC BY-NC / NC-SA) | | có | chỉ đo được, phải hỏi trước |
| SSL tiếng Việt mở | `dragonSwing/wav2vec2-base-pretrain-vietnamese`: thẻ không ghi giấy phép | 95 M | có | không dùng được khi chưa rõ giấy phép |

**Bằng chứng tài liệu (PartialSpoof, trong miền):**
- BAM WavLM-L 3,58 / F1 96,09 @160 ms; XLS-R 4,12; biên @20 ms EER 5,12 / F1 82,97 ([2407.21611](https://arxiv.org/abs/2407.21611)).
- Ye+ 2026, học biên + trong đoạn: EER 2,52, F1 97,40 ([2609.25822](https://arxiv.org/abs/2609.25822), mã «khi được nhận»).
- Temporal Pyramid (XLS-R) 3,87 ([2606.16837](https://arxiv.org/abs/2606.16837)); TDL 7,04 @160 ms; AGO 6,79 @40 ms; GNCL 11,81 @20 ms; TRACE 8,08 @20 ms (bảng 8 của 2606.16837).

**Ngoài miền** (Luong+ 2025, [2507.03468](https://arxiv.org/abs/2507.03468)): CFPRF EER 20 ms 7,61 (PS) → **43,25** (LlamaPartialSpoof) / 27,59 (Half-Truth). Thêm thật / giả toàn phần thì hại. Thêm partial-fake của bộ sinh mới thì giúp. RawBoost hại MRM.

→ Chênh do nền khoảng 13 % tương đối trong miền, nhỏ so với chênh do dữ liệu.

**Đề tài MoE / multi-layer (cấp câu, không phải định vị):**
- MoE-LoRA trên wav2vec2: EER ngoài miền trung bình 8,55 → 6,08 ([2509.13878](https://arxiv.org/abs/2509.13878)); MoLEx trên WavLM ([2509.09175](https://arxiv.org/abs/2509.09175)).
- XLSR-SLS: DF21 1,92 % ([HF](https://huggingface.co/SpeechAntiSpoofingBenchmarks/XLSR-SLS)); XLSR-Mamba ([2411.10027](https://arxiv.org/abs/2411.10027)).
- Spoof-SUPERB 2026 ([2603.01482](https://arxiv.org/abs/2603.01482)): XLS-R, UniSpeech-SAT, WavLM-L đứng đầu trong 20 SSL. Nền hiện tại vì vậy đã thuộc nhóm đầu.
- AASIST3: không kiểm được số.
- Các hệ này đều mạnh lên nhờ **đầu / cách học**, không nhờ đổi nền. Không có kết quả định vị 20 ms ngoài miền nào cho thấy nền mới gỡ được lỗ kiểu P4.

**Cách làm (nếu làm).**
- Lớp bọc `ft3.py` thêm `--nen xlsr1b`: lấy 12 tầng đầu của XLS-R 1B, học tầng 7–12. XLS-R 1B fp16 ≈ 2 GB nên học 6 tầng vừa 11 GB với lô 4, cửa sổ 4 s. Cần thêm tiền huấn luyện chống giả: Gustking đã tinh chỉnh deepfake, còn 1B thì chưa.
- Học 5 fold rồi cho vào `--ft-dt` cùng 5 thành viên cũ, chỉ để đo đa dạng. Qua cổng thì làm thầy trong Ý tưởng 1.

**Ước lượng.** Suy đoán: 7a vi 0 đến +0,02, nếu đuôi của thầy mới trùng ≤ 4/10 với FT-3r. Không có bằng chứng định vị ngoài miền.

**Chi phí.** 1 ngày mã, 8–12 GPU-giờ cho 5 fold (1B chậm hơn khoảng 2 lần), cộng chấm. WavLM-L chỉ tiếng Anh nên xếp sau.

**Rủi ro.** Không có tiền huấn luyện chống giả nên có thể yếu hơn Gustking. Kiểm tại 1 fold trước.

**Cổng (fold 0 trước).**
- Trùng top-10 tệp đuôi với FT-3r ≤ 4/10.
- Tương quan logit ứng viên ≤ 0,80.
- HGB +thầy mới: dải đuôi +2 điểm so với vfdt5, trên 2 seed HGB.

Không qua → đóng trục «nền SSL khác».

### Ý tưởng 4 — Mục tiêu học khác: nhãn mềm theo khoảng cách, đa nhiệm, pseudo-label, mở rộng dữ liệu — **thấp đối với 7a / 7b**
- **Đa nhiệm đã có sẵn.** FT là softmax 7 lớp: nền, biên ghép, biên xoá, khử ồn, đổi giọng, «trong đoạn ghép», giọng máy, với nhãn ±60 ms (`tcn.make_labels`). Tức đã học cùng lúc biên, vùng và loại. Ye+ 2026 (biên + trong đoạn) là cùng họ. Đổi softmax thành nhiều sigmoid độc lập (biên tách khỏi loại) không có bằng chứng.
- **Nhãn mềm Gaussian (σ ≈ 40 ms) cho lớp biên** nhắm vào độ sắc của đỉnh, tức Req 10 / 11 (#60: lệch mép trung vị 18–28 ms; đuôi IoU do đoạn ngắn hoặc chỉ một mép). Không nhắm vào đuôi phát hiện. Nếu làm thì gộp **miễn phí** vào job KD của Ý tưởng 1, vì KD vốn đã dùng nhãn mềm.
- **Pseudo-label / self-training trên tệp thật không nhãn.** Tệp thật là âm đã biết, và không có kho tệp sửa thật chưa nhãn. Thêm tệp thật có nhãn mềm của thầy tương đương thêm âm, mà âm sạch (E6) và âm đúng miền (E6b) đều đã đóng: không đổi vu oan. Noisy-student chỉ đáng nếu có kho sửa thật. Đóng ở P4.
- **Mở rộng dữ liệu sinh (crossfade, cắt ở lặng, khớp âm lượng).** D′ (+1 260 bản, ≈ 9 % tập học) đã có đúng các kiểu này. Kết quả:
  - D′ nâng các bộ kiểu người (`FT3_SO_5F.md`, dòng a): vang trước khi sửa en ghép 14 → 32 %, xoá 2 → 31 %; xoá khớp en ghép 18 → 28 %; tệp dài vi xoá 4 → 32 %;
  - nhưng **không** nâng natvi / naten (§1.3: B3 − D3 ghép vi +5 ± 5 nghiêng về B).
  - Lý do: 7a / 7b đo trên bộ sinh của nhóm, mà bộ sinh này cắt giữa dòng lời (CONTEXT §21: mối xoá trong lặng 1–16 %). Tăng ×3–5 dữ liệu kiểu người có cơ sở cho T4.7 / catlang (h09 của đợt này), nhưng không có cơ sở cho 7a / 7b.
  - Luong+ 2025 ủng hộ «thêm partial-fake **cùng kiểu với bộ chấm**». Với 7a / 7b, «cùng kiểu» là bộ sinh nhóm, vốn đã chiếm đa số tập học.

**Ước lượng.** 7a / 7b: 0 ± 0,02 (trong nhiễu). Req 10 nhờ nhãn mềm: chưa đo được.

**Chi phí.** Nhãn mềm: 0 nếu đi kèm KD. Mở rộng dữ liệu: ×1,3–1,5 thời gian học mỗi fold.

**Cổng.** Như Ý tưởng 2: dải đuôi, ≥ 2 seed.

## 3. Khác gì các hướng đã đóng
- **Thay FT trong fuse1 bằng FT-3r / ensemble logit** (đã đóng) đổi đầu vào **đề cử** của fuse1. Ý tưởng 1 giữ đề cử fuse1 gốc như vfdt5 và chỉ nén các thành viên đặc trưng. Mục tiêu là RTF, không phải điểm.
- **LoRA XLS-R (H2), loss đuôi trên L12 đóng băng (E3 bước 2)**: Ý tưởng 1–2 không đổi mục tiêu học sang loss đuôi.
- **SSL lần hai / WavLM / MMS / w2v-BERT trong gói (h08, h09)**: Ý tưởng 3 chỉ dùng nền mới làm thầy, không đưa vào gói. Cổng của nó đo đúng điều h08 / h09 chưa đo: đa dạng của đuôi.
- **E6 / E6b (âm)**: Ý tưởng 4 nêu rõ pseudo-label thuộc cùng cơ chế nên đóng theo.
- **Mới so với các đợt trước:**
  - (i) đo RTF của **một thành viên thêm** (0,072 ở 2 luồng) → t5 vượt ngân sách;
  - (ii) định lượng nhiễu của thước 0,4 % (SD hiệu cặp 3–7 điểm TPR) và đề xuất thước dải đuôi để chọn;
  - (iii) chỉ ra đuôi ghép **trùng** giữa các thành viên (7/10), nên phần lợi của ensemble nằm ở thân và ở kênh xoá.

## 4. Thăm dò khác đã chạy
- Đường cong theo k bằng HGB không có xu hướng ở TPR: k = 0 / 1 / 3 / 5 / 7 / 8 cho 49,0 / 46,9 / 49,7 / 48,6 / 49,0 / 50,0 % (ghép vi). Nghĩa là không có lý do học thêm seed thứ 3 hay thứ 4 chỉ để đưa vào `--ft-dt`. Job `ft3ds2` fold 3 đang chạy vì vậy không cần cho mục đích này.
- Xoá, HGB: k = 5 cho AUC +0,019 / +0,029 và TPR vi 25,8 → 29,2, en 24,8 → 29,5. k = 8 kéo TPR về 25,4 / 24,3 (nhiễu ±4–6).

## 5. Kết luận
| # | hướng | nhãn | tăng ước lượng (thước chính) | GPU | ghi chú |
|---|---|---|---|---|---|
| 1 | Soup → KD: nén ensemble về 1 chồng | **đáng thử (bắt buộc nếu nộp t5)** | so với t5 ≈ 0; so với bản nộp được +0,02–0,04 7a vi, +0,01–0,03 7b (nếu phần lợi t5 là thật) | bước 0: 0 · soup 1–2 · KD 6–9 | RTF 1 chồng int8 ≈ 0,04–0,05 ở 4 nhân |
| 2 | Thước dải đuôi + ≥ 3 seed + SWA | **đáng thử** | 0 trực tiếp; tránh chọn nhầm cỡ 0,03–0,05 F1 | 0 | việc nên làm trước mọi so sánh mô hình tiếp theo |
| 3 | Thầy khác nền (XLS-R 1B) | thấp | 0 đến +0,02 (suy đoán) | 8–12 | cổng: trùng đuôi ≤ 4/10 |
| 4 | Nhãn mềm / đa nhiệm / pseudo-label / mở rộng dữ liệu cùng kiểu | thấp | 0 ± 0,02 | 0–8 | nhãn mềm gộp vào KD |

**Câu trả lời ngắn cho đề bài:** tầng mô hình không còn đòn bẩy lớn nào cho 7a vi / 7b. Thông tin có trong biểu diễn (E3), nhưng **đuôi tệp thật là chung** cho mọi mô hình cùng dữ liệu, và **thước 0,4 % không phân giải được** chênh < 0,05 F1. Việc có giá trị nhất là: (1) làm cho t5 nộp được trong RTF; (2) dừng chọn công thức bằng một seed ở 0,4 %.

## Nguồn (tra 09/11/2026)
- Mô hình soup: Wortsman+ ICML 2022, [arXiv 2203.05482](https://arxiv.org/abs/2203.05482).
- Chưng cất ensemble: Hinton+ 2015, [arXiv 1503.02531](https://arxiv.org/abs/1503.02531); Chebotar & Waters, [Interspeech 2016](https://www.isca-archive.org/interspeech_2016/chebotar16_interspeech.pdf).
- SWA trong phát hiện giả: [arXiv 2507.01750](https://arxiv.org/abs/2507.01750).
- Định vị partial spoof:
  - BAM [2407.21611](https://arxiv.org/abs/2407.21611);
  - Ye+ 2026 [2609.25822](https://arxiv.org/abs/2609.25822);
  - Temporal Pyramid 2026 [2606.16837](https://arxiv.org/abs/2606.16837) (bảng 8: TDL, CFPRF, AGO, GNCL, TRACE);
  - Luong+ 2025, ngoài miền [2507.03468](https://arxiv.org/abs/2507.03468).
- SSL / MoE cấp câu:
  - MoE-LoRA [2509.13878](https://arxiv.org/abs/2509.13878);
  - MoLEx [2509.09175](https://arxiv.org/abs/2509.09175);
  - XLSR-Mamba [2411.10027](https://arxiv.org/abs/2411.10027);
  - XLSR-SLS ([HF](https://huggingface.co/SpeechAntiSpoofingBenchmarks/XLSR-SLS));
  - Spoof-SUPERB [2603.01482](https://arxiv.org/abs/2603.01482).
- Giấy phép: đọc qua API HF ngày 09/11.
  - Apache-2.0: Gustking, XLS-R 300M / 1B, Dasheng.
  - MIT: w2v-BERT 2.0.
  - Không ghi: WavLM-Large.
  - CC BY-NC: MMS-300M / 1B, VietAI 250h.
  - CC BY-NC-SA: mHuBERT-147, XEUS, NII AntiDeepfake.
  - `dragonSwing/wav2vec2-base-pretrain-vietnamese`: API không trả về giấy phép.
