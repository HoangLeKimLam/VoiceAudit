# h03 — Đuôi vang bị cụt và tính nhất quán RIR tại chỗ xoá (07/11/2026)

> Hướng 3/20 của đợt `p4-research-0711`. Thăm dò chỉ chạy trên CPU (2 luồng, tổng ≈ 4 phút). **Không** dùng `p4_suatay_claude`, không mở bộ nghe mù. Mọi số dưới đây là số **thăm dò**, không phải số chính thức (không phải ngansach3 theo tệp thật fold khác). Mã và dữ liệu thô nằm ở scratchpad `nc0711/h03_duoi_vang/` (`feat.py`, `sim.py`, `real.py`, `dk.py`, `stm.py`, `vss_risk.py`).

## 1. Ý tưởng
Trong một bản ghi liền mạch, khi nguồn ngừng thì năng lượng phòng **tắt dần tự do** (giảm tuyến tính theo dB, tốc độ 60/RT60 dB/s) cho tới sàn ồn. Năng lượng không thể (i) **tụt nhanh hơn** tốc độ tắt tự do của phòng, (ii) **khoét xuống dưới** mức đuôi hay sàn ồn trong vài ms, (iii) **nhảy bậc** ở đáy khoảng lặng, (iv) **tắt dần mà không có nguồn đi trước**. Một vết cắt trong khoảng lặng phá các ràng buộc này **nếu** điểm cắt còn nằm trong đuôi, tức còn cao hơn sàn: đuôi của từ trước bị chặt, nửa sau nối vào mẩu đuôi của từ đã xoá. Phép thử không so RT60 hai phía (cách đã đóng) mà kiểm **tính chấp nhận được về vật lý của đường bao tại đúng điểm cắt**, nên vẫn dùng được khi hai phía cùng phòng.

Đặc trưng dùng trong thăm dò (9 cái, đường bao 4 dải 125–500 / 500–1 500 / 1 500–4 000 / 4 000–7 900 Hz, cửa sổ 16 ms, bước 5 ms, trong ±60 ms quanh điểm):
- `jump`: hai đường thẳng trái / phải ngoại suy tới điểm cắt, lấy hiệu lớn nhất theo dải.
- `dip_loc`, `dip_floor`: lỗ khoét ±10 ms so với hai bên, và so với sàn của cả tệp.
- `lvl_above_floor`: mức tại điểm cắt cao hơn sàn bao nhiêu dB, tức điểm có nằm trong đuôi không.
- `fast_drop`: tốc độ tụt nhanh nhất ±15 ms, chia cho phân vị 1 % của chính tệp.
- `shape_jump`: đổi màu phổ của vùng năng lượng thấp.
- `decay_after_up`: bậc lên rồi tắt dần.
- `slopeL`, `slopeR`: độ dốc hai phía.

## 2. Cơ chế (vì sao bắt được cái `verify_v1` bỏ sót)
- 44 đặc trưng của `verify_v1` đo trên cửa sổ **300 ms** mỗi phía (sàn = phân vị 10 % của 8 dải, MFCC trung bình, flux ±32 ms, gián đoạn mẫu ±10 ms). Một lỗ 20 ms chỉ chiếm 7 % cửa sổ nên **không làm dịch phân vị 10 %**, và đường bao 5 ms quanh điểm cắt không có trong đặc trưng nào. fuse1 bắt bất liên tục băng rộng tại seam (CONTEXT §19.A) và tụt theo độ dài fade.
- Trong phòng có vang, người sửa nhìn dạng sóng và cắt ở chỗ thấp nhất, nhưng chỗ thấp nhất **vẫn còn đuôi** (thăm dò A: điểm cắt cao hơn sàn ≥ 6 dB ở 31 % ca khi có vang, so với 7 % khi khô). Vì vậy phòng có vang **giúp** lộ vết cắt trong khoảng lặng thay vì xoá nó.
- **Giới hạn cứng:** khi vang được áp **sau** khi sửa (cách bộ chấm `p4_dieukien` dựng: `sinh_dieu_kien.vang()` = `fftconvolve` lên tệp đã sửa), phép chập tạo lại đuôi liên tục đi qua mối nối. Tệp lúc đó *nhất quán vật lý* với một nguồn duy nhất trong phòng, nên mọi dấu hiệu đuôi **biến mất theo cấu tạo**.

## 3. Bằng chứng (tài liệu + mã)
| Nguồn | Năm | Nội dung chính | Liên quan |
|---|---|---|---|
| Capoferri+ WIFS, RT60 cục bộ ([polimi](https://re.public.polimi.it/handle/11311/1169879)) | 2020 | theo dõi RT60 mù theo cửa, báo ghép khi RT60 đổi đột ngột; đo độc lập 4,9–6,8 % top-1 @0,5 s (NGHIEN_CUU_2510 trục 2 A1) | giả định hai phòng khác nhau, **đã đóng cho xoá** |
| Malik & Farid ICASSP; Malik TIFS «Acoustic environment identification…» | 2010 / 2013 | ước lượng vang + nền; **chọn đuôi tắt dần tự động bằng VAD năng lượng** | cách chọn đoạn tắt dần tự do; mục đích là nhận dạng phòng, không phải điểm cắt |
| Zhao, Chen, Wang, Malik, «environmental signature» ([arXiv 1411.7084](https://arxiv.org/abs/1411.7084), MTAP 2017) | 2014/17 | biên độ RIR + nhiễu nền theo khung, bền MP3 | ghép khác môi trường |
| Wen, Habets, Naylor ICASSP ([FAU](https://cris.fau.de/publications/212147359)); López+ IWAENC ([HAL](https://hal.telecom-paris.fr/hal-02288328)) | 2008 / 2012 | RT mù từ **phân bố tốc độ tắt** của lời nói; vùng tắt tự do là vùng dốc nhất | cơ sở cho `fast_drop` (lời nói không tắt nhanh hơn phòng) |
| Götz, Schlecht, Pulkki, DecayFitNet, JASA ([arXiv 2205.09644](https://arxiv.org/abs/2205.09644), [mã](https://github.com/georg-goetz/DecayFitNet)) | 2022 | khớp EDC đa độ dốc bằng mạng nhỏ; ≈ 20 000 EDF < 30 s | chạy trên RIR, không chạy trên lời nói |
| Götz+ IWAENC, «Multi-Room Transition Dataset for Blind Estimation of Energy Decay» ([mã MIT](https://github.com/audiolabs/blind-multi-room-model)) | 2024 | ước lượng EDF mù từ lời nói có vang + ồn, **có chuyển phòng** | gần nhất với «đuôi theo thời gian»; không có trọng số học sẵn |
| Götz+ ICASSP, RT60 mù trong điều kiện động ([arXiv 2202.11790](https://arxiv.org/abs/2202.11790)) | 2022 | CRNN cho RT60 ngắn hạn | độ phân giải cỡ giây, không phải 20 ms |
| Rec-RIR ([arXiv 2509.15628](https://arxiv.org/abs/2509.15628)) | 2025 | ước lượng RIR mù đơn kênh, SOTA RT60 / DRR / C50 | nặng; cho RIR toàn tệp, không cho điểm |
| Luong+ SLT, «RIRs help attackers evade deepfake detection» ([arXiv 2409.14712](https://arxiv.org/abs/2409.14712)) | 2024 | áp vang **sau** = rửa vết; tăng cường RIR lớn đưa DF EER về 2,13 % | khớp kết luận «vang sau sửa xoá vết» |
| Baum+ WIFS roomprints ([arXiv 2209.07196](https://arxiv.org/abs/2209.07196)) | 2022 | RT60 đa băng từ kênh mù, phân loại phòng 93,6 %; nói rõ cách «đuôi vang» cũ cần sự kiện xung | xác nhận đuôi trên lời nói khó ước lượng |

**Khoảng trống:** không tìm được bài nào (2023–2026) dùng **đuôi bị chặt / lỗ trong đuôi** để định vị **xoá trong cùng phòng**. Mọi cách «vang làm bằng chứng» đều so hai môi trường. Phần §1–§2 về «tắt nhanh hơn phòng» là **suy luận của tôi** từ cơ sở Wen+ 2008, chưa có bài nào kiểm.

## 4. Thăm dò (CPU, số thăm dò)
Mô hình kết hợp ở mọi bảng là logistic trên 9 đặc trưng, GroupKFold 5 theo tệp. «Bắt @0,5 %» là tỉ lệ mốc vượt phân vị 99,5 % của điểm đối chứng, **cấp điểm**, không phải ngân sách theo tệp. Bảng A và D có thêm số **cấp tệp**: ngưỡng là phân vị của max điểm đối chứng mỗi tệp, ≈ 7–8 điểm min khoảng lặng / tệp; đây là null gần đúng chứ không phải tệp thật fold khác.

**A. Mô phỏng xoá kiểu người** (220 tệp `nguyen_ban` natvi / naten không VSS, 4–20 s). Mỗi tệp một ca xoá giữa hai điểm min năng lượng của khoảng lặng (giống `bien()`), 50 % cắt cứng / 50 % fade-out rồi fade-in 10 ms (giống `ap_mot(muot)`). RIR lấy ngẫu nhiên trong `rir_bank.npz`, RT60 0,2–1,0 s. Đối chứng: các điểm min khoảng lặng khác trong cùng tệp. Mỗi biến thể có 207 mốc và ≈ 1 636 đối chứng.

| | D khô | **B vang TRƯỚC khi sửa** (phòng thật rồi mới sửa) | A vang SAU khi sửa (kiểu `p4_dieukien`) |
|---|---|---|---|
| điểm cắt cao hơn sàn ≥ 6 dB | 7 % | **31 %** | (51 %, vô nghĩa vì đuôi đã được dựng lại) |
| cắt cứng: AUC CV · bắt @0,5 % điểm | 0,62 · 9 % | **0,75 · 18 %** | 0,53 · 0 % |
| cắt cứng: bắt cấp tệp @5 % / @1 % | 10 / 8 % | **19 / 15 %** | 2 / 0 % |
| cắt cứng, RT60 > 0,5: cấp tệp @5 % / @1 % | 12 / 11 % | **28 / 14 %** | 4 / 0 % |
| `jump` AUC (cắt cứng) | 0,64 | 0,76 (RT > 0,5: 0,80) | 0,54 |
| fade 10 ms: AUC CV · cấp tệp @5 % / @1 % | 0,98 · 78 / 53 % | 0,996 · 93 / 83 % | 0,47 · 0 / 0 % |

**B. Dữ liệu thật của nhóm** (bộ sinh nhóm: mốc xoá natvi 220 / naten 220 tệp, amilong 53 mốc AMI micro xa, tức phòng vang *trước* khi sửa). Đối chứng U là điểm ngẫu nhiên cùng tệp, cách mọi mốc ≥ 0,5 s. Đối chứng M là điểm min khoảng lặng. fuse1 OOF cột xoá lấy max ±40 ms. Mỗi ô ghi AUC / bắt @0,5 % cấp điểm.

| | fuse1 | đuôi (9 đặc trưng) | fuse1 + đuôi |
|---|---|---|---|
| natvi, mọi mốc vs U | 0,944 / 60 % | 0,843 / 15 % | 0,959 / **63 %** |
| naten, mọi mốc vs U | 0,977 / 76 % | 0,892 / 26 % | 0,978 / **81 %** |
| amilong, mọi mốc vs U | 0,939 / 57 % | 0,885 / 17 % | 0,941 / **64 %** |
| natvi, mốc trong khoảng lặng (n = 49) vs M | 0,871 / 35 % | 0,836 / 41 % | 0,892 / **51 %** |
| naten, mốc trong khoảng lặng (n = 69) vs M | 0,961 / 61 % | 0,939 / 64 % | 0,964 / **72 %** |

Chỉ 22 % (vi), 31 % (en) và 15 % (amilong) mốc của bộ sinh nhóm rơi vào khoảng lặng; còn lại cắt giữa lời. Lần chạy đầu so mốc với đối chứng chỉ lấy ở chỗ lặng, nên ra AUC 0,95–0,99 do lệch mức năng lượng; số đó **sai**, đã bỏ.

**C. Bộ chấm `p4_dieukien` trục vang** (90 tệp xoá mỗi mức, đối chứng U):

| | RT60 0,3 | 0,6 | 1,0 |
|---|---|---|---|
| AUC CV | 0,70 | 0,56 | 0,60 |
| bắt @0,5 % điểm | 4 % | 2 % | 3 % |

`jump` / `shape_jump` / `fast_drop` 0,51–0,67. Khớp A: **chết theo cấu tạo**.

**D. `p4_suatay_mophong`** (428 tệp: cắt ở biên khoảng lặng VAD, fade-out rồi fade-in 10–50 ms; fuse1 lấy từ `oof/fuse1_p4_suatay_mophong.pkl`), đối chứng M:

| | xoá (n = 49) | ghép (758 biên) |
|---|---|---|
| fuse1 · AUC / bắt @0,5 % điểm | 0,867 / 12 % | 0,898 / 25 % |
| đuôi · AUC / bắt @0,5 % điểm | 0,944 / 59 % | 0,970 / 72 % |
| fuse1 + đuôi | 0,962 / 69 % | 0,981 / 78 % |
| cấp tệp @1 %: đuôi vs fuse1 | **31 % vs 6 %** | **57 % vs 27 %** |
| chỉ đặc trưng hình dạng (bỏ dip / mức): cấp tệp @1 % | 2 % | 4 % |

→ Toàn bộ phần lợi ở D đến từ **lỗ khoét** do fade về 0 (`dip_floor`, `fast_drop`), **không phải đuôi bị chặt**.

**E. Rủi ro vu oan của «lỗ»** (min `dip_floor` trên các khoảng lặng của tệp thật `nguyen_ban`, 62–80 tệp / nguồn):

| nguồn | ami | celeb | vox | edacc | voxp | vss |
|---|---|---|---|---|---|---|
| tệp có lỗ < −10 dB | 6 % | 18 % | 17 % | 30 % | 36 % | 34 % |
| tệp có lỗ < −20 dB | 0 % | 5 % | 4 % | 10 % | 1 % | 6 % |

So với 57 % mốc xoá `p4_suatay_mophong` có lỗ < −10 dB. Một mình «lỗ» thì vu oan cao; VSS không tệ hơn các nguồn khác ở mức −20 dB.

**Thời gian chạy:** 0,35 s cho một tệp 64 s kèm 32 điểm, tức **RTF ≈ 0,005** (2 luồng).

## 5. Khớp lỗ nào của P4
- **Sửa tay kiểu người, cắt trong khoảng lặng** (T4.7) và **xoá kỹ**: chỉ khi (a) phòng có vang *trước* khi sửa (+6–10 điểm cấp tệp so với khô ở cắt cứng, thăm dò A), hoặc (b) người sửa dùng fade-out / fade-in không chồng lấn. Với (b), cái bắt được là lỗ, không phải đuôi.
- **Vang**: chỉ loại vang có trước khi sửa (phòng thu thật, micro xa). **Không** cứu được ô «vang ×0,0–0,14» của T4.5, vì bộ đó áp vang sau khi sửa (thăm dò A, C).
- **Không** khớp kênh ứng dụng (chưa đo; codec có DTX / comfort noise lấp hoặc tạo lỗ là rủi ro), tệp dài, hay vu oan VSS.

## 6. Khác gì các hướng đã đóng
- **RT60-consistency cho xoá** (đóng 25/10): cách đó so RT60 hai cửa và giả định hai phòng khác nhau. Ở đây là **ràng buộc vật lý cục bộ tại điểm cắt** trong cùng phòng, gồm tắt không nhanh hơn phòng, không khoét dưới đuôi, không bậc ở đáy. Dù vậy, khi không có vang trước khi sửa thì số vẫn thấp (thăm dò A cột D).
- **Khử vang trước detector** (đóng): không khử gì; vang được dùng làm nhân chứng.
- **35 đặc trưng tay** (đóng): các đặc trưng đó là Praat / WORLD / MDCT / ENF / lặng trên cửa toàn cục hoặc 300 ms. Ở đây là đường bao 5 ms trong ±60 ms. Nhưng **cùng họ «thêm đặc trưng tay vào HGB»**, nên rủi ro thất bại giống hệt.
- **Tăng cường vang** (H1 / H2 / v2a, đóng): không học gì, không phụ thuộc biểu diễn L12 đã mất thông tin dưới vang.

## 7. Cách thử trong khung P4
1. **(0 GPU, ½ ngày)** Tính 9 đặc trưng tại các ứng viên sẵn có của `verify_v1` (≤ 8 / kênh / tệp; `arm_verify.file_feats` → `CACHE_X` kiểu `feats_extra`), nối vào 44 đặc trưng, học HGB OOF 5 fold theo người nói. Chấm ngansach3, báo 3 dòng vi, T4.5, `p4_suatay_mophong`, `p4_xoakhop_mophong`.
   - **Dừng nếu** 7b dòng (b) không tăng, hoặc vu oan dòng (a) / (c) tăng. Đây là tiêu chí của CHUNG §3.3.
2. **(GPU vài phút, P0 / `trich_khung.py`)** Dựng bộ dev **`p4_vangtruoc_mophong`**: `nguyen_ban` → RIR trong `rir_bank` (loại 3 RIR chấm) → `mo_phong_tay` cắt ở khoảng lặng (cứng / crossfade chồng lấn / fade-out–in) → khung XLS-R + fuse1. Chỉ bộ này mới trả lời được câu hỏi «fuse1 có đã bắt sẵn cái mà đuôi bắt không» trong trường hợp vang thật.
3. **(0 GPU)** Đề cử thêm cho xoá: điểm min khoảng lặng có «lỗ» hoặc `jump` cao mà fuse1 không có đỉnh trong 0,3 s; tối đa 1 ứng viên / tệp. Nhớ bài học `fz`: thêm đề cử mà không tách được thì chỉ thêm vu oan.
4. **Đề xuất cho P0:** trục vang của T4.5 hiện là kịch bản «rửa vết» (vang sau khi sửa). Nên thêm thứ tự **«vang trước khi sửa»** (thu trong phòng rồi mới sửa), là kịch bản phổ biến hơn. Thăm dò A: hai thứ tự cho 15–28 % so với 0–4 % ở cùng đặc trưng.

## 8. Chi phí
Mục 1: ½ ngày CPU. Mục 2: ½ ngày CPU + vài phút GPU trích khung. RTF phần thêm ≈ 0,005, xa trần 0,06. Không cần mô hình nền mới.

## 9. Rủi ro
- **Thăm dò B còn nhiễu:** chênh +3–7 điểm cấp điểm, n mốc trong khoảng lặng chỉ 49 / 69. Dễ là nhiễu ở ngân sách theo tệp; số cấp điểm 0,5 % lạc quan hơn ngân sách tệp nhiều.
- **Cùng họ với 35 đặc trưng đã chết.**
- **Lỗ khoét** là dấu vết của *một kiểu thao tác* (fade về 0, không chồng lấn). CONTEXT §19.D ghi bộ `p4_suatay_mophong` không giống trình biên tập thật. Trình có crossfade chồng lấn, codec và ồn đều lấp lỗ. Tệp thật có lỗ < −10 dB ở 6–36 % tệp (E). Phần này thuộc họ sàn ồn (h02), không phải đuôi vang. **Chưa biết** người sửa thật có tạo lỗ hay không: cần bộ `p4_suatay` của người thật; không được dùng `p4_suatay_claude` để chọn.
- Đuôi chỉ tồn tại khi điểm cắt còn trên sàn: 7 % ca khi khô, 31 % khi có vang (A). Với tệp phòng khô, tức đa số natvi / naten, phần phủ nhỏ.

## 10. Kết luận: **thấp**
- Dấu hiệu đuôi vang bị cụt **có thật nhưng nhỏ**. Nó chỉ xuất hiện khi phòng vang *trước* khi sửa: cắt cứng ở chỗ lặng tăng từ 8–10 % (khô) lên 15–19 % cấp tệp (RT60 > 0,5 s: tới 28 % @5 %). Trên dữ liệu nhóm, ghép với fuse1 thêm +3–7 điểm (cấp điểm).
- Nó **không** chạm được lỗ «vang ×0» của T4.5, vì bộ chấm áp vang sau khi sửa và việc đó xoá dấu hiệu theo cấu tạo (A: AUC 0,49–0,53; C: bắt 2–4 %).
- Phát hiện phụ đáng chuyển cho h02 / h01: **«lỗ khoét dưới sàn / dưới đuôi»** do fade-out rồi fade-in. fuse1 và `verify_v1` bỏ sót, vì sàn 10 % trên 300 ms không thấy lỗ 20 ms. Trên `p4_suatay_mophong`: 31 % vs 6 % (xoá), 57 % vs 27 % (ghép) cấp tệp @1 %. Có hai điều kiện: tệp thật cũng có lỗ ở 6–36 % tệp, và cần xác nhận người sửa thật có tạo lỗ.
- Nếu làm, chỉ làm mục 7.1 + 7.2 (rẻ, 0 GPU), gộp vào cùng một lần thêm đặc trưng với h02.
