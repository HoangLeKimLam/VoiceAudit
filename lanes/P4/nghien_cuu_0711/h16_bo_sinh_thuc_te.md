# h16 — Bộ mô phỏng sửa thực tế và cách trộn vào tập học (07/11/2026)

Khoá: `h16_bo_sinh_thuc_te`. Mọi số «thăm dò» dưới đây là thăm dò CPU (2 luồng, ≈ 7 phút tổng), **không phải số chính thức**: ngưỡng tôi tự tính, không qua `ghep_thu`. Không dùng `p4_suatay_claude`, không mở bộ nghe. Mã thăm dò ở `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/nc0711/h16_bo_sinh_thuc_te/` (`p1_phan_ra.py`, `p1b_duoi.py`, `p2_thang_kho.py`, `p3_bo_sinh_nhom.py`, `p4_vi_tri.py`, kèm `*_out.txt`).

## 1. Ý tưởng
Dựng bộ sinh sửa «như trình biên tập thật»: cắt **giữa khoảng lặng** hoặc tại điểm năng lượng thấp nhất, bám điểm qua 0, crossfade ngắn, cắt lặng kiểu auto-editor / Auphonic, xoá từ đệm / rút khe từ kiểu Descript. Sau đó trộn vào tập học sao cho **không** làm hỏng số sạch như kpcombo đã làm (§20.A). Muốn vậy phải trả lời trước: kpcombo hại vì đâu, và bậc sửa thực tế còn để lại tín hiệu vật lý nào không.

## 2. Cơ chế — kết quả chính của thăm dò

**(a) kpcombo không hại theo kiểu «học cách bỏ qua mối mượt». Nó hại vì mô hình bắt đầu bắn vào tệp thật, ở đuôi vu oan.** Thăm dò 1 chỉ dùng OOF có sẵn, cột ghép, tệp thật `nguyen_ban` không VSS:

| | AUC mối vs max tệp thật | TPR @ FPR 0,5 % | 1 % | 2 % | 5 % | 20 % | p90 max tệp thật | đỉnh vu oan đầu bảng nằm ở chỗ lặng (< −30 dB) |
|---|---|---|---|---|---|---|---|---|
| vi verify_v1 | 0,923 | **0,51** | 0,58 | 0,64 | 0,78 | 0,91 | 0,127 | 1/15 (7 %) |
| vi kpcombo | 0,910 | **0,40** | 0,50 | 0,55 | 0,69 | 0,90 | 0,292 | 2/15 (13 %) |
| en verify_v1 | 0,975 | **0,78** | 0,83 | 0,91 | 0,93 | 0,98 | 0,045 | 2/18 (11 %) |
| en kpcombo | 0,968 | **0,66** | 0,70 | 0,79 | 0,89 | 0,98 | 0,240 | 6/18 (33 %) |

- Điểm tại mối không tụt. Đặt cùng ngưỡng của verify_v1, kpcombo bắt **bằng hoặc hơn**: vi ghép thường 0,56 so với 0,53, en 0,83 so với 0,79. AUC chỉ giảm 0,01, và ở FPR 20 % hai bản bằng nhau. Toàn bộ phần mất nằm ở FPR ≤ 2 %, tức đuôi trên của điểm tệp thật (ngưỡng 99,5 % lên từ 0,842 lên 0,925 với vi, từ 0,559 lên 0,852 với en).
- Đỉnh vu oan dời về chỗ lặng tự nhiên (en 11 % → 33 %). n chỉ 15–18 nên đây là gợi ý, chưa phải kết luận.
- Cột xoá không đổi: vi thường 0,29 → 0,27, en 0,27 → 0,30.
- **Đọc:** thêm mẫu dương mà đặc trưng không tách được khỏi chỗ ngừng tự nhiên (mối nối khớp nằm ở chỗ lặng hoặc mép VAD) có tác dụng như **nhãn nhiễu dồn đúng vùng dày mẫu âm**. Mô hình học cách nâng điểm ở các chỗ giống ngừng tự nhiên, nên đuôi 0,5 % của tệp thật phình ra. Đây là suy luận của tôi, khớp số ở trên và khớp tài liệu shortcut (Shim 2023; Rubio 2026: khoảng không-lời là shortcut lớn nhất).

**(b) Bộ sinh của nhóm gần như không bao giờ cắt trong khoảng lặng.** Thăm dò 4 đo tỉ lệ mối mà cả cửa ±60 ms quanh đó đều dưới −25 dB so với p95 của tệp:

| bộ | xoá thường / kỹ / vụng | thay | chèn | trung vị mức lớn nhất trong ±60 ms |
|---|---|---|---|---|
| natvi (nhóm) | **0 % / 0 % / 0 %** | 1–2 % | 0 % | −0,4 … −3,6 dB |
| naten (nhóm) | 4 % / 14 % / 0 % | 3–5 % | 0–9 % | −3,5 … −7,6 dB |
| `p4_xoakhop_mophong` (sox) | 26 % | 23 % | 19 % | −7 … −10 dB |

Mối của bộ sinh nhóm nằm **trong dòng lời** (ranh giới từ theo ASR, sát lời ở mức gần đỉnh). Điều này trái với mô tả «thường = cắt giữa khoảng lặng» ở `lanes/P4/CLAUDE.md` §4. Ngay cả bộ sox cũng chỉ có ¼ mối nằm trong lặng, vì nó cắt ở chỗ VAD chuyển trạng thái. Người sửa (Audacity, `claude_sua_tay.bien()`) thì cắt ở khe hoặc điểm im nhất. Như vậy có một **lệch vị trí** chưa bộ học hay bộ chấm nội bộ nào phủ, độc lập với lệch về kiểu fade / crossfade.

**(c) Thang khó vật lý, đo bằng dấu hiệu không học.** Thăm dò 2: tự sinh xoá từ 202 tệp `nguyen_ban` (vi 130 + en 130, không VSS, không lockbox), so với 1 207 khoảng lặng tự nhiên của chính các tệp gốc. Mẫu âm được khớp vị trí: tâm lặng, điểm im nhất, hoặc mép lời. Dùng 5 dấu hiệu (dip năng lượng, click |Δx|, bậc > 3,4 kHz, lệch hình phổ trái/phải, thoáng qua) và logistic CV 5 fold:

| kiểu nối | AUC logistic | TPR @ FPR 0,5 % | dấu hiệu mạnh nhất |
|---|---|---|---|
| S0 fade-out rồi fade-in 20 ms (kiểu «chỗ trũng» của bộ sinh cũ) | 0,993 | **0,76** | dip 0,987 |
| S5 cắt lẹm 30 ms vào từ («vụng») | 0,982 | **0,77** | dip 0,971 |
| S1 cắt cứng ở tâm lặng | 0,856 | 0,08 | thoáng qua 0,811 |
| S2 = S1 + bám điểm qua 0 | 0,788 | 0,03 | phổ 0,748 |
| S3 điểm im nhất + qua 0 | 0,678 | 0,03 | phổ 0,660 |
| S4 crossfade công suất 10 ms ở điểm im nhất | 0,663 | **0,01** | phổ 0,651 |

Thứ duy nhất còn sót sau S3/S4 là **hình phổ nền hai bên khác nhau**, vì hai nửa khoảng lặng lấy từ hai thời điểm khác nhau. AUC 0,65–0,75, quá yếu ở ngân sách 0,5 %. Kết quả này khớp §19.D (xoá nối khớp 0–7 %) và Moussa (cùng phòng 17–21 %). Lưu ý: dấu hiệu rẻ không phải là thứ XLS-R nhìn thấy, nên đây là chỉ báo, không phải trần.

**(d) Chỗ mâu thuẫn nhãn.** Cắt lặng kiểu auto-editor hay «Shorten word gaps» của Descript cho mối **giống hệt S1–S4 về vật lý**. Nhưng theo luật nhãn thì đó **không phải 03**, vì phần bị xoá phải ≥ 1 âm tiết (`lanes/P4/DU_LIEU.md`, bảng phạm vi: «Assumption: phần bị xoá ≥ 1 âm tiết»). Detector nào học bắn ở mối trong lặng sẽ bắn cả vào tệp chỉ bị cắt lặng (podcast, bài giảng). Muốn tách hai loại thì chỉ còn nội dung, mà nội dung lại trái Scope. Từ đệm («ừm / à») nằm giữa hai trường hợp: cần P0 quyết có tính là xoá lời hay không.

## 3. Bằng chứng (tài liệu và mã)

**Hành vi công cụ** (dùng để đặt tham số cho bộ sinh):
- Audacity «At Zero Crossings» dời mép chọn tới điểm qua 0 đi lên, ở chỗ biên độ lân cận thấp nhất; Delete mặc định không fade ([manual](https://Manual.Audacityteam.org/man/select_menu_at_zero_crossings.html)).
- Ardour tự fade 64 mẫu ([diễn đàn Ardour](https://discourse.ardour.org/t/snap-to-zero-crossing/79842)).
- REAPER mặc định fade / crossfade 10 ms khi tách item ([Cockos wiki](https://www.cockos.com/wiki/index.php/Preferences_Project_Defaults)).
- Auphonic cắt lặng theo VAD rồi crossfade các đoạn còn lại ([blog 2023](https://auphonic.com/blog/2023/05/09/automatic-silence-cutting/)).
- auto-editor (Unlicense) mặc định margin 0,2 s, ngưỡng 0,04. Tài liệu không nói có crossfade hay không, phải đọc mã nguồn trước khi mô phỏng ([GitHub](https://github.com/WyattBlue/auto-editor)).
- Descript: xoá từ đệm, rút khe từ, và tuỳ chọn «Avoid harsh cuts» **bỏ qua** những từ đệm không cắt sạch được. Như vậy chính công cụ tự chọn ra các ca khó nhất. Chỉ hỗ trợ en / de / fr / pt / it, không có tiếng Việt ([help Descript](https://help.descript.com/script-editing/filler-words), [shorten gaps](https://help.descript.com/script-editing/shorten-word-gaps)).

**Shortcut và dữ liệu:**
- Shim+ Interspeech 2023: can thiệp có kiểm soát cho thấy CM học shortcut lặng, có thể «hoàn hảo» hoặc «tệ hơn tung đồng xu» ([ISCA](https://www.isca-archive.org/interspeech_2023/shim23b_interspeech.html)).
- Rubio+ Odyssey 2026 (XLS-R + RawGAT-ST): can thiệp vào khoảng không-lời làm điểm dịch chuyển lớn nhất ([2607.03150](https://arxiv.org/abs/2607.03150); trang tóm tắt không có số EER).
- SAL 2026: mô hình dựa vào điểm chuyển tiếp; Cross-Segment Mixing kéo OOD 42,6 → 35,5 % ([2601.21925](https://arxiv.org/abs/2601.21925)). P4 đã thử CSM ở v2a, không được.
- LlamaPartialSpoof 2024/25: nhãn kiểu nối crossfade / cut-paste / OLA, EER tốt nhất 24,49 % ngoài miền ([2409.14743](https://arxiv.org/abs/2409.14743), [Zenodo 14214149](https://zenodo.org/records/14214149)).
- PartialEdit (Interspeech 2025): mô hình học trên PartialSpoof hỏng khi gặp sửa bằng mạng neural ([2506.02958](https://arxiv.org/abs/2506.02958)).
- arXiv 2601.21463 (2026): detector «tối ưu cho bất liên tục âm học của bộ sửa tay truyền thống» sẽ hỏng khi mối được làm liền ([2601.21463](https://arxiv.org/abs/2601.21463)).
- Son & Park, Sensors 2024: Audition «Mix Paste», tiếng Hàn, 933 tệp gốc, 2 604 tệp giả, phi thương mại. Độ chính xác 97,5 %, nhưng với copy-move kiểu chèn chỉ còn **59 %**. Tôi đoán phần lớn 97,5 % đến từ việc mã hoá lại bằng iTunes, không phải từ mối ([PMC10975275](https://pmc.ncbi.nlm.nih.gov/articles/PMC10975275)).
- MDPI Data 8(12):183 (2023): tiếng Hàn, 4 người, xoá / ghép bằng Audacity (trang trả 403, chỉ đọc được đoạn trích).
- Không bộ nào là tiếng Việt, và không bộ nào gắn nhãn «cắt giữa lặng».

**Cách trộn có ràng buộc:**
- Wang & Yamagishi, ICASSP 2023: cặp bona fide ↔ bản tạo từ chính nó, cộng loss tương phản đặc trưng, giảm EER rõ ([2210.10570](https://arxiv.org/abs/2210.10570)).
- Yan+ CVPR 2021, Positive-Congruent Training: focal distillation giữ đúng những mẫu bản cũ đã đúng, giảm «negative flip» khi cập nhật mô hình ([2011.09161](https://arxiv.org/abs/2011.09161)). Đây chính là ràng buộc «vu oan không tăng».
- pAUC ở dải FPR thấp: Zhu+ ICML 2022 / LibAUC ([2203.00176](https://arxiv.org/abs/2203.00176)); Yao+ NeurIPS 2022 ([2203.01505](https://arxiv.org/abs/2203.01505)).
- Curriculum: chỉ có bằng chứng ở cấp câu. Kim+ Interspeech 2025 (độ khó theo MOS) giảm EER tương đối 23 % trên ASVspoof21 DF ([2505.13976](https://arxiv.org/abs/2505.13976)). **Chưa có bài nào làm curriculum cho định vị mối nối.**

## 4. Thăm dò (đã chạy)
1. `p1_phan_ra.py` / `p1b_duoi.py`: OOF `verify_v1`, `kpcombo`, `fuse1` trên natvi / naten cfg `goc`. Ngưỡng = phân vị 99,5 % của max tệp thật `nguyen_ban` cùng ngôn ngữ, **gộp mọi fold**. «Bắt» = điểm max trong ±500 ms của mối vượt ngưỡng. Số ở mục 2a; `p1_out.txt` có thêm theo bậc thường / kỹ / vụng và cột xoá.
2. `p2_thang_kho.py`: 202 xoá tự sinh × 6 kiểu, 1 207 khoảng lặng âm (mục 2c).
3. `p3_bo_sinh_nhom.py`: cùng dấu hiệu trên xoá của bộ nhóm. Không khớp vị trí với mẫu âm nên số bị thổi, chỉ để tham khảo. Ví dụ: xoá kỹ fade 30 / 50 ms có TPR @ 0,5 % = 0,00, thường fade 0 có 0,26, sox 0,12.
4. `p4_vi_tri.py`: vị trí mối so với khoảng lặng, 1 400 mối (mục 2b).

## 5. Khớp lỗ nào của P4
`xoa_ky`, `noi_khop`, `suatay_kieu_nguoi`. Lỗ thực ra là **thiếu thước**: chưa có bậc «cắt giữa lặng» và chưa có «bản sinh đôi lành tính». Lỗ thứ hai là `vu_oan` theo hướng ngược lại: khi học bậc thực tế thì vu oan ở chỗ ngừng tự nhiên tăng, và tệp chỉ bị cắt lặng ngoài đời có nguy cơ bị gọi là xoá.

## 6. Khác gì các hướng đã đóng
- **kpcombo / v2k (§20):** học trên sox **cùng họ** với bộ chấm, mối ở mép VAD, không có mẫu âm khớp vị trí, không ràng buộc đuôi. Hướng này thêm 4 điểm khác về cơ chế:
  - (i) chẩn đoán mới: hại vì đuôi mẫu âm, không phải vì điểm dương tụt;
  - (ii) **mẫu âm cùng vị trí** trên tệp gốc;
  - (iii) **ràng buộc đuôi tệp thật** (kiểu PC-training hoặc pAUC);
  - (iv) bộ sinh theo **họ khác** bộ chấm, cắt giữa lặng, có bản sinh đôi lành tính.
- **H1 `--aug`, kcombo, gcombo, tvcombo:** các hướng này trộn thô thêm dữ liệu. Hướng này không trộn thô.
- **CSM (v2a):** CSM nối hai câu thật bất kỳ, còn hướng này mô phỏng đúng thao tác và vị trí của trình biên tập.

## 7. Cách thử trong khung P4
- **E0 — thước, nên làm dù kết luận ra sao.** CPU nửa ngày, GPU trích khung khoảng 15 phút (RTF trích 0,029).
  - Sinh `p4_catlang_mophong` từ `nguyen_ban` natvi / naten, giữ fold theo người, qua `kiem_bo --moi` và `lockbox`. Gồm S1–S4 cho xoá / thay / chèn, tham số lấy từ mục 3: qua 0 kiểu Audacity, fade 64 mẫu, crossfade 10 ms, margin 0,2 s.
  - Thêm **bản sinh đôi lành tính** gắn nhãn 01: chỉ rút lặng hoặc khe từ, không xoá âm tiết.
  - Chỉ chấm verify_v1, báo % bắt theo kiểu và vu oan trên bản lành tính ở ngưỡng ngansach3.
- **E1 — `kpcombo-C`.** CPU khoảng 1 ngày, 3 seed × 5 fold như kpcombo.
  - Tập học: họ A (kiểu Audacity / REAPER / Auphonic), seed và mã khác họ chấm.
  - Quy tắc trộn:
    - R1: mỗi mẫu dương có thêm ứng viên âm tại đúng các điểm cắt a, b trên tệp gốc, tỉ lệ ≥ 1:1, kể cả khi fuse1 không đề cử điểm đó.
    - R2: thêm trọng số âm cứng ở chỗ ngừng tự nhiên, tăng dần cho tới khi p99 max tệp thật trên OOF bằng verify_v1. Với HGB, làm bằng sample weight lặp; với mạng thì dùng focal distillation trên tệp thật.
    - R3: mẫu dương nào có «dư lượng gốc» bằng 0 (hình phổ hai nửa lặng khác nhau ít hơn trung vị tự nhiên) thì cho trọng số 0.
  - Chấm:
    - 3 dòng ngansach3, với điều kiện: vi 7a ≥ 0,643, (b) vu oan không tăng, (c) VSS không tăng.
    - Bộ chấm họ B: `p4_xoakhop_mophong`, `p4_khacnguoi_mophong`, `p4_catlang_mophong`.
    - `p4_suatay_claude` chỉ để báo cáo.
  - **Dừng** nếu (a) hoặc (b) 7a giảm hơn 0,01, hoặc các bậc thực tế tăng dưới 5 điểm.
- **RTF:** không đổi, vì chỉ thay đổi lúc học.

## 8. Chi phí
E0: khoảng 0,5 ngày, GPU khoảng 15 phút. E1: khoảng 1 ngày CPU. Không cần mô hình mới hay thư viện mới. Muốn mô phỏng auto-editor chính xác thì phải đọc mã nguồn của nó trước.

## 9. Rủi ro
- **R2 có thể làm dữ liệu mới «trơ»**, tức tương đương không thêm gì: lãi ròng 0. Cơ chế 2c gợi ý đây là kết cục hay gặp nhất với xoá.
- Tách họ sinh vẫn không đủ: hai họ do cùng một người viết thì cùng thiên lệch, và số trên bộ chấm mô phỏng vẫn lạc quan. Chỉ sửa tay thật mới phân xử được.
- Quy tắc nhãn cho từ đệm chưa có: phải chờ P0.
- Dấu hiệu rẻ không phải là XLS-R. Thăm dò 2 cho thấy dấu vật lý yếu, nhưng không chứng minh XLS-R cũng mù.
- n đỉnh vu oan nhỏ (15–18). Đuôi vi còn bị VSS làm nhiễu, dù tôi đã bỏ VSS khi đo.

## 10. Kết luận — **thấp** (với vai trò đòn bẩy nâng 7a / 7b)
- Bậc sửa thực tế (cắt giữa lặng, qua 0, crossfade) gần như **không còn dấu vật lý cục bộ**: TPR 1–8 % @ 0,5 % với dấu hiệu rẻ.
- kpcombo cho thấy đem các mẫu đó làm mẫu dương sẽ làm phình đuôi vu oan, chứ không dạy được gì thêm.
- Các quy tắc trộn mới (R1–R3) cùng lắm giữ số sạch không tụt. Kỳ vọng lãi ở xoá ≈ 0, ở ghép khác người có thể vài điểm. Không đủ đưa 7a vi từ 0,648 lên 0,80 hay 7b lên 0,65.
- **Phần có giá trị chắc chắn là E0 (thước).** Nó cho ra: bậc «cắt giữa lặng» trong bộ chấm chung, bản sinh đôi lành tính để đo vu oan ngoài đời, và sửa lại mô tả bộ sinh nhóm («thường» thực ra cắt trong dòng lời: 0 % mối xoá vi nằm trong lặng). Cả ba nên gửi P0, cùng với đề xuất `lanes/DE_XUAT/0711_P4_bac-noi-khop.md`.
