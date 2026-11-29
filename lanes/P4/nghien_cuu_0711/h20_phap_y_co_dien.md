# h20 — Pháp y âm thanh cổ điển (trừ ENF): DC offset, lượng tử / LSB, dither, vết lấy mẫu lại, thống kê mẫu, dấu vết phần mềm biên tập

*07/11/2026 · agent h20 · thăm dò CPU 2 luồng, ≈ 5 phút tổng. Mọi số dưới đây là **số thăm dò**, không phải số chính thức. Không chạm `p4_suatay_claude`, không mở bộ nghe VSS. Mã + pkl: `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/nc0711/h20_phap_y_co_dien/` (`fs.py` thống kê lược + tự kiểm, `local2.py` cục bộ, `bu.py` bù verify_v1, `emu.py` mô phỏng đường xuất, `dcfile.py` bẫy DC).*
*Lưu ý: hạn mức WebSearch chung của lượt đã hết giữa chừng — phần tài liệu dừng ở ~12 nguồn; chỗ nào lấy từ trí nhớ (không tra lại trong phiên) có ghi «chưa kiểm».*

## Kết luận ngắn
- **DC offset tại mối nối: chết** — t-step DC ±250 ms quanh mối, so tệp thật cùng vị trí: AUC 0,42–0,59 ở mọi ô (ghép / xoá × thường / kỹ / vụng × vi / en).
- **Lược histogram mẫu (dấu lượng tử khi đổi âm lượng trên số nguyên, không dither): có trên dữ liệu nhóm, nhưng là vết của bộ sinh.** Ghép thường AUC 0,83–0,86; xoá ≈ 0,5; kỹ ≈ 0,5; qua Zalo ≈ 0,5–0,6. Phần bắt thêm ngoài verify_v1: +2,7 điểm (vi) / +5,0 điểm (en) ghép thường, mà phải tiêu thêm một ngân sách vu oan.
- **Ngoài đời vết này chỉ sống trong một khe hẹp:** tệp 16 bit không nén, xuất bằng công cụ không dither (ffmpeg / pydub, chưa kiểm), và có đổi âm lượng cục bộ. Audacity mặc định (Shaped dither cho cả chuỗi khi có hiệu ứng) xoá nó: mô phỏng AUC 0,53–0,58. AAC 64k: 0,49. Xoá chỉ cắt–nối 16 bit trên Audacity ≥ 3.2 thì xuất bit-exact: không còn vết LSB nào.
- **Bẫy dữ liệu (phát hiện phụ có ích):** tệp «kỹ» của bộ sinh lệch DC cả tệp so với tệp thật (AUC 0,76 / 0,77; en 28 % tệp kỹ vượt p99,5 |DC| của tệp thật), và hầu như không còn lược (2 % so 22 % ở tệp thật). Đặc trưng DC / LSB nào thêm vào verifier sẽ học **bộ sinh**, không học thao tác sửa.
- Kết luận: **thấp**. Đóng cho cột điểm `ghep` / `xoa`. Chỉ giữ hai việc rẻ: kiểm rò bộ sinh, và (tuỳ chọn) một dấu hiệu cấp tệp cho `signs.py` sau khi có bộ xuất thật bằng các công cụ.

## 1. Ý tưởng
Pháp y cổ điển đọc lịch sử xử lý số ở mức mẫu:
- **(a) Mức lượng tử (QL) / lược histogram.** Nhân một đoạn số nguyên 16 bit với hệ số g ≠ 1 rồi làm tròn lại, không dither: với g > 1, 1 − 1/g số bin bị trống; với g < 1, 1/g − 1 số bin bị gấp đôi. Đoạn ghép đã chỉnh âm lượng cho khớp sẽ «lược», còn nền xung quanh thì không.
- **(b) Bước DC.** Hai bản ghi khác thiết bị / khác chuỗi xử lý thì có DC khác nhau.
- **(c) Lưới lượng tử.** Tệp xuất float / 24 bit: mẫu chưa bị sửa vẫn nằm đúng lưới k/32768, mẫu đã xử lý (fade, gain) thì lệch lưới. Cách này định vị hoàn hảo những mẫu đã bị xử lý.
- **(d) Vết lấy mẫu lại, băng thông.**
- **(e) Dấu vết phần mềm:** dither tạo hình, chunk / atom, chuỗi encoder.

## 2. Cơ chế (vì sao có thể bắt cái verify_v1 bỏ sót) — và vì sao gần như không
- verify_v1 / fuse1 đọc **bất liên tục băng rộng tại seam** (CONTEXT §19). XLS-R chuẩn hoá dạng sóng (trừ trung bình), và LSB nằm ở khoảng −90 dBFS. Vì vậy vết (a), (b), (c) **trực giao** với mô hình hiện tại. Đó là lý do duy nhất để thử.
- Nhưng ba lỗ lớn của P4 đều không có vết lượng tử:
  - Xoá kỹ / nối khớp là cắt–nối **không đổi giá trị mẫu**. Riêng fade 20 ms chỉ có 320 mẫu, quá ít cho histogram.
  - Kênh ứng dụng và vang: mọi codec có tổn hao giải mã ra giá trị float mới rồi lượng tử lại, nên lịch sử LSB mất sạch.
- Dither của trình biên tập phá (a). Theo tài liệu Audacity: Shaped là mặc định cho «High-quality conversion». Từ 3.2, Audacity theo dõi *effective format*: chỉ cắt–dán dữ liệu 16 bit thì xuất bit-perfect, không dither. Có hiệu ứng ở bất kỳ đâu thì **cả chuỗi** bị dither khi xuất 16 bit. Kết quả là vết bị trải đều cả tệp, không còn cục bộ.

## 3. Bằng chứng (tài liệu + mã)
| Nguồn | Năm | Nội dung chính | Ghi chú |
|---|---|---|---|
| Grigoras & Smith, «Quantization Level for Forensic Media Authentication», AES 54th Conf. Audio Forensics, [e-lib 17320](https://www.aes.org/e-lib/browse.cfm?elib=17320) | 2014 | 5 cách đo QL (histogram, độ dài, GCD, FFT, cepstrum); so QL gốc với bit depth của tệp; phát hiện xử lý; quy thiết bị | trả phí; không có số cho ghép / xoá cục bộ |
| [SWGDE Best Practices for Digital Audio Authentication](https://www.swgde.org/wp-content/uploads/2023/11/2018-09-20-SWGDE-Best-Practices-for-Digital-Aud.pdf) | 2018 (đăng lại 2023) | §4.4.3 QL / bit depth là kỹ thuật chuẩn của giám định viên | quy trình thủ công, không có số |
| [Audacity manual — Dither](https://manual.audacityteam.org/man/dither.html) | bản 09/2026 | Shaped là mặc định cho high-quality conversion; chỉ dither khi đầu ra hẹp hơn dữ liệu; 16→16 với dither «none» thì lossless | — |
| [Audacity 3.2 `SampleFormats`](https://doxy.audacityteam.org/class_sample_formats.html) | 2022 | «exported bit-perfect without dither» khi dữ liệu chưa xử lý; có vật liệu rộng hơn thì **cả chuỗi** cần dither; effective format «never narrower» | cơ chế khiến vết LSB không cục bộ |
| [Diễn đàn Audacity: xuất không sửa vẫn không bit-identical](https://forum.audacityteam.org/t/exported-unchanged-wav-files-are-not-binary-identically-to-the-original/64146) | 2021–22 | bản cũ / mặc định: re-export 16 bit thay đổi mẫu (dither) | giai thoại |
| Koenig & Lacey, AES: M4A iOS bị re-encode bởi 4 trình biên tập ([18738](https://aes2.org/publications/elibrary-page/?id=18738), [20467](https://aes2.org/publications/elibrary-page/?id=20467)); [AAFS 2017 C10](https://www.aafs.org/sites/default/files/media/documents/AAFS-2017-C10.pdf) (Voice Memos, cây quyết định) | 2017–2019 | cấu trúc tệp / metadata khác rõ sau khi qua trình biên tập | **cấp tệp**, không định vị; mất khi qua kênh |
| Phân tích cấu trúc container MP4 / MOV / 3GP của điện thoại ([tóm tắt](https://www.themoonlight.io/en/review/authentication-and-integrity-of-smartphone-videos-through-multimedia-container-structure-analysis)); Gloe+ [DFRWS 2014](https://dfrws.org/presentation/forensic-analysis-of-video-file-formats/) | gần đây (năm chưa xác minh) / 2014 | atom type / size / thứ tự phân biệt tệp gốc với tệp qua phần mềm | video; cấp tệp |
| Phát hiện lấy mẫu lại: [CMC 56(2) 2018](https://file.techscience.com/files/cmc/2018/v56n2/cmc.2018.902.902.pdf) (lệch năng lượng dải); [Hou+ 2014](https://www.journal.shu.edu.cn/CN/abstract/abstract5816.shtml) (đạo hàm bậc 2 phổ); [chống pháp y dual-path](https://www.bohrium.com/paper-details/antiforensics-of-speech-resampling-using-dual-path-strategy/812512522987896833-2861) | 2014–2018 | phát hiện lấy mẫu lại **cả tệp**; bị xoá được | không có bản cục bộ cho mối nối |
| [Signals 7(3):42](https://www.mdpi.com/2624-6120/7/3/42) | 2026 | đặc trưng tay không đủ cho định vị cấp khung; xoá khó nhất | đã có trong NGHIEN_CUU_2510 |
| [Fraunhofer IDMT Audio Forensics Toolbox](https://idmt.fraunhofer.de/en/institute/projects-products/audioforensics.html) | sản phẩm | tuyên bố phát hiện cắt / ghép qua vết mã hoá | không có số, đóng mã |
| Survey Nasr+ ([SpringerOpen](https://library.kab.ac.ug/Record/doaj-art-4f8fa8ca29254e3e8cdeceaaae26280a)) | 2025 | tổng quan forgery | chỉ thấy metadata |

**Không tìm được** bài 2023–2026 nào dùng DC / LSB / dither để **định vị** ghép hay xoá lời. Dòng này trong ngành đã dừng ở công cụ thủ công cấp tệp (SWGDE); dòng nghiên cứu đã chuyển sang ENF, nén kép và SSL.

*Chưa kiểm trong phiên (trí nhớ):*
- ffmpeg `swresample` mặc định `dither_method=none` khi chuyển flt→s16.
- pydub đổi gain bằng `audioop` trên số nguyên (không dither).
- SoX tự thêm TPDF dither khi giảm bit depth sau hiệu ứng (`-D` để tắt).
- Adobe Audition mặc định bật dither khi lưu 16 bit.
- Stamm & Liu 2010 (ảnh): lược histogram do tăng tương phản, phát hiện qua phổ histogram.

## 4. Thăm dò (CPU, natvi / naten cfg `goc`, bỏ `lockbox`)
**Thống kê lược** `comb(y)`: chi² mỗi bin của histogram giá trị mẫu so với trung bình 4 bin lân cận. Bỏ |x| ≤ 4, chỉ lấy bin có kỳ vọng > 20. Tín hiệu mịn cho ≈ 1,2; g = 1,12 không dither cho 22; TPDF cho 1,17 (tự kiểm trong `fs.py`). Cửa 1 s, bước 0,5 s, chỉ dùng mẫu |x| ≤ 600. Điểm = comb / median comb của tệp (`rel`).

**4.1 Cấp tệp, n = 60 / loại** (tỉ lệ tệp có comb > 2 · median |DC|, LSB):
| | thật | ghép thay | ghép thay kỹ | ghép thay vụng | xoá | xoá kỹ |
|---|---|---|---|---|---|---|
| vi | 0,22 · 0,44 | 0,32 · 0,42 | **0,02 · 1,88** | 0,25 · 0,61 | 0,12 · 0,48 | **0,02 · 1,43** |
| en | 0,18 · 0,87 | 0,48 · 1,11 | **0,12 · 2,96** | 0,55 · 1,08 | 0,20 · 0,61 | **0,10 · 5,52** |

**4.2 Cục bộ: lược trong [đầu − 0,5 ; cuối + 0,5] s (xoá: mối ± 0,5 s), so tệp thật ngẫu nhiên tại cùng vị trí.** «bắt» = vượt p99,5 của max-tệp trên 250 tệp thật cùng ngôn ngữ. n = 100 mỗi ô; en kỹ / vụng 40–80.
| AUC (bắt) | thay | chèn | thay kỹ | chèn kỹ | thay vụng | chèn vụng | xoá | xoá kỹ | xoá vụng |
|---|---|---|---|---|---|---|---|---|---|
| vi | **0,863 (10 %)** | 0,720 (6 %) | 0,585 (0) | 0,480 (0) | 0,712 (4 %) | 0,712 (7 %) | 0,639 (0) | 0,512 (0) | 0,547 (0) |
| en | **0,826 (18 %)** | 0,771 (20 %) | 0,490 (0) | 0,571 (0) | 0,762 (17 %) | 0,691 (20 %) | 0,507 (0) | 0,582 (1 %) | 0,468 (0) |

- **Bước DC** (t-thống kê trung bình ±250 ms tại mối, so cùng vị trí trên tệp thật): AUC 0,42–0,59 ở mọi ô; vượt p99,5 đối chứng 0–7 %. **Chết.**
- **Qua Zalo** (`app_zalo_tin_nhan`, n = 60): lược AUC 0,51–0,62, bắt 0–1,7 %. Bản `mp3_*` chỉ có 5 tệp thật mỗi ngôn ngữ, không đủ đo.

**4.3 Bù cho verify_v1** (ngưỡng xấp xỉ: p99,5 max cột ghép của verify_v1 trên `nguyen_ban` goc; mốc ±0,5 s; n = 300):
| | verify_v1 | lược | lược bắt & verify trượt | OR |
|---|---|---|---|---|
| vi ghép thay thường | 0,550 | 0,077 | **0,027** | 0,577 |
| vi ghép thay vụng | 0,708 | 0,056 | 0,000 | 0,708 |
| en ghép thay thường | 0,767 | 0,190 | **0,050** | 0,817 |
| en ghép thay vụng | 0,920 | 0,180 | 0,020 | 0,940 |

Phép OR tiêu hai ngân sách vu oan (≤ 1 %), nên lợi thật ở 0,5 % còn nhỏ hơn.

**4.4 Mô phỏng đường xuất thật** (tự sinh từ 200 tệp `nguyen_ban` vi + en: đổi âm lượng một đoạn 0,5–3 s, ramp 20 ms, rồi xuất; đối chứng là cùng tệp không sửa qua cùng đường xuất):
| đường xuất | gain ±1–6 dB: AUC (bắt @0,5 %) | gain ±0,5–1,5 dB |
|---|---|---|
| A — làm tròn int16, không dither (kiểu ffmpeg / pydub) | **0,863 (31 %)** | **0,900 (30 %)** |
| B — TPDF ±1 LSB cả tệp (gần Audacity mặc định sau hiệu ứng) | 0,577 (2,5 %) | 0,528 (0,5 %) |
| C — A rồi AAC 64k (ffmpeg) | 0,488 (1,5 %) | — |

→ Vết có thật về vật lý nhưng **chỉ sống ở đường A**. Dither (B) hay một lần nén (C) là về ngẫu nhiên.

## 5. Khớp lỗ nào của P4
- **Xoá kỹ, nối khớp, kênh ứng dụng, vang, tệp dài: không.**
  - Xoá và nối khớp không đổi giá trị mẫu.
  - Codec xoá lịch sử LSB.
  - Tệp dài: một tệp thật bị gain cả tệp đã cho lược toàn tệp (22 % tệp thật). Muốn dùng lược thì phải so tương đối trong tệp, như thế giảm thêm độ nhạy.
- **Ghép tiếng Việt (thường, có khớp âm lượng):** +2,7 điểm trên dữ liệu nhóm, nhưng do bộ sinh không dither. Không chuyển giao.
- **VSS:** nguồn YouTube đã qua AAC trước khi vào kho, nên cổ điển không có gì để đọc. Hướng này không trả lời được câu «vết cắt thật hay mô hình sai».

## 6. Khác gì các hướng đã đóng
- *«Gián đoạn mẫu»* trong 44 đặc trưng của verify_v1 và *35 đặc trưng tay* (Praat / WORLD / MDCT / ENF / lặng) đo dạng sóng và phổ, **không** đo lượng tử / LSB / DC. QL / lược là cơ chế mới với P4.
- Lưới MDCT / nén kép là của h05, sàn nhiễu là của h02, chữ ký thiết bị là của h12. Hướng này không lặp các hướng đó.
- Nhưng kết quả cùng dạng với các hướng đã đóng: vết chỉ có ở bộ sinh dễ, chết sau nén.

## 7. Cách thử trong khung P4 (nếu vẫn muốn)
1. **Kiểm rò bộ sinh — nên làm, 0,5 ngày, 0 GPU.**
   - Đo |DC| cả tệp, lược và tỉ lệ bit lẻ (en: 0,491 ở tệp sửa so với 0,498 ở tệp thật) theo `kind` × `thu_thuat`.
   - Đo tương quan điểm verify_v1 / fuse1 với |DC| trên tệp kỹ và tệp thật. Nếu dương thì verify_v1 đang ăn vết bộ sinh (chưa đo; XLS-R trừ trung bình nên khả năng thấp, nhưng các đặc trưng sàn nhiễu dải thấp của HGB thì chưa chắc).
   - Đề nghị chủ bộ sinh: (i) **dither TPDF khi đổi gain hoặc fade** (hoặc gắn nhãn đường xuất A / B / C theo công cụ), (ii) tìm và sửa nguồn lệch DC trong chuỗi «kỹ» (AAC / room tone / khử ồn).
2. **`signs.py` cấp tệp (tuỳ chọn, cần bộ thật).**
   - Ghi 30–50 tệp thật, sửa bằng Audacity 3.x, Audition, ffmpeg / pydub, app cắt trên điện thoại; xuất WAV 16 bit / float / M4A.
   - Đo bốn dấu hiệu: QL / lược, «mẫu lệch lưới 16 bit» (tệp float / 24 bit), phổ nhiễu dither tạo hình, chuỗi encoder / chunk.
   - Chỉ vào hồ sơ dưới dạng «tệp đã qua phần mềm xử lý số», **không** vào cột điểm. Một tệp thật chỉ chuẩn hoá âm lượng cũng sẽ bật dấu hiệu này.
3. **Đặc trưng verifier (không khuyến nghị):** lược cục bộ ±1 s quanh ứng viên, tương đối với tệp, thêm làm đặc trưng thứ 45. OOF 5 fold theo người, ngansach3, 3 dòng. RTF ≈ 0,001 (một `bincount` mỗi cửa). Kỳ vọng ≤ +3 điểm ghép thường trên dữ liệu nhóm và 0 ngoài đời.

## 8. Chi phí
- Thăm dò đã làm: ≈ 5 phút CPU.
- Bước 7.1: 0,5 ngày.
- Bước 7.2: 1 ngày, cần người thao tác phần mềm thật.
- Bước 7.3: 0,5 ngày.
- RTF không đáng kể.

## 9. Rủi ro
- **Học bộ sinh:** tệp kỹ lệch DC (AUC 0,76–0,77; en 28 % ở p99,5), ghép không dither thì lược. Đặc trưng cổ điển nào học trên natvi / naten sẽ ăn đúng các vết đó.
- **Chống pháp y tầm thường:** thêm dither, nhiễu −80 dB, một lần nén, hay đơn giản là mặc định của Audacity, là xoá hết vết.
- **Vu oan:** 18–22 % tệp thật đã có lược cả tệp (nguồn từng bị gain trên số nguyên), và dấu hiệu phần mềm cấp tệp bật trên mọi tệp thật chỉ bị cắt đầu / đuôi hay chuẩn hoá. Như vậy là trái luật «nhãn = dấu vết của sửa nội dung».
- **Tài liệu mỏng:** không có số 2023–2026; tra cứu bị cắt vì hết hạn mức tìm kiếm.

## 10. Kết luận: **thấp** (đóng cho cột `ghep` / `xoa`)
- DC chết.
- Lược / QL chỉ có trên bộ sinh không dither và trong khe «16 bit không nén + công cụ không dither + có đổi gain».
- Không chạm lỗ xoá kỹ / nối khớp / kênh / vang.
- Giá trị còn lại: (1) **kiểm rò bộ sinh** (DC chuỗi kỹ, gain không dither) để số OOF không lạc quan thêm; (2) dấu hiệu cấp tệp cho hồ sơ, sau khi có bộ xuất thật bằng các công cụ.
