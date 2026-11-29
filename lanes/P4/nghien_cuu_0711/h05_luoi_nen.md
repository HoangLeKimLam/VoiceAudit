# h05 — Lưới khung nén / nén kép bị lệch tại chỗ sửa (07/11/2026)

Thăm dò CPU (2 luồng), số **thăm dò**, không phải số chính thức. Mã: `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/nc0711/h05_luoi_nen/` (`grid.py`, `ctrl*.py`, `hosts.py`, `joints.py`, `joints.json`).

## Ý tưởng
Tệp gốc của nhóm (VSS, VoxPopuli, một phần Vox / Celeb) đã qua **AAC một lần trước khi bị sửa** (YouTube / nguồn phát hành), rồi mới hạ về 16 kHz PCM. Mã hoá MDCT để lại một **lưới khung** (AAC 1 024 mẫu ở 44,1 / 48 kHz): khi phân tích MDCT đúng cửa sổ, đúng pha, hệ số bị lượng tử về 0 nên phổ «thưa» hơn hẳn mọi pha khác. Cắt / chèn trên PCM đã giải mã làm **phần phía sau lệch pha lưới** (xoá L mẫu → lệch L mod 1 024; ghép → pha của tệp cho). Sau hạ mẫu 16 kHz, độ lệch còn là **lệch phân số mẫu** của mạng lưới 44,1 kHz, nên phía bị dịch gần như mất khớp ở mọi pha nguyên.

## Cơ chế (vì sao bắt được cái verify_v1 bỏ sót)
verify_v1 / fuse1 bắt **bất liên tục băng rộng tại seam**. Lưới nén thì đo trên **1–1,5 s mỗi phía**, không cần seam: crossfade 5–50 ms, cắt ở điểm qua 0, cắt ở khoảng lặng, nối khớp dạng sóng đều **không** sửa được pha lưới. Đây là tín hiệu trực giao với những gì verify_v1 đang dùng, và đánh đúng vào các lỗ «xoá kỹ / nối khớp / sửa kiểu người». Nó chết khi: nén lại cả tệp sau khi sửa (lưới mới liên tục che lưới cũ), phủ room tone cả tệp (lấp các hệ số 0), vang (tích chập làm mất độ thưa), bitrate gốc cao (AAC 128k mono không còn thấy).

## Bằng chứng (tài liệu + mã)
- **Yang, Qu, Huang**, MM&Sec 2008 → ACM TOMCCAP 2012, «Exposing MP3 audio forgeries using frame offsets»: xoá / chèn / thay / ghép ở ≥ 32 kbps, > 99 % (số theo `nghien_cuu_2510/truc2` A7). Giới hạn: cắt đúng bội số khung thì không để dấu.
- **Korycki**, Archives of Acoustics 2014 ([PDF](https://journals.pan.pl//Content/101430/PDF/07_paper.pdf)): mở rộng frame-offset cho AAC / Ogg Vorbis, 4 loại cửa sổ, histogram + gating để giảm báo giả.
- **Gärtner, Dittmar, Aichroth, Cuccovillo, Mann, Schuller**, AES 136 (2014), paper 9094 ([AES](https://www.aes.org/e-lib/browse.cfm?elib=17240)): dò gián đoạn lưới khung, đa codec (MP3, mp3PRO, AAC, HE-AAC), cả khi các đoạn qua codec khác nhau. Kèm **bộ dữ liệu sửa đa codec** (AES 54, 2014, [AES](https://www.aes.org/e-lib/browse.cfm?elib=17326), giấy phép Creative Commons). Toàn văn trả phí, chưa đọc được bảng số.
- **Bianchi và cs.**, EURASIP JIS 2014 ([link](https://link.springer.com/10.1186/1687-417X-2014-10)): nén kép MP3 qua histogram hệ số MDCT, có định vị theo cửa sổ ngắn; **khi bitrate lần 1 ≥ lần 2 thì dấu nén kép biến mất**. Đây là lý do kênh ứng dụng / xuất tệp bitrate thấp sẽ giết tín hiệu.
- **Xiang, Bestagini, Tubaro, Delp**, ICASSP 2022 ([arXiv 2203.16499](https://arxiv.org/abs/2203.16499)): Transformer gán nhãn từng khung MP3 là nén 1 lần / nhiều lần để định vị ghép, 486 743 clip; chỉ có MP3, không thử hạ mẫu.
- **Moussa và cs.** 2022–2023 ([arXiv 2207.14682](https://arxiv.org/pdf/2207.14682); SigPointer Interspeech 2023): định vị ghép seq2seq dưới MP3 / AMR-NB, +6–10 điểm khi nén mạnh. Học đầu-cuối, không dùng lưới tường minh.
- Arxiv 2407.21545 (2024, CC BY): nhận diện «từng nén» (MP3 / AAC / Vorbis) dễ học lối tắt tần cắt; AAC là ca yếu nhất (81 %). Gián tiếp cho thấy nên dùng chứng cứ cấu trúc (lưới) chứ không dùng dải phổ.
- **Khoảng trống:** không tìm được bài nào 2023–2026 về lưới khung AAC / Opus **sau khi hạ mẫu xuống 16 kHz**, cũng không có bài nào cho tiếng nói tiếng Việt. Tìm cả Opus / WhatsApp nén kép: không có (chỉ có AMR nén kép 2014–2021, ví dụ Büker & Hanilçi, 92–96 %).
- **Mã:** không có mã mở chuẩn. Bộ dò ở đây (≈ 60 dòng numpy / scipy, xem `grid.py`): tính MDCT ở **mọi** pha bằng FFT-conv cho từng bin 200–4 000 Hz. Độ thưa của mỗi khung là mean log|X| − log mean|X|, lấy trung bình theo khung để được S(φ). z = (median − min)/MAD. Lưới «có» khi hai nửa tệp cho cùng φ* (d ≤ 2 mẫu) và z ≥ 4. Cửa sổ dùng: KBD α = 4 (AAC), CELT 960 + 120 overlap + pre-emphasis 0,85 (Opus).

## Thăm dò (CPU, ≈ 14 phút tổng, vượt mức ~10 phút vì một lần chạy hỏng mất kết quả và phải chạy lại bản nhỏ hơn)
**A. Đối chứng** (4 tệp AMI thô, 4 s, tự nén bằng ffmpeg 7.0.2 tĩnh):
| nén trước | thấy lưới (hai nửa khớp d = 0) | z |
|---|---|---|
| không nén (AMI thô) | 0/4 | 1,5–3,5 |
| AAC 16 kHz 32k | 4/4 | 4,3–8,6 |
| AAC 44,1k 32k → 16k (cửa sổ KBD) | 2/2 | 22–64 |
| AAC 44,1k 64k → 16k (KBD) | 1/2 | 5–21 |
| AAC 44,1k 128k mono → 16k | 0/3 | ≈ 3 |
| Opus 48k 64k CELT → 16k (cửa sổ CELT + pre-emph) | 3/3 | 5,5–17,8 |
| Opus 24k (audio / voip, SILK-hybrid) | 0/3 | ≈ 3 |
Cửa sổ sine cho AAC: 0/4, phải dùng KBD. Hạ 44,1k → 16k → nâng lại 44,1k **không** làm giảm z (6,5 / 18,4 so với 6,6 / 18,6 khi đo trên bản giải mã 44,1k chưa hạ mẫu). Như vậy lưới AAC sống qua việc hạ mẫu 16 kHz.

**B. Tệp gốc của nhóm** (5 tệp / nguồn, 4 s giữa tệp, 4 giả thuyết AAC-16k / AAC-44,1k / AAC-48k / Opus-48k):
| nguồn | vss | voxp | vox | celeb | edacc | ami |
|---|---|---|---|---|---|---|
| có lưới (z ≥ 4, d ≤ 2) | **4/5** (AAC-44,1k, z 5–12) | **5/5** (44,1k hoặc 48k) | 2/5 | 1/5 | 0/5 | 0/5 |
Báo giả trên edacc + ami (40 phép thử): 0/40.

**C. Mối nối thật** (`natvi` vss / `naten` voxp, cfg `goc`, không lockbox). Mỗi phía một cửa sổ 1,5 s, bỏ ±60 ms quanh mối, giả thuyết AAC-44,1k. Điểm s = min trên hai phía của độ lệch pha nhìn từ phía kia, tính theo đơn vị MAD. Bản «có cổng» chỉ tính s khi max(z trái, z phải) ≥ 5; tệp không có lưới thì bỏ phiếu trắng. Mẫu âm là một vị trí ngẫu nhiên trên tệp `nguyen_ban` cùng nguồn. Cột verify_v1 là số mối mà điểm verify_v1 trong ±0,5 s vượt ngưỡng xấp xỉ: p99,5 của max điểm tệp thật cfg goc, gộp fold (vi xoá 0,954, en xoá 0,895, vi ghép 0,881, en ghép 0,559). Ngưỡng này **không** phải thước chính thức theo fold.
| bộ | n mối | AUC (không cổng) | lưới bắt (cổng, s > 0,6) | verify_v1 bắt |
|---|---|---|---|---|
| vss `xoa_loi` (fade 0 / 5 / 20 ms) | 12 | **1,000** | **9/12** | **0/12** |
| vss `ghep_thay` | 12 | 1,000 | 8/12 | 8/12 |
| vss `ghep_chen` | 8 | 1,000 | 8/8 | 6/8 |
| vss `xoa_loi_ky` | 8 | 0,736 | **0/8** | 0/8 |
| vss thật (`nguyen_ban`) | 18 | — | có lưới 17/18; s lớn nhất 0,47; **0/18** > 0,6 | — |
| voxp `xoa_loi` | 8 | 0,887 | 6/8 | 1/8 |
| voxp `ghep_thay` | 8 | 0,850 | 1/8 | 4/8 |
| voxp thật | 10 | — | có lưới 8/10; **2/10 > 0,6** (lớn nhất 3,8) | — |
- `xoa_loi_ky` chết vì đúng hai thủ thuật của bộ sinh, đọc từ `meta.thu_thuat`. `tay_aac_64` / `tay_aac_128` nén lại cả tệp sau khi sửa, nên thấy một **lưới mới liên tục** (z 22–69, d = 0). `room_tone_ca_tep` phủ nền cả tệp nên không còn lưới (z ≈ 3). Trong natvi cfg goc có 550 tệp phủ room tone, 262 tệp `tay_aac`, 147 tệp `tay_chuan_hoa`; naten có 220 room tone, 109 `tay_aac`, 59 `tay_mp3`.
- Với xoá thường, phía trái (không bị dịch) có z 11–17 còn phía phải chỉ z ≈ 3. Đó là dấu hiệu **lệch phân số mẫu** của mạng lưới 44,1k sau khi xoá, đúng như cơ chế dự đoán.
- Trên voxp, 2/10 vị trí thật vượt 0,6: có thể do chọn nhầm giả thuyết 44,1k / 48k (voxp trúng cả hai), cũng có thể nguồn có cắt thật. Chưa tách được.
- **Chưa đo:** max theo cả tệp (quét mọi vị trí) trên tệp thật, tức ngưỡng ngân sách 0,5 % thật; các cfg app / codec / vang; `p4_xoakhop_mophong` (nguồn voxp 181/445).

## Khớp lỗ nào của P4
- **xoá kỹ**: khớp **một phần**. Bắt được khi «kỹ» chỉ là crossfade / qua 0 / cắt ở lặng (vss `xoa_loi` 9/12, verify_v1 0/12). Không bắt được khi bộ sinh phủ room tone hoặc nén lại cả tệp (0/8).
- **nối khớp dạng sóng, sửa theo quy trình người**: cơ chế miễn nhiễm với cắt ở lặng / khớp dạng sóng, nhưng chỉ trên nguồn có lưới (voxp, vss). Chưa đo trên các bộ đó.
- **vu oan VSS** (sau khi mở bộ nghe mù, không làm bây giờ): lưới AAC của VSS liên tục trong 16/18 tệp thật. Nó có thể làm **trọng tài kỹ thuật** xem đỉnh FT-2 trên tệp VSS có phải một vết cắt *sau giải mã* hay không. Giới hạn: cắt hậu kỳ *trước* khi đăng YouTube thì vô hình, vì YouTube mã hoá sau.
- **tệp dài**: lưới ước lượng tốt hơn trên tệp dài. Theo dõi pha theo khung cho định vị đến cỡ 1 khung (23 ms).
- **Không** khớp: vang, kênh ứng dụng (nén lại bitrate thấp xoá lưới cũ, theo Bianchi 2014 và đúng như hiện tượng `tay_aac` ở trên).

## Khác gì các hướng đã đóng
Đã đóng «lưới MDCT cho AMR / Opus» là `experts/P4/dac_trung_them.mdct_grid`. Hàm đó đo năng lượng vi phân theo pha **576 / 1 152 mẫu ở 16 kHz**, trong khi lưới AAC-44,1k ở 16 kHz có chu kỳ **371,5 mẫu, không nguyên**. Nó không dùng MDCT đúng cửa sổ (KBD) và không tìm pha theo độ thưa. Nó chỉ dùng cửa sổ 1 s, rồi đổ chung vào HGB cùng 34 đặc trưng khác (BAO_CAO_2110 §7.6: cả gói 35 cột kém hơn). Lý do đóng («AMR / Opus không phải MDCT») nói về **kênh ứng dụng**. Nó không nói gì về lưới AAC của **tệp nguồn** trong cfg goc, và lưới đó chưa từng được đo đúng cách. Ở đây: đúng codec, đúng tần số gốc, đúng cửa sổ, đo độ thưa ở mọi pha, có đối chứng dương / âm. Hướng này không lặp ENF hay Negroni (đó là seam / tần thấp).

## Cách thử trong khung P4
1. `experts/P4/luoi_nen.py` (CPU, không học): (a) với mỗi tệp, tìm pha toàn cục cho 3–4 giả thuyết (AAC-16k / 44,1k / 48k KBD, Opus-CELT) trên ≤ 6 s và ~64 bin; z < 5 thì **bỏ phiếu trắng** (cột bằng 0, nên không đóng góp vu oan). (b) Có lưới thì theo dõi theo khung: độ tương phản «đúng pha / pha khác» và ước lượng lại pha trong cửa sổ trượt 1,5 s (bước 0,1 s), dò điểm đổi (CUSUM / PELT), cho ra điểm 20 ms.
2. Dùng làm **bộ đề cử thêm** cho verify_v1 (verify không cứu được mối không được đề cử) và 2–3 đặc trưng HGB (z lưới của tệp, s tại ứng viên, độ sụt tương phản). Ablation **theo nhóm**, không đổ chung (bài học của 35 cột).
3. OOF 5 fold theo người nói. Chỉ có 2 ngưỡng (cổng z, ngưỡng s) và chọn trên fold học. Ngân sách 0,5 % mỗi kênh dùng **max theo cả tệp** trên tệp thật của fold khác. Báo theo nguồn (vss / voxp / vox / celeb / edacc / ami) và theo cfg (goc, codec, app_*, từng thủ thuật «kỹ»), thêm `p4_xoakhop_mophong`, `p4_suatay_mophong`, `p4_khacnguoi_mophong`. Tuyệt đối không chọn trên `p4_suatay_claude`.
4. RTF: tìm pha bằng FFT-conv đủ mọi pha tốn ≈ 0,4 RTF (đo thô trên máy đang tải 60, 2 luồng, 180 bin). Theo dõi theo khung ở φ* rẻ hơn khoảng 100 lần. Mục tiêu ≤ 0,02, phải đo trên tệp 300 s.

## Chi phí
1–2 ngày CPU, không GPU, không dữ liệu mới. Quét cả natvi / naten (~25 giờ âm thanh) ở RTF 0,02 mất ~30 phút một nhân. Muốn có MP3 thì phải viết đúng bộ lọc lai polyphase + MDCT, hoặc tìm offset bằng mã hoá lại: thêm 1 ngày.

## Rủi ro
- **Phụ thuộc nguồn**: chỉ thấy lưới ở nguồn YouTube / nguồn phát hành đã nén AAC với bitrate vừa phải. edacc / ami 0/5, celeb 1/5. AAC 128k mono và Opus ≤ 24k không thấy. Lợi ích dồn vào vss / voxp / vox, nên dễ thành «học bộ dữ liệu».
- **Chuyển giao**: chỉ có ích khi tệp bị sửa thì **đã nén trước khi sửa** và **không nén lại / không phủ nền sau khi sửa**. Kênh ứng dụng, xuất MP3 / AAC bitrate thấp hơn và phủ room tone đều xoá tín hiệu. Cái cuối chính là thủ thuật «kỹ» của bộ sinh (0/8).
- **Vu oan**: voxp 2/10 vị trí thật vượt ngưỡng chưa rõ lý do. Chưa có thống kê max-cả-tệp. Tệp thật từng bị cắt sau một lần giải mã sẽ «đúng kỹ thuật» nhưng mang nhãn thật.
- **Đối kháng**: dễ né (nén lại cả tệp, hoặc cắt đúng bội số khung).
- **n nhỏ**: 8–12 mối mỗi ô. AUC 1,0 / 9 trên 12 chỉ là dấu hiệu, chưa phải ước lượng.
- MP3 (bộ lọc lai) và Opus-SILK chưa phủ.

## Kết luận: **đáng thử** (khoanh vùng hẹp)
Tín hiệu có thật trên dữ liệu của nhóm: lưới AAC sống qua việc hạ mẫu 16 kHz, có trong ~80–90 % tệp vss / voxp, và lệch đúng tại mối. Trên vss xoá thường, nó bắt 9/12 mối mà verify_v1 bỏ sót cả 12, ở chỗ có 0/18 vị trí thật vượt ngưỡng. Hướng này trực giao với seam nên đáng làm thành bộ đề cử phụ, rẻ và không học. Nhưng phạm vi hẹp: chết dưới nén lại, phủ room tone, kênh ứng dụng và vang; phụ thuộc nguồn; chưa có số ngân sách max-cả-tệp. Không phải lời giải cho lỗ kênh / vang / xoá kỹ kiểu bộ sinh, và không được kỳ vọng chuyển giao sang tệp kiểm tra nếu tệp đó không nén trước khi sửa.
