# NHÁP — Phụ lục cho P0: tệp «thật» mang vết cắt có sẵn từ nguồn (CHƯA GỬI — Long quyết)

Người viết: lane P4 (phát hiện lời bị GHÉP / bị XOÁ). Ngày 06/12/2026. Đây là bản nháp nội bộ; P4 không gửi, không tự loại tệp, không đổi nhãn. Số liệu chi tiết: `experts/P4/dem/N1206_B1E.md`.

## 1. Vấn đề

- Ngưỡng báo của mỗi kênh (ghép, xoá) được đặt sao cho tối đa 0,5 % tệp thật bị báo. Với khoảng 400–500 tệp thật mỗi lần đặt, ngưỡng rơi đúng vào **điểm của tệp thật cao thứ 3**.
- Hệ thống được dạy tìm dấu vết vật lý của chỗ cắt / nối. Nếu một tệp «thật» mà bản thân nguồn đã bị cắt / nối (video đã qua biên tập, bản ghi bị cắt sau khi giải mã), tệp đó mang đúng dấu vết cần tìm, đứng đầu bảng điểm và có thể quyết định ngưỡng.
- Tiền lệ: P0 đã chỉnh tập thật theo lập luận này hai lần — quyết định 21 (chuyển 100 tệp `nen_cuc_bo_ky` sang tệp sửa) và quyết định 22 (bỏ nguồn VSS khỏi tập đặt ngưỡng).

## 2. P4 đã đo gì (không dùng mô hình, tiêu chí đặt trước khi xem tệp nào đứng đầu)

Xét mọi tệp thật gốc: 521 tệp tiếng Việt (celeb, vsasv, vox) và 639 tệp tiếng Anh (voxp, edacc, ami).

1. **Lưới khung của bộ mã hoá âm thanh** (bằng chứng mạnh). Âm thanh đã qua MP3 / AAC / Vorbis mang một «lưới» khung đều đặn. Cắt sau khi giải mã làm lưới **lệch pha** đúng tại chỗ cắt; cắt trước khi mã hoá thì không. Đo độ lệch pha thành điểm z. Tiêu chí: z ≥ 10 ở nguồn mà 99 % tệp thật có z < 5.
2. **Gián đoạn dạng sóng** (bằng chứng yếu). Đo trực tiếp trên mẫu: âm đang to tắt / bật trong 2 ms (rơi ≥ 25 dB xuống sàn nhiễu của tệp), mẫu nhảy đột ngột giữa lời, khe dưới sàn nhiễu kẹp giữa lời. Tiêu chí con nào bắn trên > 5 % tệp thật của một nguồn thì coi là không đặc hiệu và bỏ ở nguồn đó. Phép đo này **kém nhạy**: chỉ bắt 4 % (tiếng Việt) / 10 % (tiếng Anh) vết cắt nối thẳng do P4 tự tạo, và gần 0 % mối xoá của P0. Vắng dấu hiệu dạng sóng không có nghĩa là không có vết cắt.

## 3. Kết quả

| tệp | ngôn ngữ, nguồn | thời điểm | bằng chứng | vị trí | có trong nhóm quyết định ngưỡng? |
|---|---|---|---|---|---|
| `v6naten_nguyen_ban_0268` | en, voxp | 1,02 s | lưới lệch pha z 65,8 (99 % tệp voxp < 1,0) | trong khoảng lặng | có — kênh xoá en (hạng ≤ 3 ở 6 / 15 lần đặt) và kênh ghép en |
| `v6naten_nguyen_ban_0056` | en, voxp | 2,75 s | lưới lệch pha z 79,2 | mép lời | có — kênh ghép en (2 / 15 lần đặt); ở bản có dùng lưới thì cả kênh xoá |
| `v6nat_nguyen_ban_0126` | vi, vox | 6,055 s | mẫu nhảy đột ngột, gấp 74 lần mức dao động cục bộ — tiêu chí này bị bỏ ở nguồn vox vì bắn trên 7,9 % tệp | trong lời | có — kênh xoá vi (hạng ≤ 3 ở 12 / 15 lần đặt) |

- Thêm 37 tệp có dấu hiệu dạng sóng (vi 20, en 17), phần lớn là «âm bật đột ngột ở đầu một đoạn lời» — có thể là âm bật tự nhiên. Không tệp nào trong số đó nằm ở hạng ≤ 3 của nhóm quyết định ngưỡng tiếng Việt.
- **Tiếng Việt:** 25 tệp thật đang quyết định ngưỡng (ghép 13, xoá 12) **không tệp nào có bằng chứng lưới**, và chỉ `0126` có dấu hiệu dạng sóng (yếu, xem trên). Các tệp mà ảnh phổ ngày 24/11 gợi ý có vết cắt (`0412`, `0064`, `0247`) không đạt ngưỡng đo: chỗ rơi lớn nhất 22 / 15 / 13 dB, mức sau chỗ rơi vẫn trên sàn nhiễu.
- **Tiếng Anh:** hai tệp voxp ở trên là bằng chứng rõ nhất — đúng kiểu «cắt sau khi giải mã».

## 4. Đề nghị quy trình soát MÙ

1. P4 gửi khoảng 40 tệp, đổi tên ngẫu nhiên, trộn thứ tự, **không kèm điểm, không kèm thời điểm, không cho biết nhóm**:
   - 3 tệp nghi vấn ở mục 3;
   - 6 tệp quyết định ngưỡng không có bằng chứng đo được (hạng ≤ 3 nhiều lần nhất: vi xoá `vsasv_0045`, `0412`; vi ghép `0114`, `0229`; en xoá `0423`, `0538`) — để biết người nghe có thấy điều máy đo không thấy;
   - 6 tệp có dấu hiệu dạng sóng mạnh nhất trong 37 tệp yếu;
   - 15 tệp thật chọn ngẫu nhiên (hạt giống cố định, cùng tỉ lệ nguồn) — đo tỉ lệ «nghe nhầm» trên tệp thật bình thường;
   - 10 tệp sửa của chính P0 (mối xoá nối thẳng và có fade) làm mồi — đo khả năng nghe ra vết cắt.
2. Người soát (P0) nghe trọn tệp và xem sóng / phổ, ghi: có vết cắt / nối / tắt tiếng bất thường không, ở giây nào.
3. Đề nghị luật phán (P0 quyết): một tệp thật được coi là «có vết cắt từ nguồn» nếu người soát đánh dấu trong ±0,1 s quanh bằng chứng đo được; tệp không có bằng chứng đo được thì cần hai người soát độc lập cùng đánh dấu một chỗ. Nếu tỉ lệ đánh dấu trên 15 tệp ngẫu nhiên cao hơn 2 / 15 thì kết quả soát không đủ tin.
4. Tệp được xác nhận thì P0 chuyển khỏi tập thật đặt ngưỡng (như quyết định 21). P4 không tự làm bước này.

## 5. Nếu P0 xác nhận thì số sẽ là bao nhiêu — GIẢ ĐỊNH, KHÔNG phải kết quả

Thước ghép cuối của P0 (giải mã A2X + A1R, ngưỡng 0,5 % mỗi kênh), trung bình 3 lần huấn luyện. Tệp bị loại ra khỏi cả tập đặt ngưỡng lẫn tập chấm. 7b = F1 phát hiện xoá; 10x = tỉ lệ mối xoá được báo đúng chỗ (≤ 500 ms); «Req 10 phần P4» = Req 10 tính riêng trên thao tác ghép + xoá.

| bản hệ thống | loại tệp nào | 7b vi | 7b en | 10x en | Req 10 phần P4, en | 7a en | tệp thật en bị báo ghép (tổng 3 lần) |
|---|---|---|---|---|---|---|---|
| hiện hành (W6B2M3) | không loại | 0,474 | 0,677 | 0,612 | 0,756 | 0,871 | 15 |
| hiện hành | 2 tệp voxp (lưới) | 0,474 | 0,689 | 0,643 | 0,765 | 0,868 | 18 |
| hiện hành | 2 tệp voxp + 37 tệp dạng sóng | 0,474 | 0,690 | 0,645 | 0,765 | 0,869 | 16 |
| bản có lưới cho tiếng Anh (thử nghiệm) | không loại | — | 0,639 | 0,555 | 0,736 | 0,870 | 15 |
| bản có lưới cho tiếng Anh (thử nghiệm) | 2 tệp voxp | — | 0,692 | 0,669 | 0,774 | 0,867 | 18 |

- Tiếng Việt: hầu như không đổi (+0,0003), vì không tệp nào trong nhóm quyết định ngưỡng có bằng chứng đo được theo tiêu chí đặt trước.
- Phép thử độ nhạy (không đặt trước, chỉ để tham khảo): nếu bỏ luật «không đặc hiệu» và loại cả 78 tệp có bất kỳ dấu hiệu dạng sóng nào (trong đó có `0126`), 7b vi 0,474 → 0,488 và Req 10 phần P4 vi 0,591 → 0,600; số tệp thật vi bị báo nhầm tăng 19 → 22 (tổng 3 lần). Đo riêng: chỉ loại `0126` cho gần đúng cùng con số (7b vi 0,488; bản có lưới cho tiếng Việt 0,534 → 0,545) ⇒ toàn bộ thay đổi phía Việt đến từ một tệp này. Vì vậy `0126` là tệp nên nghe trước nhất.
- Tiếng Anh: chỉ tiêu Req 10 phần P4 (cần 0,78) tăng ≈ +0,01 nhưng vẫn thiếu. Số của «bản có lưới» lạc quan: chính tín hiệu lưới vừa dùng để chọn tệp loại cũng là tín hiệu bản đó dùng để chấm.
- Cái giá: ngưỡng kênh ghép tiếng Anh cũng hạ ⇒ tệp thật bị báo ghép +3 (tổng 3 lần huấn luyện), 7a en −0,003.
