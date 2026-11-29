# m09_suatay — tập sửa tay ≥ 60 % (báo riêng) · 11/11/2026

Mã thăm dò (CPU, 1 luồng, mỗi lần < 60 s): `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/n1111/m09_suatay/`
- `bao_suatay.py`: chỉ báo số, `.out`.
- `tach_rut.py`: tính liên tục ngữ cảnh qua mối.
- `dau_tai_moi.py`: dấu công cụ k09 tại mối biết trước.

`p4_suatay_claude` chỉ được dùng ở §1, để **báo số**. Không chọn tham số, không chọn phương pháp trên bộ này. Mục §2 chỉ dùng `p4_catlang_A` và `p4_suatay_mophong`.

## 1. Số vft4v trên `p4_suatay_claude` — CHỈ BÁO

**Số này đã có sẵn, chỉ chưa ai ghi vào bảng.** `cham_bo_moi --ban vft4v --p6-tron ft4v` (chạy trong `run_ft4v*_cham`) đã ghi:
- `experts/P4/dem/MOPHONG_vft4v{,s1,s2}_p4_suatay_claude.md`, ngày 10/11 05:40, 17:41 và 11/11 08:16;
- OOF `experts/P4/oof/vft4v{,s1,s2}_p4_suatay_claude.pkl`.

Ở đó ngưỡng là kiểu (a): mọi tệp thật natvi / naten fold khác, 0,5 %/kênh. Mình tính lại thêm ngưỡng (b) (không VSS) và mốc 0,4 % bằng `do_dieu_kien.nguong` / `cham_tep` y như vậy (`bao_suatay.py`). Ở dòng (a), số khớp tệp MOPHONG từng ô.

Cách đếm: n = 153 ca (vi 73 = thay 26 · chèn 21 · xoá 26; en 80 = 26 · 27 · 27). «Bắt» = `decode_file` + `edit_detected`, OOF theo fold người nói.

**Ngưỡng chuẩn: (b) cho vi, en không có VSS nên (a) ≡ (b). Ngân sách 0,5 %/kênh.**

| seed | vi chung | vi ghép (thay + chèn) | vi xoá | en chung | en ghép | en xoá |
|---|---|---|---|---|---|---|
| vft4v (s0) | 25/73 = **34 %** | 16/47 = 34 % | 9/26 = 35 % | 36/80 = **45 %** | 29/53 = 55 % | 7/27 = 26 % |
| vft4vs1 | 18/73 = **25 %** | 14/47 = 30 % | 4/26 = 15 % | 40/80 = **50 %** | 29/53 = 55 % | 11/27 = 41 % |
| vft4vs2 | 17/73 = **23 %** | 13/47 = 28 % | 4/26 = 15 % | 37/80 = **46 %** | 26/53 = 49 % | 11/27 = 41 % |
| **TB 3 seed** | **27 %** (CI95 Wilson ≈ 18–38) | 31 % | 22 % | **47 %** (≈ 36–58) | 53 % | 36 % |

**Các ngưỡng khác (chung, s0 / s1 / s2):**
- vi (a) @ 0,5 %:
  - chung 19 / 16 / 14 %, TB **16 %**. Mức này bằng verify_v1 16 % (#31, cũng ngưỡng (a)).
  - ghép 26 / 26 / 17 %; xoá 8 / 0 / 8 %.
- vi (b) @ 0,4 %: 34 / 25 / 21 %, TB 26 %.
- en @ 0,4 %: 43 / 48 / 43 %, TB 44 %.

**So với verify_v1 (ngưỡng (a)):**
- vi: 16 → 16 %, không đổi.
- en: 43 → 47 %.
- Chuyển sang ngưỡng (b), vi lên 27 %. Lý do: VSS đẩy ngưỡng vi lên. Riêng vi xoá (a) chỉ còn 0–8 %.

**Khoảng cách tới 60 %:**
- vi thiếu ≈ 24 ca (cần 44/73, đang ≈ 20).
- en thiếu ≈ 10 ca (cần 48/80, đang ≈ 38).
- Dao động giữa các seed lớn: vi xoá (b) 9 / 4 / 4 ca.

**Bộ dev mô phỏng khó hơn hẳn bộ Claude.** `p4_suatay_mophong` (được phép chọn trên bộ này), vft4v:
- vi thay / chèn / xoá 8 / 13 / 8 %, chung ≈ 10 %;
- en 20 / 22 / 3 %, chung ≈ 19 %.

Vì vậy chọn trên bộ mô phỏng là bảo thủ. Hai bộ chỉ cùng hướng tương đối.

## 2. Vì sao k09 làm vu oan bản rút lặng tăng +21…+29 điểm

### 2.1 Chẩn đoán: rút lặng và «xoá trong lặng» là CÙNG một phép tính vật lý

Mã sinh `experts/P4/e2_sua_thuoc.py`:
- `rut()` rút 40–60 % **giữa** một khoảng lặng ≥ 0,25 s, rồi `noi(..., "S3")`, tức bám điểm qua 0 + fade 64 mẫu.
- S2 xoá cắt ở **tâm** khoảng lặng, cũng bám qua 0 + fade 64.
- S3 xoá cắt ở điểm im nhất, cùng công cụ.

Vậy tại mối, bản rút lặng mang **đúng dấu công cụ** của S2 / S3. Thứ duy nhất khác là đoạn bị bỏ có chứa lời hay không.

**Thăm dò 1 (`dau_tai_moi.py`).** Đầu vào là 17 đặc trưng dấu công cụ của k09, có sẵn trong cache `experts/P4/cache/n1011_k09_suatay/dt_p4_catlang_A.pkl`; lấy ứng viên gần mối biết trước nhất (≤ 20 ms). AUC theo cặp so sánh:

| cặp | AUC | đọc ra |
|---|---|---|
| S2 xoá (n = 24) vs rút lặng (n = 47) | **0,46–0,62** trên mọi đặc trưng (cao nhất depth_db 0,62) | không tách được |
| S3 vs rút lặng | llr 0,80 · relpos 0,77 · log2L 0,78 | xem giải thích dưới |
| S1 / S4 vs rút lặng | spike 0,79–0,91, llr 0,13–0,22 | khác công cụ, tức khác kiểu cắt, chứ không phải có xoá lời hay không |

Cặp S3 tách được chỉ vì **vị trí cắt do bộ sinh đặt**: S3 cắt ở điểm im nhất (relpos trung vị 0,73), còn rút lặng cắt ở giữa (0,50). Người thật không theo quy ước này.

**Thăm dò 2 (`tach_rut.py`).** Thử đặc trưng ngữ cảnh mới (chưa họ nào đóng), lấy ±300 ms lời quanh khoảng lặng chứa mối:
- Δ mức, Δ F0 (bán cung), Δ MFCC giữa lời trái / phải;
- lệch sàn nhiễu 8 dải và lệch mức giữa hai nửa lặng;
- độ dài lặng;
- mỗi đặc trưng ở dạng thô và dạng phân vị so với các khoảng lặng tự nhiên trong cùng tệp.

Hướng AUC: dương = xoá.

| cặp | n | Δ mức | Δ F0 | Δ MFCC | sàn nhiễu | nửa lặng | độ dài lặng |
|---|---|---|---|---|---|---|---|
| catlang_A xoá S1–S4 vs rút lặng | 111 / 53 | 0,48 | 0,43 | 0,43 | 0,34 | 0,40 | 0,54 (vi 0,29 · en 0,67, ngược dấu) |
| suatay_mophong xoá vs rút lặng | 41 / 53 | 0,58 | 0,39 | 0,52 | 0,40 | 0,45 | 0,58 |
| xoá S1–S4 vs lặng tự nhiên | 111 / 433 | 0,56 | 0,47 | 0,61 | 0,56 | 0,66 | 0,69 |
| **rút lặng vs lặng tự nhiên** | 53 / 433 | 0,58 | 0,54 | 0,66 | 0,69 | 0,73 | 0,70 |

Dạng phân vị trong tệp cũng chỉ cho 0,37–0,58. Thăm dò này có hai lỗ: S4 hụt 1 và mophong hụt 8 vì không tìm được khoảng lặng chứa mối.

**Đọc ra:**
1. Lời hai bên mối liên tục như nhau, AUC ≤ 0,5. Lý do: đoạn xoá ngắn (trung vị 1,2–1,4 s), và bộ sinh, cũng như luật «mạch lạc», cắt ở ranh giới từ.
2. Đặc trưng lặng (sàn nhiễu, nửa lặng, độ dài) **ngược dấu**: rút lặng lệch hơn xoá. Đây là chữ ký của bộ sinh, không chuyển được sang người thật.
3. Rút lặng lệch khỏi lặng tự nhiên **ngang** xoá: 0,58–0,73 so với 0,47–0,69. Nghĩa là mọi đặc trưng cục bộ chỉ đo «có cắt trong lặng không», không đo «có mất lời không».

**Kết luận chẩn đoán:**
- Ở mối, xoá trong lặng và rút lặng không khác nhau về vật lý. Đường ROC (xoá vs rút lặng) của mọi bộ dò dấu cắt xấp xỉ đường chéo: thêm +1 điểm bắt xoá trong lặng thì tốn ≈ +1 điểm vu oan rút lặng.
- k09 A khớp đúng điều này: catlang S2 / S3 xoá +33…+60 điểm, rút lặng +15…+53 điểm.
- Phần duy nhất khác là **ngữ nghĩa** (mất từ), mà Assumption buộc nội dung sau sửa phải mạch lạc.

### 2.2 Thiệt hại thứ hai của k09 không liên quan rút lặng

natvi xoá −4,9 điểm, 7b vi chính thức −0,017 (hướng B).

Lý do: kênh dấu cắt gộp max vào **cùng** cột xoá. Nó ăn chung ngân sách 0,4–0,5 % của cột, nên ngưỡng cột xoá tăng và mối xoá trong lời bị mất. C1 / `lo_chu_v` đã gặp đúng cơ chế này.

Không chữa được nếu không có ngân sách riêng. Mà ngân sách riêng là đổi hợp đồng: CHUNG §3.1 chỉ có kênh ghép / xoá, và Req 4 vi đang 6,5–7,1 %.

## 3. Đường tới 150 ca người thật

**Hiện có 0/150.**
- `data_labels/v6/p4_suatay/` chưa tồn tại.
- Thư mục `../VoiceAudit_dl/goi_sua_tay/n01…n08/` không có `da_sua/`.
- Mỗi `phan_cong.csv` có 20 dòng × 8 người = 160 ca: xoá 53 / thay 53 / chèn 54. n01–n04 làm vi, n05–n08 làm en.
- Gói đã dựng từ 07/11 (#30), cùng 160 tệp gốc mà quy trình Claude đã sửa. Vì vậy đo được **cặp** người ↔ Claude.

**Cần:**
1. **8 người ngoài nhóm** (README mục 4; HUONG_DAN «người ngoài nhóm»), mỗi người 20 tệp × 3–5 phút ≈ 1–1,7 giờ. Nên có 1–2 người dự phòng: Claude đã phải bỏ 7/160 ca vì đoạn dán < 0,1 s, và người thật sẽ còn rơi thêm. Ngưỡng ≥ 50 ca mỗi kiểu chỉ dư 3–4 ca.
2. **Long gửi gói** (tar / Drive), nhận về `da_sua/` gồm wav 16 kHz mono + nhãn Audacity `.txt`.
3. **Chuyển bộ:**
   - `python -m experts.P4.sua_tay <da_sua> --goc-manifest data_labels/v6/natvi/manifest.json data_labels/v6/naten/manifest.json --nguoi nXX --cong-cu Audacity`
   - rồi `kiem_bo --moi` + `lockbox check` (bắt buộc ĐẠT).
4. **Chấm, chỉ báo.** Đường đi giống `run_suatay_claude.sh` + `run_ft4v*_cham.sh`:
   - `trich_khung.py chay/gop --bo p4_suatay` → `fuse1_p4_suatay.pkl`;
   - `ft3.py chambo --bo p4_suatay` cho ft2 + ft4v / ft4vs1 / ft4vs2 × 5 fold. Mất ≈ 10 s / 100 tệp / fold trên GPU (log ft4vs2), tức < 0,1 GPU-giờ cho cả 20 lượt;
   - `ft3_ghep`: **`p4_suatay` chưa có trong `BO`** (`experts/P4/ft3_ghep.py` dòng 21). Cần Long thêm 1 tên hoặc viết lớp bọc;
   - `cham_bo_moi --ban vft4v{,s1,s2} --p6-tron ft4v{,s1,s2} --bo p4_suatay` (CPU, không `--cham-nat`). `cham_bo_moi` và `run_serial` phải chờ khoá dùng chung rảnh;
   - `bao_suatay.py` (đổi tên bộ) để có dòng (b) và mốc 0,4 %.
5. **Không học** trên bộ này (P4 CLAUDE §6).

## 4. Ý tưởng, xếp hạng

| # | ý | loại | kết luận |
|---|---|---|---|
| 1 | Thu 150 ca người (§3) + đo cặp với `p4_suatay_claude` | điều kiện cần để có số T4.7 | **rất cần** (không tăng điểm mô hình) |
| 2 | Ghi số T4.7 hiện tại (§1) vào bảng requirement thay chữ «chưa đo» | sổ sách | làm ngay |
| 3 | Tách rút lặng khỏi xoá trong lặng bằng đặc trưng mới | mô hình | **thấp**: §2.1 cho AUC ≤ 0,62 (cục bộ / công cụ); chỉ còn lớp ngữ nghĩa |
| 4 | Tách bằng ngữ nghĩa: ASR từng từ + điểm bất ngờ của mô hình ngôn ngữ qua mối | mô hình | **thấp**: Assumption «mạch lạc» xoá đúng tín hiệu này; ASR vi (Zipformer) trên CPU gần hết RTF 0,06 (suy đoán, chưa đo) |

**Cơ chế của #1 (vì sao cần trước mọi hướng mô hình):**
- Chỉ tiêu nằm trên ca **người thật**. `p4_suatay_claude` cắt cứng ở chỗ lặng, ~50 % có fade 10 ms, do một quy trình máy làm.
- Người có thể dùng crossfade (S4, gần như không để dấu: catlang S4 xoá 0 %), hoặc cắt lẹm vào lời (dễ bắt hơn).
- Hướng chênh nên chưa biết. Số Claude 27 % / 47 % chỉ là điểm tựa.

**Khác các hướng đã đóng:**
- #3 không phải k09 A / B, C1: nó dùng họ đặc trưng **ngữ cảnh lời** (Δ mức / F0 / MFCC, phân vị trong tệp), không phải dấu công cụ. Kết quả âm củng cố việc đóng họ «dấu cắt trong lặng» vì lý do cấu trúc: hai lớp cùng một phép tính.
- #1 không phải hướng mô hình.

## 5. Ước lượng tăng điểm

Phải phân biệt con số đo với suy đoán:

| | số | loại |
|---|---|---|
| T4.7 hiện tại, `p4_suatay_claude`, (b) 0,5 % | vi **27 %**, en **47 %** (TB 3 seed) | đo, chỉ báo |
| Dải dự đoán trên 150 ca người: vi | 15–40 % | suy đoán |
| Dải dự đoán trên 150 ca người: en | 30–55 % | suy đoán |
| Xác suất T4.7 ≥ 60 % với vft4v: vi | < 5 % | suy đoán |
| Xác suất T4.7 ≥ 60 % với vft4v: en | ≈ 15 % | suy đoán |

Căn cứ của dải người thật: bộ mô phỏng sát kiểu người (vi 10 %, en 19 %) thấp hơn bộ Claude.

**Muốn vi lên 60 % phải nâng ghép vi.** Ghép chiếm 47/73 ca, đang 31 %. Đây là việc của m01 (nền vi) và 7a. Kênh xoá trong lặng bị chặn bởi §2.1.

## 6. Cổng đo đặt trước (cho lần chấm 150 ca người)

Khoá trước khi xem số:
- **Báo:** vft4v 3 seed (s0 / s1 / s2), vi dòng (b), en (a) ≡ (b), cả 0,5 % (chuẩn P0) và 0,4 %. Theo ngôn ngữ × thao tác + chung, kèm CI95 Wilson.
- **«Đạt T4.7» theo từng ngôn ngữ:**
  - TB 3 seed ≥ 60 % và **mỗi** seed ≥ 55 %.
  - Ghi riêng nếu cận dưới CI < 60 %.
- **Cổng đại diện của bộ Claude** (cặp, cùng 160 tệp gốc): McNemar người vs Claude trên các tệp gốc chung, mỗi ngôn ngữ.
  - Nếu |Δ| ≤ 10 điểm và p > 0,05: `p4_suatay_claude` được coi là đại diện, vẫn chỉ để báo.
  - Ngược lại: ghi rõ số Claude không dùng làm tham chiếu.
- **Hợp lệ dữ liệu:** `kiem_bo --moi` và `lockbox check` ĐẠT, ≥ 50 ca mỗi kiểu, ≥ 150 ca.
- **Không** chọn tham số hay đổi bản trên bộ này. Mọi thay đổi sau đó phải qua dev trước.

## 7. Rủi ro

- n nhỏ: CI ±10–11 điểm mỗi ngôn ngữ; một seed đổi 5 ca vi xoá (9 → 4).
- Người không ghi đúng mốc `.txt`. `sua_tay.py` lấy mốc từ nhãn, nên mốc sai làm Req 10 / bắt-đúng thấp giả.
- Người dùng tính năng crossfade / «tìm qua 0» của Audacity thì mối gần như không để dấu (S4: 0 %). Số thật có thể thấp hơn số Claude.
- **Dùng chung tệp gốc với bộ Claude:** đo cặp được, nhưng không độc lập về nội dung tệp gốc.
- **Nhãn rút lặng:** xếp «sửa» hay 01 là quyết định nhãn (`CONTEXT.md` dòng 879: «cần P0 chốt nhãn rút lặng»). Cổng «rút lặng ≤ +10» của k09 là cổng P4 tự đặt, không phải chỉ tiêu P0. Nhưng dù bỏ cổng đó, k09 A vẫn trượt vì natvi xoá −4,9 (§2.2).

## 8. Kết luận

| việc | kết luận |
|---|---|
| Số vft4v trên `p4_suatay_claude` (chỉ báo, (b) 0,5 %): vi **27 %** (34 / 25 / 23), en **47 %** (45 / 50 / 46) | đã có sẵn từ 10–11/11 |
| Thu 150 ca người thật | **rất cần** (0/150; ≈ 8 người × 1,5 h; < 0,1 GPU-giờ chấm) |
| Tách rút lặng khỏi xoá trong lặng bằng tín hiệu | **thấp**: cùng phép cắt, AUC ≤ 0,62 |
| Lối lên T4.7 vi | chỉ qua nâng ghép vi (m01 / 7a), không qua kênh dấu cắt |
