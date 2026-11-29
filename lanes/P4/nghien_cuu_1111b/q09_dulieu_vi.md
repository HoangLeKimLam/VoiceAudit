# q09_dulieu_vi — Dữ liệu tiếng Việt cho 7a / 7b vi (n1111b, 11/11/2026)

> Chỉ nghiên cứu, không học, không GPU, không tải dữ liệu lớn. Mọi số lấy từ manifest, OOF và bảng có sẵn. Thăm dò CPU < 60 s, 1 luồng; mã ở `scratchpad/n1111b/q09_dulieu_vi/` (`kiemke.py`, `ung_nguon.py`).

## 0. Kết luận ngắn

1. **Thêm dữ liệu không phải đòn bẩy cho 7a vi.** Theo đường học có sẵn, 8 lần thêm dữ liệu cho Δ 7a vi trong khoảng [−0,038; +0,035], trung bình ≈ −0,01, và **0/8 lần qua cổng**. Cùng thời gian đó, đổi sang thành viên khác nền (m01 A1) cho +0,045 ở cả 3/3 seed. Khả năng chỉ nhờ dữ liệu mà STACK đi từ 0,758 lên 0,80: **< 3 %**. Với 7b, m10 đã chứng minh trần < 0,65 nên dữ liệu không đổi được kết luận.
2. **Lỗ thật nằm ở cơ cấu, không ở số giờ.** Tính trên tập học của thành viên m01:
   - 52 % cửa sổ vi đến từ **một** YouTuber (VSS);
   - 65 % cửa sổ vi dồn vào fold 0;
   - dương không-VSS chỉ có 2 280 cửa sổ của 98 người;
   - vsasv có 0 dương.
   
   Tiếng Anh chỉ có 7 874 cửa sổ mà vẫn đạt 0,85, nên vấn đề không nằm ở khối lượng.
3. **Nguồn mới hợp lệ còn chưa khai thác:**
   - **YODAS / YODAS2 vi** (CC BY 3.0, hàng trăm đến hàng nghìn giờ YouTube). k10 thực ra **không** học YODAS2: shard duy nhất đã tải chỉ có 40 video, và bộ chấm đã dùng hết (k10 §9). Bản k10 chỉ học 60 tệp của 8 kênh.
   - **Common Voice vi** (CC0): còn ≈ 140 người chưa dùng, thiết bị đa dạng.
   - **FLEURS vi** (CC BY 4.0, 13 h).
   - **Cào thêm kênh CC BY** qua chuỗi P2: hiện mới có 11 kênh, 6 h.
4. **Đề xuất duy nhất đáng thử (A):** học thành viên khác nền thứ 3 (hoặc Zipformer seed 2) trên một hỗn hợp dữ liệu **khác** FT-4v, để giảm tương quan đuôi. Lãi kỳ vọng +0 … +0,02 7a vi trên STACK; khả năng góp phần đạt 0,80 ≤ 3–5 điểm %. Chi phí ≈ 3–5 GPU-giờ, RTF +0 nếu thay thành viên, +0,02 nếu thêm thành viên.
5. **Hai việc vệ sinh phải làm trước mọi dữ liệu mới:**
   - (B) gom người nói giả theo embedding, vì FOSD / VLSP / YODAS đang lấy `person` = băm từng tệp;
   - (C) dedupe với tập khoá, vì mã kênh của YODAS đã bị làm mờ.
6. **Câu hỏi cho P0 (không tự quyết):**
   - Toàn bộ host dương vi hiện có là dữ liệu **NC** (Vietnam-Celeb, VoxVietnam, VSASV, cc-by-nc-4.0) hoặc VSS (kênh YouTube giữ theo quyết định nhóm trưởng). Brief n1111 §4.6 đòi CC BY / BY-SA / CC0, còn `lanes/DU_LIEU.md` §6.6 cho dùng nội bộ kho nghiên cứu NC. Hai luật lệch nhau.
   - **Không** được thêm tệp thật sạch vào bể ngưỡng: làm vậy là pha loãng phân vị, tức lách thước (§5).

## 1. Kiểm kê dữ liệu vi hiện có (manifest, bỏ lockbox; `kiemke.py`)

### 1.1 Tập tự tạo — nền học của FT-4v / verify / m01

| nguồn (`natvi`) | tệp | giờ | người | host | giấy phép gốc | ghi chú |
|---|---|---|---|---|---|---|
| vss | 5 125 | 16,10 | 2 (`nguyenkhangofficial` 5 051 + 74) | 825 | kênh YouTube, giữ theo quyết định nhóm trưởng | 37 % tệp; (b) bỏ VSS khi chấm |
| celeb (Vietnam-Celeb) | 4 400 | 9,96 | 83 | 752 | cc-by-nc-4.0 (bản gốc) | |
| vox (VoxVietnam) | 2 419 | 6,19 | 17 (1 người 356 tệp) | 564 | cc-by-nc-4.0 | |
| vsasv | 1 920 | 3,03 | 26 | 700 | cc-by-nc-4.0, gated | |
| **tổng natvi** | 13 864 | **35,3** | **128** | 2 841 | | người mới của celeb / vox = tập khoá ⇒ không lấy thêm được |

Các bộ phái sinh của P4 có **cùng người nói** với natvi nên không thêm người: `p4_hoc_bien` 10 800, `p4_hoc_kenh` 3 110, `p4_hoc_khop` 1 167, `p4_hoc_xoakhop` 834.

### 1.2 Dữ liệu ngoài đã dùng

| bộ | vi tệp | người | nguồn · giấy phép | dùng |
|---|---|---|---|---|
| `p4_hoc_ft3` | 793 | vlsp 112 · fosd 36 · celeb 10 · cvvi 6 · vox 1 | VLSP2020 / FOSD CC BY 4.0, CV CC0 | học FT (D′, FT-4v, m01) |
| `p4_hoc_am_ngoai` | 1 636 | vlsp 700 · fosd 597 · cvvi 122 | như trên | học âm (E6, đã đóng) |
| `p4_hoc_tepdai_vi` | 589 | 8 kênh / 60 host | YouTube CC BY | học tệp dài; âm k10 FT |
| `p4_that_ngoai_cvvi / fosd / vlsp` | 150 mỗi bộ | 88 / 150* / 150* | như trên | chấm vu oan (0–2 / 150) |
| `p4_that_ngoai_yodas2` | 135 cửa sổ | 27 video | YODAS2 vi000 shard 1, CC BY 3.0 | chấm (5–12 / 135) |
| `p4_that_ngoai_datahive` | 117 cửa sổ | 8 người | CC BY 4.0, gọi qua app | chấm (0–3 / 117) |
| scrape vi (`hosts_stats.json`) | 1 757 đoạn / 282 dài | **11 kênh**, 56 video | YouTube CC BY | 6,0 h + 5,2 h |

\* `person` = băm từng tệp (FOSD / VLSP không có mã người nói) ⇒ «người» là người giả (xem §6).

Bản thô có sẵn ở `VoiceAudit_dl/e4_ngoai/raw`:
- CV vi: train 2 298 câu / **1 người**; test 1 079 / 121 người; other 10 657 / 227 người.
- FOSD: 2 parquet. VLSP: 3 parquet.
- YODAS2: **1 shard**, 40 video.

### 1.3 Tập học thật của thành viên m01 (`cache/n1111_m01_nen_vi/ung.pkl`, `ung_nguon.py`)

| | cửa sổ dương | cửa sổ âm | tệp | người |
|---|---|---|---|---|
| vss | 1 600 | 8 005 | 1 792 | 2 |
| celeb | 1 342 | 3 024 | 1 249 | 81 |
| vox | 938 | 3 143 | 766 | 17 |
| vsasv | **0** | 313 | 127 | 18 |
| **vi tổng** | 3 880 | 14 485 | 3 934 | 118 |
| en | | | 2 316 | 7 874 cửa sổ |

- Theo fold, số cửa sổ vi là 11 912 / 1 755 / 1 316 / 1 221 / 2 161: fold 0 giữ 65 %, vì VSS nằm ở fold 0.
- Thăm dò tự nhiên:
  - fold 0 học trên ≈ 6,4 k cửa sổ vi, không có VSS: AUC ứng viên vi 0,855–0,862;
  - fold 1–4 học trên ≈ 16–17 k cửa sổ, có VSS: AUC 0,837–0,898.
  - ⇒ Thêm ×2,6 khối lượng từ một người không thấy lãi trên lời không-VSS. Có lẫn hiệu ứng độ khó của fold, nên chỉ là chỉ báo.

## 2. Đường học có sẵn: thêm dữ liệu cho gì?

| lần thêm | lượng | thước | Δ 7a vi | Δ 7b vi | phụ | kết quả |
|---|---|---|---|---|---|---|
| D′ = B + `p4_hoc_ft3` (#45–#48) | +1 260 bản ghi (≈ 9 % tập FT); vi +≈ 165 người giả (lời đọc) | verify, ngansach3, (b) | **+0,035** (0,590 → 0,625) | −0,004 | en 7b **−0,159**; FT riêng natvi ghép 50 → 47 %, xoá 18 → 10 %; vu oan (a) 25 → 35 / 939; sửa tay vi 26 → 34 % | không nhận |
| gcombo (§12.3) | +2 957 ca mô phỏng sửa tay | verify (a) | −0,034 | −0,025 | sửa tay mô phỏng +6…+15 điểm | không nhận |
| kcombo (§16) | +3 110 bản qua kênh app | HGB xoá | −0,008 | recall giảm | vu oan 33 → 26 | đóng |
| E6 amcombo (#37) | +2 336 tệp thật ngoài làm âm | verify | −0,008 | −0,005 | vu oan ≈ | đóng |
| E6b (#67) | +1 215 âm đúng miền en | verify | — | — | vu oan en 1,7 % không đổi | đóng |
| D3 ft3v (#66) | +687 bản vang sau khi sửa | verify (b) | −0,038 so với D′ | +0,003 | vang03 ×0,02–0,13 không đổi | đóng |
| k10 FT (#152) | +60 tệp YouTube làm âm khó, lặp ×3 | dải đuôi fold 0 | TPR +0,015 (cổng +0,02) | — | vu oan YODAS2 8,1 → 8,9 %; tepdai_dev_vi 21 → 15 % | trượt |
| m04 pilot (#171) | lặp ×3 ô xoá yếu + ignore lặng | FT riêng fold 0 | — | xoá vi **+4,3 điểm** | nhiễu seed cùng ô −14,9 … +1,1 | trượt |
| *đối chứng: đổi nền* m01 A1 (#173) | cùng dữ liệu, whisper 6 tầng | @ 0,5 %, 3 seed | **+0,045** (+0,037 / +0,048 / +0,049) | 0 | vu oan +3 / +1 / 0 | chờ luật #174 |

Đọc bảng:
- **Độ dốc 7a vi theo dữ liệu (cùng công thức) ≈ 0.**
  - Năm lần có số 7a cho trung bình −0,011, khoảng [−0,038; +0,035].
  - Độ lệch chuẩn seed của 7a vi @ 0,5 % là 0,011 (0,706 / 0,701 / 0,684). Ở mức FT riêng, nhiễu seed là 9–21 điểm (#55, #171).
  - ⇒ Mọi hiệu ứng dữ liệu đều chìm dưới sàn phân giải.
- **Tăng số người nói không đủ, phải đúng miền.** D′ thêm ≈ 165 người giả, tức số người vi tăng hơn gấp đôi, nhưng ghép natvi trong FT riêng 50 → 47 %. Dữ liệu chỉ giúp đúng ô nó mô phỏng: sửa tay +8, vang trước khi sửa +16, và đổi lại một ô khác tụt (en xoá −16).
- Lãi lớn duy nhất của dự án (+0,045) đến từ **đa dạng mô hình**: tương quan đuôi 0,57 so với 0,8–0,9 giữa các thành viên cùng nền (m01 §2).

## 3. Nguồn tiếng Việt MỚI — tra 11/11 (bổ sung `nghien_cuu_0711/du_lieu_ngoai/d1–d5`)

| bộ | giấy phép (nguyên văn / thẻ) | hợp CS | giờ vi | người / kênh | kiểu lời · kênh ghi | đã dùng? | dùng cho | rủi ro |
|---|---|---|---|---|---|---|---|---|
| **YODAS vi000** ([espnet/yodas](https://huggingface.co/datasets/espnet/yodas)) | `cc-by-3.0` (chỉ video CC) | có, phải lọc | ≈ 650 h (ước theo 75 GB); vi100/101 ≈ 900 GB | mã video đã bị làm mờ; ≈ 1 video ≈ 1 người | YouTube tự phát: vlog, nói chuyện; 16 kHz, đoạn 3–10 s | **chưa** | host ghép / xoá cho thành viên (A); âm | tôn giáo / trẻ em / TTS (d1: 2/2 video mẫu dính); jump cut thật ⇒ nhiễu nhãn âm; không lọc được kênh chuyên nghiệp |
| **YODAS2 vi000** ([espnet/yodas2](https://huggingface.co/datasets/espnet/yodas2)) shard ≠ 1 | `cc-by-3.0` | có, phải lọc | 465 shard ≈ 687 GB, ≈ 40 video / shard | ≈ 18 k video (ước) | YouTube nguyên video 24 kHz, có mốc phụ đề | chỉ shard 1, để chấm | host tệp dài; âm đúng miền | như trên; trùng kênh với tập khoá cào (không kiểm được qua mã) |
| **Common Voice vi** (Mozilla DC, v17: 5,91 h / 150 người đã duyệt [MFA card](https://mfa-models.readthedocs.io/en/latest/corpus/Vietnamese/Common%20Voice%20Vietnamese%20v17_0.html)) | CC0-1.0 | có | ≈ 6 h duyệt + phần other | ≈ 350 người có trong bản tải; đã dùng ≈ 210 ⇒ **còn ≈ 140** | đọc câu, **thiết bị của người đóng góp** (điện thoại / laptop), nam lệch (train 2 287/2 298 nam) | một phần | host ghép **khác thiết bị**; nguồn lời ghép khác bản ghi | ít giờ; 1 người chiếm cả split train |
| **FLEURS vi_vn** ([google/fleurs](https://huggingface.co/datasets/google/fleurs)) | `cc-by-4.0` | có | 13,3 h / 4 212 câu | số người chưa kiểm | đọc Wikipedia, 16 kHz | **chưa** | host / nguồn lời ghép | lời đọc ≠ miền vu oan |
| FOSD phần còn lại ([doof-ferb/fpt_fosd](https://huggingface.co/datasets/doof-ferb/fpt_fosd)) | `cc-by-4.0` | có | thẻ mirror: 25,9 k câu («100 h») | không có mã người nói | đọc / tin, codec mp3 | 2 parquet | host | rò người nói (§6) |
| VLSP2020 VinAI phần còn lại (mirror doof-ferb) | `cc-by-4.0` (thẻ mirror) | có (theo mirror) | 100 h | không có mã người nói | đọc + tự phát | 3 parquet | host | như trên; giấy phép gốc VLSP cần P0 xác nhận |
| **Tự cào qua chuỗi P2** (`v6/scrape`, `channels_whitelist.tsv`) | YouTube CC BY, kênh không chuyên | có | hiện 6 h + 5 h / 11 kênh; candidates vi 609 video / 19 kênh | theo kênh, crc32 tập khoá tự áp | talk / vlog thật | một phần | host đúng miền + âm | chậm (P2 giữ mã); 240 đoạn bị loại vì tôn giáo |
| VoxLingua107 vi | «CC BY 4.0 … copyright remains with the original owners» | chưa rõ | 64 h | không biết kênh | YouTube theo từ khoá | chưa | (dự phòng) | chưa rõ quyền |
| DataHive | `cc-by-4.0` | có | 3,5 h | 8 người | gọi qua app (Opus, DTX) | **hết**, đang dùng để chấm | — | chia học / chấm thì mất bộ chấm app thật duy nhất |

**Loại** (ghi lại để khỏi tra lại):
- [VietSuperSpeech](https://arxiv.org/abs/2603.01894) (2026, 267 h, 4 kênh YouTube): không ghi giấy phép.
- [bonelag/ccvoice](https://huggingface.co/datasets/bonelag/ccvoice): CC BY 4.0, nhưng 8 giọng × 17 736 câu, có «giọng trẻ em», không ghi nguồn ⇒ nghi TTS, thuộc phạm vi P5, không dùng.
- Vietnam-Celeb / VoxVietnam, phần người nói chưa dùng: NC và là tập khoá.
- Bud500, viVoice, ViMD, GigaSpeech2, VIVOS, Speech-MASSIVE, MSR-86K: NC / ND / chỉ nghiên cứu.
- LSVSC: nguồn chưa rõ.
- VietSpeech: Apache, nguồn «social resources», ngoài danh sách CC.
- Không có bộ vi nào chứa **sửa lời thật** (d5).

## 4. Ý tưởng (xếp hạng)

### A. Hỗn hợp dữ liệu KHÁC cho thành viên khác nền (thứ 3, hoặc thay dữ liệu học của Zipformer) — **đáng thử, thấp – trung bình**

- **Cơ chế.** Lãi của m01 đến từ việc thành viên mới mắc lỗi khác vft4v: tương quan 0,57, AUC đuôi 0,795 so với 0,743. Hiện mọi thành viên học **cùng** natvi + `p4_hoc_ft3`, nên phần lỗi do dữ liệu (VSS 52 %, 98 người dương) vẫn chung. Học thành viên thứ 3 trên hỗn hợp có:
  - (i) host YouTube CC BY mới: YODAS vi000 lọc + kênh cào thêm, giống miền celeb / vox (phỏng vấn YouTube);
  - (ii) CV / FLEURS cho nguồn lời ghép khác thiết bị;
  - (iii) VSS giảm trọng số xuống ≤ 15 %.
  
  Kỳ vọng là đuôi lệch thêm so với cả vft4v lẫn A1.
- **Bằng chứng.**
  - Ủng hộ gián tiếp: m01 (đổi nền +0,045 ở 3/3 seed); D′ (dữ liệu khác thì đúng ô khác).
  - Phản bằng chứng: không có lần nào dữ liệu khác làm 7a vi tăng bền (§2).
  - **Chưa có** thăm dò nào cho thấy đổi dữ liệu làm tương quan đuôi giảm. Đây là cổng A-0 dưới đây.
- **Khác hướng đã đóng.**
  - k10 thêm âm vào **FT-4v** (cùng nền) và chỉ 60 tệp.
  - E6 / E6b thêm âm vào **verify**.
  - D′ thêm lời đọc vào FT-4v.
  - Ở đây dữ liệu chỉ đổi cho **thành viên khác nền, gộp muộn**, và lấy host **đúng miền ở quy mô** (YODAS chưa từng được học).
- **Cách làm.**
  1. Tải 2–4 shard YODAS vi000 (≈ 2–4 GB, **cần Long duyệt**: «tải lớn»).
  2. Lọc LID vi, từ khoá tôn giáo / trẻ em, TTS.
  3. Gom người nói (B), dedupe tập khoá (C).
  4. Sinh ghép / xoá bằng bộ sinh có sẵn (`e2_sua_thuoc.py`), ≈ 1 500 host, ≈ 300 người giả.
  5. Học `a1.py` hoặc `a2z.py` với `--them`.
  6. OOF 5 fold theo **cụm** người nói.
- **Chi phí.** CPU ≈ 4–6 h (lọc + gom + sinh). GPU: cổng fold 0 ≈ 0,7 GPU-giờ, đủ 5 fold ≈ 3–5 GPU-giờ. RTF +0 nếu **thay** dữ liệu học của một thành viên đang có; +0,02 nếu thêm thành viên thứ 3 (q06 phải còn chỗ).
- **Ước lượng.**
  - Δ 7a vi trên STACK: +0 … +0,02 (trung vị +0,005).
  - Khả năng STACK + A chạm 0,80: ≈ 3–5 %.
  - Chỉ có ý nghĩa nếu q01 / Zipformer đã đưa 7a vi lên ≥ 0,78.
  - 7b: 0.
- **Cổng đặt trước.**
  - **A-0 (fold 0, CPU sau học):**
    - AUC ứng viên vi ≥ bản cùng nền học dữ liệu cũ − 0,005;
    - tương quan đuôi với vft4v VÀ với thành viên cùng nền-dữ-liệu-cũ đều giảm ≥ 0,05;
    - AUC đuôi p ≥ 0,5 ≥ 0,75.
  - **A-1 (5 fold, 2 seed, @ 0,5 %, gộp muộn λ 0,5 cố định):**
    - 7a vi TB ≥ STACK + 0,015 ở **cùng số vu oan (b)** (luật #174), không seed nào tụt;
    - 7b vi / en không đổi;
    - vu oan YODAS2 / datahive / tepdai_dev_vi ≤ nền + 1 tệp;
    - ghi số vu oan (b) từng seed.
- **Rủi ro.**
  - Jump cut thật trong host YouTube thành âm sai nhãn. Giảm bằng cách chỉ lấy host trong một đoạn phụ đề liền.
  - Rò người nói sang bộ chấm.
  - Nhiễu seed (0,011) ngang cỡ lãi kỳ vọng ⇒ cần ≥ 2 seed.

### B. Gom người nói giả bằng embedding (vệ sinh, bắt buộc trước A) — **nên làm, rẻ**

- **Cơ chế.** FOSD / VLSP / YODAS ghi `person` = băm từng tệp, nên `person_fold = crc32 % 5` chia **theo tệp**. Cùng một giọng có thể nằm ở cả học (`p4_hoc_ft3`: vlsp 112, fosd 36; `p4_hoc_am_ngoai`: 700 + 597) lẫn chấm (`p4_that_ngoai_vlsp` / `fosd` 150 + 150). Bằng chứng: FOSD «598 người / 600 tệp» và VLSP «700 / 700», tức mỗi tệp được tính là một người.
- **Tác động hiện tại: nhỏ.** Hai bộ chấm này có 0–2 / 150 vu oan, và ngưỡng vi lấy từ 570 tệp natvi có mã người nói thật. Nhưng với A, rò người nói làm OOF lạc quan đúng ở chỗ cần đo.
- **Cách làm.**
  - Embedding người nói trên CPU: chưa có mô hình trong cache (không có speechbrain / wespeaker). Tạm dùng `xlsr_pooled` hoặc tải ECAPA ≈ 80 MB.
  - Gom agglomerative cos ≥ 0,75, ghi `meta.person = <bộ>:c<cụm>` vào **bộ mới**, không sửa bộ cũ.
  - ≈ 1–2 h CPU cho 3 000 tệp. 0 GPU.
- **Cổng.** Báo tỉ lệ cụm vắt qua học ↔ chấm. Nếu > 5 % thì dựng lại tập chấm FOSD / VLSP theo cụm và chấm lại vft4v (chỉ báo).

### C. Dedupe với tập khoá cho nguồn YouTube làm mờ mã — **bắt buộc nếu dùng YODAS**

Tập khoá v2 khoá ghi âm cào theo `crc32(kênh) % 5 == 0`. YODAS / YODAS2 đã làm mờ mã video và kênh (d1: oEmbed 404), nên không áp được luật kênh. Hai cách:
- P0 chạy dedupe vân âm / embedding giữa host YODAS và bản cào thuộc tập khoá (`data/scrape`, `v6.data.lockbox`);
- hoặc chỉ cào kênh mới qua chuỗi P2, để luật tự áp.

Không tự dùng YODAS khi P0 chưa trả lời câu này.

### D. Dữ liệu cho 7b vi / điều kiện — **thấp**

- 7b: m10 tính trần < 0,65 kể cả khi nới ngân sách ×10. m04 pilot: Δ +4,3 điểm, chìm trong nhiễu seed −14,9 … +1,1. Host tự phát (YODAS) có nhiều khoảng ngắt trong câu hơn lời đọc, nên sinh xoá «trong lặng» tự nhiên hơn. Dù vậy, cơ chế không vượt được trần.
- Kênh app: bộ thật duy nhất là DataHive (8 người, 3,5 h). Chia ra học thì mất bộ chấm app thật. Không đề xuất.

## 5. Cảnh báo: không thêm tệp thật sạch vào bể ngưỡng

Ngưỡng vi (b) = phân vị 0,5 % trên 570 tệp thật không-VSS: được phép ≈ 2,85 tệp vu oan, và 15 tệp đuôi của 10 người giữ ngưỡng (k10, m02). Nếu thêm 1 000 tệp lời đọc sạch (vu oan ≈ 0 / 150, như CV / FOSD / VLSP), mức cho phép tăng lên ≈ 7,85 tệp ⇒ ngưỡng tụt về khoảng tệp thứ 8 của đuôi cũ ⇒ 7a vi «tăng» mà mô hình không đổi.

Đó là **pha loãng thước**, không phải lãi. Chỉ ghi thành câu hỏi cho P0: bể tệp thật nào định nghĩa ngân sách 0,5 %? Không làm, và không ngoại suy con số.

## 6. Rủi ro rò rỉ người nói (tổng hợp)

| điểm rò | hiện trạng | mức | xử lý |
|---|---|---|---|
| FOSD / VLSP `person` theo tệp | học 1 545 tệp ↔ chấm 300 tệp | thấp hiện tại (vu oan ≈ 0), cao nếu làm A | B |
| YODAS: một kênh nhiều video | `person` = video | cao cho OOF của A | B + fold theo cụm |
| YODAS ↔ tập khoá cào | không kiểm được qua mã | **chặn** cho tới khi P0 trả lời | C |
| YouTube CC BY ↔ người nổi tiếng trong celeb / vox (gồm người mới thuộc tập khoá) | chưa kiểm | trung bình | C (embedding so tâm cụm celeb / vox, P0 chạy phần tập khoá) |
| VSS ở fold 0 (65 % cửa sổ vi) | đã biết | lệch fold, không phải rò | giảm trọng số trong A |
| CV vi `client_id` | id thật; E4 đã loại 3 576 câu trùng bộ chấm | thấp | giữ |

## 7. Câu hỏi cho Long / P0

1. **Giấy phép tập học.** Host dương vi hiện tại 100 % là NC hoặc kênh giữ theo quyết định nhóm trưởng. Brief n1111 §4.6 (CC BY / BY-SA / CC0) và DU_LIEU §6.6 (NC nội bộ được) mâu thuẫn. Mô hình nộp học trên NC có được không?
2. Duyệt tải 2–4 shard YODAS vi000 (2–4 GB) cho A, và giao P0 dedupe tập khoá (C).
3. Bể tệp thật nào định nghĩa ngân sách 0,5 % (§5)? Có được thêm nguồn thật không?
4. Giấy phép gốc VLSP2020 VinAI: mirror ghi CC BY 4.0, cần xác nhận.

## 8. Kết luận

- Dữ liệu vi mới **không** phải đường tới 0,80 (7a) hay 0,65 (7b). Đường học có sẵn cho Δ ≈ 0 ± 0,035, 0/8 qua cổng, trong khi đổi nền cho +0,045.
- **A:** đáng thử, nhưng chỉ như bước bổ sung cho q01 / Zipformer, sau khi làm B + C. Khả năng ≤ 5 %, ≈ 3–5 GPU-giờ.
- **B, C:** nên làm (CPU, rẻ) trước mọi dữ liệu mới.
- **D:** thấp.

Nguồn tra cứu: d1–d5 (`lanes/P4/nghien_cuu_0711/du_lieu_ngoai/`); [YODAS](https://huggingface.co/datasets/espnet/yodas); [YODAS2](https://huggingface.co/datasets/espnet/yodas2); [FLEURS](https://huggingface.co/datasets/google/fleurs); [CV vi v17 (MFA)](https://mfa-models.readthedocs.io/en/latest/corpus/Vietnamese/Common%20Voice%20Vietnamese%20v17_0.html); [cv-dataset](https://github.com/common-voice/cv-dataset); [VietSuperSpeech](https://arxiv.org/abs/2603.01894); [bonelag/ccvoice](https://huggingface.co/datasets/bonelag/ccvoice).

## 9. Đã xếp job CPU cho bước B (+ C phần không cần tập khoá) — 11/11 ≈ 23:15

- Mã: `experts/P4/n1111/q09_dulieu_vi/nguoinoi.py`.
  - Embedding: ECAPA `speechbrain/spkrec-ecapa-voxceleb` (Apache-2.0), CPU 1 luồng, cắt ≤ 8 s.
  - speechbrain cài `--no-deps` vào scratchpad `q09_dulieu_vi/pylib`; không đụng `.venv`.
- Job:
  - `00_q09_nguoinoi_emb_{a,b}`: natvi, ≤ 6 tệp mỗi id, 738 tệp.
  - `00_q09_nguoinoi_emb_g0…g4`: ngoài, 2 229 tệp, gồm am_ngoai, that_ngoai vlsp / fosd / cvvi / yodas2 và host tệp dài.
  - `00_q09_nguoinoi_phantich`: chờ đủ 7 tệp npz.
- Hiệu chuẩn:
  - ngưỡng cos lấy từ cặp khác `client_id` của CV vi (cvvi học ↔ chấm vốn đã tách người, nên làm đối chứng);
  - ngưỡng τN / τC đã hiệu chỉnh so sánh bội: kỳ vọng ≤ 1 % trùng giả mỗi tệp. Đã kiểm trên embedding giả: tỉ lệ trùng giả ra 1 %.
- Tác động 7a: `Ctx9` trong bộ nhớ trên 6 tag (vft4v ×3, m01 ×3). Bản thử tái lập đúng 0,706 cho vft4v @ 0,5 % (b), mất 47 s / tag.
- Ra `experts/P4/dem/N1111_Q09_NGUOINOI.md` và `_co.json`, rồi tự ghi CONTEXT.
- Đã kiểm, **không rò**: 11 người natvi có trong `p4_hoc_ft3` (10 celeb + vox:id00099) đều theo fold, vì `ft3.py` chỉ cho vào tập học khi fold ≠ F.
- Lỗi nhỏ thấy được: `p4_that_ngoai_cvvi` có 2 tệp mang `person = "cvvi:common_voice_vi_"`, tức tách mã người nói sai.
