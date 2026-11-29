# BAO `sua_tay_mp` — mô phỏng sửa tay (15/11/2026)

> Tên đúng của cách thay thế: **«mô phỏng sửa tay — Claude, không phải người ngoài nhóm»**.
> Bộ này **không** đáp ứng A1 / T4.7 (≥ 150 ca do người ngoài nhóm sửa). Ô A1 vẫn là **THIẾU 150 ca người thật**. Bộ này chỉ là chỗ đứng tạm, gần nhất có thể khi không có người.

## Tóm tắt
- **Bộ mới:** `data_labels/v6/p4_suatay_mp`.
  - 192 tệp: 64 thay, 64 chèn, 64 xoá; mỗi ngôn ngữ vi / en 96 tệp.
  - 334 chỗ sửa, 6,77 giờ âm thanh.
  - Do 8 persona làm. Có cả tệp ngắn, vừa, dài; 36 tệp ≥ 5 phút có chỗ sửa sau phút thứ 5.
- **Kiểm:**
  - `kiem_bo --moi` ĐẠT;
  - `lockbox check` ok;
  - kiểm sửa bằng mã 192 / 192 đạt.
- **Rò rỉ:**
  - không có tệp nào của `p4_suatay_claude` / `p4_suatay_mophong` lọt vào tập học;
  - **có rò rỉ ở bước chọn:**
    - `p4_suatay_mophong` đã được dùng làm proxy / dev cho cổng chọn trong 3 thí nghiệm;
    - `p4_suatay_claude` đã được dùng làm nguồn thống kê để thiết kế một tập học (`p4_hoc_r4`);
  - không thí nghiệm nào trong số đó được ship (§1).

## 1. Hai bộ sửa tay cũ: mô phỏng gì, và có lọt vào học / chọn không

### 1.1 Mô phỏng gì
| bộ | mã | quy trình | công cụ / thói quen mô phỏng | phạm vi |
|---|---|---|---|---|
| `p4_suatay_claude` (153) | `experts/P4/claude_sua_tay.py` | Claude viết `ke_hoach.json` (chọn chỗ sửa theo nghĩa, trên lời ASR VietASR Zipformer / whisper-small), rồi mã cắt / dán và xuất nhãn Audacity | một kiểu người dùng Audacity: cắt ở đáy RMS 10 ms trước từ; xoá = Delete; thay = Delete + Paste; chèn = Paste; tuỳ chọn fade 10 ms hai mép; xuất WAV 16 k | natvi / naten `nguyen_ban`, không VSS, 4–20 s, 1 chỗ sửa mỗi tệp; vi 26 / 21 / 26, en 26 / 27 / 27; 126 người |
| `p4_suatay_mophong` (428) | `experts/P4/mo_phong_tay.py --kieu tay` | **ngẫu nhiên**: hai biên VAD bất kỳ (webrtcvad), không theo nghĩa | Audacity: fade 10–50 ms, lệch mức ±2 dB, donor là tệp khác cùng người; xuất WAV 16 k | natvi / naten `nguyen_ban`, không VSS, tệp ngắn; lệch về ghép (thay 191, chèn 188, xoá 49); vi xoá chỉ 13 |

- Không bộ nào có `meta.giu_kin`.
- `p4_suatay_claude` vẫn **chưa có thẻ bộ README**.
- Tôi **không sửa** hai manifest này. Lý do: brief cấm sửa cái cũ, và đang có job HN chạy, có thể đọc các manifest đó. Việc thêm `giu_kin = true` theo quyết định A5 cần agent chính làm, khi không có job nào đọc chúng.

### 1.2 Học: KHÔNG lọt
- **Tập học P4 lấy từ:**
  - `items_nat()`: natvi / naten / amilong;
  - `FT3_THEM`: `p4_hoc_ft3`, `p4_hoc_r4`;
  - `--them-hoc`: `p4_catlang_A`, `p4_hoc_kenh`, `p4_hoc_khop`, `p4_hoc_am_ngoai`, `p4_hn_vi`.
  - Các giá trị này gom từ mọi `.sh` / `.job` / `.py` trong `experts/`.
- **Quét mọi `p4_hoc_*`, `p4_catlang_A`, `p4_hn_vi`:**
  - 0 bản ghi trùng id / wav với hai bộ;
  - 0 bản ghi mang `source_edit` của hai bộ;
  - 0 `donor_file` trỏ vào chúng.
- **Có chung bản gốc:**
  - Nhiều tập học sửa lại **cùng tệp gốc** natvi / naten mà hai bộ đã dùng. Ví dụ `p4_hoc_khop` có 428 / 428 host của mophong và 132 / 153 host của claude; `p4_hoc_giongnguoi` và `p4_hoc_xoakhop` cũng tương tự.
  - Đã kiểm: mọi bản ghi chung host có **cùng fold** `person_fold` (0 lệch trên 8 bộ). Vì vậy mô hình fold k, khi chấm hai bộ này theo OOF, không học tệp gốc đó.
  - Rò rỉ **chỉ xảy ra** nếu ai đó chấm hai bộ bằng một mô hình học trên cả 5 fold.
- **Bản ứng viên nộp `H6I8_DAYDU`:** mã `n1113`, `h6i8_v1`, `cuoi` không nhắc tới hai bộ (đã grep).

### 1.3 Chọn biến thể / thiết kế: CÓ rò rỉ (đều không ship)
| ở đâu | dùng thế nào | kết quả |
|---|---|---|
| `experts/P4/n1011/k09_suatay/dau_cat.py` (10/11), `BO_DEV = ("p4_catlang_A", "p4_suatay_mophong")` | cổng proxy **chọn s trên dev** gồm `p4_suatay_mophong` | TRƯỢT mọi s; không ghép (`dem/N1011_K09_SUATAY.md`) |
| `experts/P4/n1112/r4_suatay/run_nen_mophong.sh`, `run_hoc.sh` (12/11) | ghi rõ «proxy p4_suatay_mophong **(được chọn)**»; chồng A1-r4 trên mophong | A1-r4 bại bước 0 (+1,6 so với cổng +2,5) (`dem/N1112_R4_SUATAY.md`) |
| `experts/P4/n1112/h4_v5a/cong0.py` (13/11) | cổng bước 0 của H4 v5a / v5b có mục «proxy sửa tay p4_suatay_mophong fold 0» | v5a / v5b bại cổng (CONTEXT #261) |
| `experts/P4/n1112/r4_suatay/mo_ta.py`, rồi `sinh.py`, rồi **tập học `p4_hoc_r4`** | thống kê mô tả trên `p4_suatay_claude` và `p4_suatay_mophong` (độ dài đoạn dán, số từ, fade, mức tại mối nối…) dùng để **đặt tham số bộ sinh tập học** («đặc điểm chọn theo thống kê mô tả của bộ sửa tay», thẻ `p4_hoc_r4`). Đã loại host / donor của hai bộ (0 trùng, đã kiểm lại) | `p4_hoc_r4` vào học ở `run_ft4v5a_fold.sh` (FT-4v v5a); v5a bại cổng, không ship |

- **Kết luận:**
  - `p4_suatay_mophong` **không còn sạch** như một bộ chỉ báo. Nó đã được nhìn khi chọn ở ba nơi, nên từ nay phải tính là «dev đã nhìn».
  - `p4_suatay_claude` không được dùng trực tiếp để chọn. Có một lần rò rỉ ở mức **thiết kế phân bố**: nó định hình `p4_hoc_r4`. Mọi biến thể học trên `p4_hoc_r4` không được báo trên `p4_suatay_claude` như số độc lập.
  - Trên bản ship hiện tại, chưa thấy ảnh hưởng.
- **Không chứng minh được:** hàng chục `run_*_fold.sh` / `*_cham.sh` chấm cả hai bộ (chỉ báo) và sinh `dem/MOPHONG_*.md` cho mọi biến thể. Chỉ đọc mã thì không loại trừ được việc người hoặc agent đã nhìn các bảng đó khi chọn biến thể. Riêng `lo_chu_v.py` ghi «cấu hình đã khoá trước khi xem» cho `p4_suatay_claude`.
- Không sửa mã học nào (đúng yêu cầu).
- **Thú nhận một lỗi nhỏ của tôi:** lúc đầu tôi lỡ chạy `ls` một thư mục `data_labels/v6/p4_suatay_mophong/_quarantine/`, chỉ ra tên tệp. Tôi không mở, không đọc tệp nào trong đó.

## 2. Bộ mới `p4_suatay_mp`
Mã: `experts/P4/thay_nguoi/sua_tay_mp/sinh.py` (selftest ĐẠT). Thẻ bộ: `data_labels/v6/p4_suatay_mp/README.md`. Đếm: `dem.md`. Danh sách cho «nghe máy»: `nghe_may.tsv` (24 tệp).
Chạy CPU một luồng (`taskset 33-39`, `nice 10`, ffmpeg `-threads 1`), khoảng 10 phút; 745 MB. Không dùng GPU.

### 2.1 Persona
| k | «người sửa» | thói quen chính |
|---|---|---|
| 1 | Audacity, người mới | cắt cứng, lẹm 20–60 ms vào âm tiết; WAV 16 k; không xử lý gì thêm |
| 2 | Audacity, cẩn thận | đáy năng lượng, bắt điểm qua 0, fade 5–15 ms, chỉnh mức bằng tai; dự án 44,1 k; Normalize −1 dBFS |
| 3 | Audition, kỹ | crossfade đẳng công suất 20–50 ms có tay nắm, khớp RMS; room tone khi xoá; Match Loudness; dự án 48 k; MP3 192k |
| 4 | Reaper | auto-crossfade tuyến tính 10 ms, bắt điểm qua 0; WAV 24 bit 48 k |
| 5 | ứng dụng điện thoại | chạm màn hình lệch mốc (σ 35 ms), cắt cứng; 44,1 k; AAC 64k |
| 6 | Audacity + khử ồn | fade 10–30 ms; **Noise Reduction cả tệp** (dòng 02); Normalize |
| 7 | Audition + tin nhắn thoại | crossfade 30–60 ms, khớp RMS, room tone; afftdn với p = 0,5 (dòng 02); Opus 32k |
| 8 | Ocenaudio, người mới | mốc ASR thô, chỉ fade-out một phía, mức lệch ±3 dB; 22,05 k; MP3 64k |

- **Chọn chỗ sửa theo nghĩa** từ mốc từ ASR:
  - từ phủ định / mức độ / số;
  - cụm 2–4 từ;
  - cả câu giữa hai khoảng lặng;
  - đoạn dán ưu tiên cùng loại nghĩa.
- **Đếm theo mục đích sửa** (334 chỗ):
  - cụm từ 88; cả câu 67; chèn cụm 60; chèn câu 24;
  - mức độ / thì 29; chèn từ đổi nghĩa 28;
  - con số 22; từ nội dung 9; phủ định 7.
- **Mức che giấu:** vụng 71, vừa 48, kỹ 73.
- **Nguồn đoạn dán** (223 đoạn):
  - cùng bản ghi 130;
  - cùng bản ghi, ngoài khúc 73;
  - bản ghi khác của cùng người 20.
- **Room tone:** 28 chỗ xoá.

### 2.2 Đếm theo ô (tệp / người nói)
| ngôn ngữ | thao tác | tổng | 4–16 s | 16–64 s | 1–10 phút | trong đó ≥ 5 phút | có chỗ sửa sau 5 phút | có dòng 02 khử ồn |
|---|---|---|---|---|---|---|---|---|
| vi | ghep_thay | 32 / 20 | 10 / 10 | 10 / 10 | 12 / 12 | 6 / 6 | 6 / 6 | 5 / 4 |
| vi | ghep_chen | 32 / 23 | 10 / 10 | 10 / 10 | 12 / 12 | 6 / 6 | 6 / 6 | 6 / 5 |
| vi | xoa_loi | 32 / 25 | 10 / 10 | 10 / 10 | 12 / 12 | 6 / 6 | 6 / 6 | 5 / 5 |
| en | ghep_thay | 32 / 32 | 10 / 10 | 10 / 10 | 12 / 12 | 6 / 6 | 6 / 6 | 5 / 5 |
| en | ghep_chen | 32 / 31 | 10 / 10 | 10 / 10 | 12 / 12 | 6 / 6 | 6 / 6 | 6 / 6 |
| en | xoa_loi | 32 / 31 | 10 / 10 | 10 / 10 | 12 / 12 | 6 / 6 | 6 / 6 | 6 / 6 |

- **Mọi ô thao tác × ngôn ngữ × nhóm độ dài ĐẠT** (≥ 10 tệp, ≥ 5 người). Mỗi ô có đủ 8 persona; mỗi persona có 3–5 tệp trong mỗi ô thao tác × ngôn ngữ.
- **Dưới mức ô nếu tách thành ô riêng:**
  - nhóm «≥ 5 phút»: 6 tệp mỗi thao tác × ngôn ngữ;
  - «có dòng 02»: 5–6 tệp.
  - Hai nhóm này chỉ để có mặt (§1.3); muốn đủ ô thì nâng `SO_O["dai"]` lên.
- **Phân bố độ dài:**
  - chỗ xoá: 0,10–4,83 s (trung vị 0,64);
  - đoạn dán: 0,11–4,92 s (trung vị 0,85).
- **Giấy phép:** CC 173, không CC theo ngoại lệ P0 13/11 19.
- **Bỏ:** 1 host (vi chèn dài `yt_gcWGuqjGtZw_l00`), vì không tìm được đoạn dán hợp lệ. Đã thay bằng host khác, ô vẫn đủ.

### 2.3 Kiểm
- **`kiem_bo --moi`:** ĐẠT (192 bản ghi). **`lockbox check`:** `ok: true`.
- **Kiểm sửa bằng mã** (`meta.kiem_sua`):
  - phần ngoài chỗ sửa: tương quan với bản gốc min 0,981, trung vị 0,9998; persona 1 trùng từng mẫu;
  - đoạn dán khớp nguồn tại `donor_s`: ≥ 0,8 trên mọi tệp;
  - trễ codec đo được: 0 mẫu trên 192 / 192 tệp;
  - kết quả: 192 / 192 đạt.
- **Ràng buộc** (độ dài nhóm, mép 0,3 s, đoạn dán 0,1–5 s, tổng ≤ 50 %, không xoá dưới 0,1 s): 0 vi phạm.
- **Dòng 02:** 33 dòng; 20 dòng `strength_ok` (sàn tương đối giảm ≥ 3 dB).
  - Noise Reduction kiểu Audacity: 19 / 24.
  - afftdn: 1 / 9.
  - Với bản gốc sạch, khử ồn hầu như không đổi gì. Khi báo, dòng 02 có `strength_ok = false` nên tách riêng.
- **Nghe tay:** không có.

## 3. Bộ này chỉ báo
Mọi bản ghi có `giu_kin = true`, `chi_bao = true`, `source_edit = "mo_phong_tay"`, `nguoi_sua = "claude_persona_<k>"`, `ghi_chu_nguon_sua = «mô phỏng sửa tay — Claude, không phải người ngoài nhóm»`.

**Đề nghị:**
1. **Không** đưa `p4_suatay_mp` vào bất kỳ `BO_DEV`, cổng proxy, `FT3_THEM` hay `--them-hoc` nào.
2. Chấm bằng OOF theo `person_fold`, mỗi biến thể đã chốt chấm một lần. Lý do: host trùng với dev `p4_cao_*` (xem §4).
3. Đừng dùng mã `mo_ta.py`-kiểu để rút thống kê từ bộ này.

`kiem_bo.dung_de_hoc` không đọc `giu_kin` / `chi_bao`. Chặn được hay không là do kỷ luật danh sách bộ, không có chốt bằng mã.

## 4. Khác người ngoài nhóm thật ở đâu (hạn chế)
1. **Không có người, không có phần mềm thật.**
   - Thao tác của Audacity / Audition / Reaper / Ocenaudio / ứng dụng điện thoại được viết lại bằng numpy + ffmpeg. Không chạy chính các chương trình đó.
   - Khác thật gồm: đường cong crossfade, bộ đổi tần số, bộ mã MP3 / AAC riêng của từng app, thuật toán Noise Reduction (bản này là cổng phổ xấp xỉ), Match Loudness (xấp xỉ bằng RMS, không phải LUFS).
2. **8 persona là 8 bộ tham số do một tác giả (Claude) viết.**
   - Không có sự khác nhau thật giữa người: thói quen không nhất quán, làm đi làm lại, undo, sửa đè hai lần, nghe lại rồi chỉnh.
   - Mức «≥ 5 người mỗi ô» đạt theo **người nói**. Còn «người sửa» chỉ là persona, không độc lập.
3. **Chọn chỗ theo luật trên lời ASR**, không phải hiểu câu.
   - ASR tiếng Việt (wav2vec2 250h) sai nhiều, nên `loi_cu` / `loi_moi` có thể sai chữ.
   - Câu sau khi sửa **chưa được kiểm là có nghĩa, đúng ngữ pháp**. Người thật bắt buộc làm việc này (HUONG_DAN_SUA_TAY §2).
4. **Nhãn quá sạch.**
   - Mốc lấy từ mã, chính xác tới mẫu. Người thật xuất nhãn Audacity có sai số tay và có thể đặt nhầm. Số đo định vị trên bộ này sẽ lạc quan hơn đời thật.
5. **Nguồn hẹp.**
   - Chỉ có lời cào: YouTube vi; FOSDEM / CCC / YouTube en. Hầu hết một người nói, một kênh.
   - Không có: tệp hai kênh, hội thoại 2–4 người, điện thoại / tin nhắn thoại thật, vang / ồn ghép sau khi sửa (ngoài codec xuất của persona), ghép khác thiết bị.
   - Tệp ngắn / vừa là khúc cắt của bản ghi dài, không phải natvi / naten. Vì vậy miền khác `p4_suatay_claude`.
6. **Công cụ «giữ kín» chỉ là khai báo.**
   - Nhiều nguyên tố đã có trong tập học: fade 10–50 ms (`mo_phong_tay`), nối khớp kiểu sox splice, khớp RMS, codec / kênh ứng dụng, «sửa rồi NS + AGC» của `p4_hoc_ft3`.
   - Phần **mới** so với tập học: cắt lẹm âm tiết, bắt điểm qua 0, crossfade đẳng công suất có tay nắm, room tone, sửa ở tần số dự án 22,05 / 44,1 / 48 k rồi xuất, MP3 192k / AAC / Opus ngay sau khi sửa, Normalize / Match Loudness cả tệp, Noise Reduction kiểu Audacity sau khi sửa.
7. **Host trùng với dev.**
   - Mọi host đều là bản gốc của `p4_cao_vi_dai` / `p4_cao_en_dai`. Hai bộ này là dev (học / chọn ngưỡng theo OOF người nói).
   - OOF theo `person_fold` thì sạch. Mô hình học trên đủ 5 fold thì không.
8. **Khử ồn yếu trên bản gốc sạch:** 13 / 33 dòng 02 không đạt `strength_ok`.
9. **Không nghe tay.** Danh sách 24 tệp cho agent `nghe_may` ở `data_labels/v6/p4_suatay_mp/nghe_may.tsv`.

## 5. Việc còn lại (không phải của agent này)
- **A1 thật:** vẫn cần người ngoài nhóm. Gói `VoiceAudit_dl/goi_sua_tay/` có 8 người × 20 tệp ngắn, nhưng chưa có phần tệp dài. Có thể dùng các host dài của bộ này làm phần tệp dài cho gói.
- **Agent chính:**
  - thêm `giu_kin = true` cho `p4_suatay_claude` (và `p4_suatay_mophong` nếu muốn), khi không có job nào đọc chúng;
  - viết thẻ README cho `p4_suatay_claude`;
  - ghi nhận `p4_suatay_mophong` là «dev đã nhìn».
