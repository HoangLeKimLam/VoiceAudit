# P4 gửi P0: các câu cần P0 quyết (12/11/2026)

**Người gửi:** P4 (Long, Claude soạn).
**Số liệu:** mọi số là OOF trên dev, đo ở ngân sách 0,5 %/kênh. Điểm chính thức chỉ chấm một lần trên tập khoá.

**Tài liệu kèm:**
- `lanes/DE_XUAT/1111_P4_ft4v-12-tang.md` — đề xuất FT-4v 12 tầng (mục A).
- `lanes/DE_XUAT/1211_P4_ro-nguoi-noi-natvi.md` — rò người nói trong natvi (mục B).
- Các tệp số liệu đi kèm từng câu được ghi ngay trong câu đó (kể cả `experts/P4/dem/N1112_FT4V_TATCA.md` và `experts/P4/dem/FT4V6.md` cho A2).

Tóm tắt: mục A và B cần P0 quyết. Mục C chủ yếu để báo; riêng C2 (giấy phép dữ liệu) cần P0 xác nhận.

---

## A. FT-4v và FT-2

**Bối cảnh.** Bản tốt nhất của P4 dùng **FT-4v**: XLS-R tinh chỉnh LoRA r16 trên **đủ 12 tầng (0–11)**, học bằng chính mã `v6/boundary/ft.py` của P0, cho ra đủ 6 cột như FT-2. FT-2 hiện tại chỉ có LoRA trên 6 tầng (6–11).

Trên FT-4v, P4 đạt:
- 7a ghép vi 0,803 / 0,799 / 0,793, trung bình 0,798 (ngưỡng 0,80);
- Req 10 ghép en 0,813 / 0,800 / 0,784, trung bình 0,799 (ngưỡng 0,78).

Nguồn: `experts/P4/dem/N1111_CHONG_DAYDU.md`. Nếu dùng FT-2, cả hai chỉ tiêu trên đều không đạt.

### A1. Sửa lỗi dựng đầu FT trong sản phẩm
Sản phẩm hiện dựng sai FT-4v:
- `pipeline.py:192` luôn chép `encoder.layers[6:12]`;
- `fthead.py:50` lấy `layers_fp32[first − (N_LAYERS − len)]`.

Hệ quả: nạp FT-4v vào thì LoRA của tầng 0–5 bị gắn sang tầng 6–11. Đo được, tương quan giữa điểm sản phẩm và OOF chỉ −0,15…0,09; dựng đúng 12 tầng thì 0,88–1,00. Nguồn: `lanes/P4/nghien_cuu_1111b/q06_rtf.md`.

→ **P0 có đồng ý sửa `pipeline.py` / `fthead.py` để dựng đầu FT theo đúng chỉ số tầng có trong checkpoint, thay vì cố định 6 tầng không?** Không sửa thì mọi số của P4 không chuyển được vào sản phẩm.

### A2. Chọn cách chạy FT-4v

| | (a) FT-4v **thay** FT-2 cho cả hệ thống | (b) **Giữ** FT-2, chạy thêm FT-4v riêng cho P4 |
|---|---|---|
| RTF lane P4 (trần 0,06), **đo thật 4 nhân** 12/11 | 1 seed thành viên **0,048** ✅; 2 seed 0,061; 3 seed 0,073 | 1 seed **0,074 ❌ vượt trần ngay cả bản không bagging**; 2 seed 0,087; 3 seed 0,100 |
| Lane khác | Đầu vào `fuse1` thay đổi | Không ảnh hưởng |

Ở phương án (a), trên GitHub chung chỉ P3 có code mới: `p3_v2`, commit 06/11. `p3_v2` xếp chồng LightGBM lên cả 6 cột `fuse1`, nên **P3 phải học lại `p3_v2`**.

**Đã đo:** cho FT-4v thay FT-2 ở **mọi cột** của `fuse1`, so với bản chỉ thay hai cột của P4, ở ngân sách 0,5 %/kênh. Nguồn: `experts/P4/dem/N1112_FT4V_TATCA.md`. Cột của P3 là cột thô, chưa qua `p3_v2`.

| Chỉ số | Chỉ thay cột P4 | FT-4v thay mọi cột |
|---|---|---|
| Req 1, vi / en | 0,513 / 0,654 | **0,540 / 0,670** |
| Req 2, vi / en | 0,435 / 0,598 | **0,468 / 0,617** |
| Req 4 vi | 7,5 % | **6,9 %** |
| P3 đổi giọng vùng vi (`giong_cuc_bo`) / mức kỹ | 36 % / 31 % | **57 % / 55 %** |
| P3 khử ồn vùng en (`nen_cuc_bo`) | 22 % | **41 %** |
| Vu oan kênh `02_giong_cuc_bo`, vi / en | 0,2 % / 0,2 % | **1,3 %** / 0,6 % ⚠ vượt ngân sách 0,5 % |
| Vu oan kênh `02_nen_cuc_bo`, vi / en | 2,1 % / 1,1 % | 0,4 % / 0,6 % |

Ngoài ra, FT-4v rút còn 6 tầng (để có chi phí ngang FT-2, giúp phương án (b) rẻ hơn) cho 7a vi chỉ 0,560, so với 0,698 của bản 12 tầng (@ 0,4 %). Vậy không có cách làm (b) rẻ hơn. Nguồn: `experts/P4/dem/FT4V6.md`.

→ **P0 chọn (a) hay (b)? Nếu chọn (a), P0 có điều phối để P3 học lại `p3_v2` trên `fuse1` mới, và đặt lại ngưỡng kênh `02_giong_cuc_bo` vi (vu oan 1,3 %) không?**

Đề xuất của P4: chọn **(a)**. Phương án này có lợi cho cả P3 lẫn Req 1 / 2 / 4 của toàn hệ thống, không chỉ cho P4.

### A3. Độ chính xác số khi chạy sản phẩm
OOF của P4 tính ở fp16 / fp32. P4 đã đo chồng đầy đủ (ZW + X0 + W + X) ở **int8** trên cả 3 seed (whisper giữ fp32). Bản dựng lại trên nền fp trùng từng bit với bản gốc, nên số chênh dưới đây chỉ do int8.

| chỉ tiêu (P0) | fp, TB 3 seed | int8, TB 3 seed | theo seed (fp → int8) |
|---|---|---|---|
| 7a vi ≥ 0,80 | 0,798 | **0,788** | 0,803 → 0,799 · 0,799 → 0,786 · 0,793 → 0,780 |
| Req 10 ghép en ≥ 0,78 | 0,799 | 0,792 | 0,813 → 0,799 · 0,800 → 0,789 · 0,784 → 0,789 |
| Req 10 ghép vi | — | −0,007 … −0,017 | |
| vu oan 03 (b), tổng | 26 | 26 | vu oan en (ngoài cổng) 28 → 33 |

- Req 10 en vẫn ≥ 0,78 ở cả 3 seed, nhưng biên chỉ còn 0,009–0,019.
- **7a vi mất khoảng 0,01**, nên càng xa mốc 0,80 (ở fp đã sát mốc). Phần mất nằm ở vi; chưa tách được do nền int8 hay do các thành viên học trên nền fp bị lệch.
- Nguồn: `experts/P4/dem/N1111_Q06_I8_DAY.md` (3 seed), `experts/P4/dem/N1111_Q06_INT8.md` (seed 0, cổng G1 / G2).

→ **Bản chấm chính thức trên tập khoá chạy ở int8 hay fp32? P4 có được báo số OOF ở đúng độ chính xác đó không?**

Số RTF ở trên là TB trên mọi tệp vi gốc không VSS của dev (thước (b)), CPU 4 nhân thật, cổng thành viên p ≥ 0,1. Nguồn: `experts/P4/dem/N1112_RTF_BAG2.md`. Ước lượng cũ (0,030 / 0,054–0,058) thấp hơn thực tế ×1,2–1,3, vì «chia 4 nhân» là lý tưởng và chưa tính cột xoá X0 cùng nhánh whisper cho en.

### A6. RTF tính trên quần thể nào
RTF của phần thành viên phụ thuộc số ứng viên trong tệp. Tệp đã sửa có nhiều ứng viên hơn tệp thật, nên kết quả đổi theo quần thể (phương án (a), 4 nhân thật):

| quần thể | 1 seed | 2 seed | 3 seed |
|---|---|---|---|
| mọi tệp vi dev (thật + sửa) | 0,048 | 0,061 | 0,073 |
| chỉ tệp vi thật | 0,038 | 0,041 | 0,045 |
| p90 theo tệp, mọi tệp vi | 0,083 | 0,127 | 0,172 |

Bản 3 seed có cổng thành viên (C2 trong `experts/P4/dem/N1112_Q14_RTF_CONG.md`) **qua mọi cổng chất lượng**: 7a vi 0,798 → **0,802**, 2/3 seed ≥ 0,80 (tức 7a vi ĐẠT), vu oan, 7b, Req 10 không tụt. Nó chỉ trượt RTF: 0,073 trên mọi tệp dev, nhưng **0,045** nếu chỉ tính tệp thật.
P4 đã thử các cách giữ RTF mà không mất lãi, đều không qua: chưng cất về 1 seed, đặt cổng cho nhánh en và cột xoá, chỉ lấy trung bình 3 seed cho whisper. Vì vậy **7a vi ĐẠT hay không phụ thuộc trực tiếp vào câu trả lời này.**

→ **Trần RTF 0,06 tính trên quần thể nào (tệp thật, hay phân phối như tập chấm) và theo thống kê nào (TB hay p90)? Máy chuẩn để đo là máy nào?**

### A4. Phân vị ngưỡng lệch một bậc
`v6/boundary/fusion.py:224` và `v6/boundary/detect.py:216` dùng `np.quantile(vals, 1 − fpr)`. Ở fpr 0,5 %, vu oan kỳ vọng thực tế là 0,62–0,72 %/kênh, cao hơn ngân sách 0,5 %.

→ **P0 có giữ nguyên cách tính này cho bản chấm chính thức không?** Câu trả lời ảnh hưởng ngân sách vu oan của mọi lane.

### A5. Các câu cũ còn chờ (từ `1111_P4_ft4v-12-tang.md` §3)
- **Mẫu số Req 10:** có bỏ các tệp mà «Điều kiện chấm» chuyển sang nhãn 04 không?
- **VoLTE:** tính theo chặng có bitrate thấp nhất (AMR-WB 12,65 kbps, khi đó chỉ báo riêng) hay theo tệp cuối (AAC 64 kbps)?
- **`cap_rows`:** có gộp dòng xoá với dòng ghép cùng `level2` không?

---

## B. natvi / naten: người nói trùng giữa các fold

**Bối cảnh.** P4 kiểm natvi bằng ECAPA (speechbrain `spkrec-ecapa-voxceleb`, Apache-2.0), ngưỡng hiệu chuẩn trên Common Voice vi ở FAR 0,1 %. Kết quả: có 6 cặp mã người khác nhau nhưng cùng một giọng; 5 cặp trong số đó nằm ở hai fold khác nhau. Nguồn: `experts/P4/dem/N1111_Q09_NGUOINOI.md`.

| trung vị cos | id 1 | id 2 | fold |
|---|---|---|---|
| 0,636 | vox:id00036 | vox:id00100 | 3 / 2 ⚠ |
| 0,606 | celeb:id00882 | celeb:id00888 | 4 / 3 ⚠ |
| 0,600 | celeb:id00926 | celeb:id00938 | 4 / 0 ⚠ |
| 0,590 | vsasv:id00408 | vsasv:id01138 | 0 / 3 ⚠ |
| 0,587 | celeb:id00911 | vox:id00040 | 3 / 2 ⚠ |
| 0,585 | celeb:id00926 | vox:id00085 | 4 / 4 |

Ảnh hưởng:
- Bỏ 10 mã bị gắn cờ (173 tệp sửa, 27 tệp thật) thì 7a vi giảm 0,008–0,012. Số dev của **mọi lane dùng natvi** đang lạc quan khoảng 0,01.
- P4 không tự sửa hết được: điểm của P4 trộn với TCN và FT-2 của P0, mà hai thứ này cũng chia theo fold cũ.
- Điểm chính thức trên tập khoá không bị ảnh hưởng, trừ trường hợp ở B4.

### B1. Nghe kiểm 6 cặp
ECAPA có thể lẫn cặp nhầm. P4 không tự nghe âm thanh để kết luận.

→ **P0, hoặc người do P0 chỉ định, có thể nghe kiểm 6 cặp không?** Mất khoảng 15 phút. P4 sẽ gửi danh sách tệp mẫu.

### B2. Cách sửa
Cơ chế folds_v2 của P0 (`v6/data/groups.py`) đã gom nhóm bằng union-find qua liên kết donor, và được viết cho «lần học lại sau». P4 có thể soạn sẵn ba thứ để P0 duyệt: bảng các cặp «cùng giọng», bản vá thêm loại liên kết này, và kết quả chạy thử trên bản sao.

Hai lưu ý:
- Theo luật hiện tại của `groups.py`, hai nhóm đã ghim ở hai fold khác nhau thì **không gộp**; dòng nối giữa chúng bị **loại khỏi CV** (`cv_excluded`). Muốn gộp thật phải chạy `--reset`, khi đó mọi fold đổi.
- `.tmp_v6/cache/folds_v2_groups.json` đang được `v6/data/lockbox.py`, `v6/data/expand_hosts.py` và `v6/common.py` (`fold_of_group`) đọc. Vì vậy P4 không tự sửa.

→ **P0 có đồng ý đưa liên kết «cùng giọng» vào folds_v2 không? Với các cặp đã ghim ở hai fold khác nhau, P0 muốn loại khỏi CV hay chạy `--reset`? P0 định chuyển sang folds_v2 (mọi lane học lại) khi nào?**

P4 đề xuất làm cùng đợt chuyển folds_v2. Nếu P4 tự học lại riêng thì tốn khoảng 25–28 GPU-giờ mà vẫn không hết rò.

### B3. Trong lúc chờ
→ **P4 có nên báo kèm một dòng «đã loại 10 mã bị gắn cờ» trong mọi bảng chấm, hay giữ nguyên số như hiện nay? `ghep_thu` có nên thêm một danh sách loại chung để mọi lane báo cùng thước không?**

### B4. naten và tập khoá
- **naten** (VoxPopuli, EdAcc, AMI) chưa được kiểm. P4 có thể kiểm bằng CPU.
- **Tập khoá:** celeb và vox có cùng một người nổi tiếng dưới hai mã khác nhau. Vì vậy một «người mới» trong tập khoá có thể là người đã có trong natvi hoặc YODAS. P4 không được đụng bản ghi `meta.lockbox`, nên không tự kiểm được.

→ **P0 có chạy kiểm tra trùng giọng trên tập khoá không?** Mã nằm ở `experts/P4/n1111/q09_dulieu_vi/`; chỉ cần thay `--nat` bằng embedding của tập khoá.

---

## C. VLSP / FOSD: chủ yếu để báo

Bộ chấm vu oan trên tệp thật bên ngoài (`p4_that_ngoai_{vlsp,fosd}`) và bộ học `p4_hoc_am_ngoai` do **P4 tự dựng** (`experts/P4/e4_that_ngoai.py`). Hai kho này không có mã người nói, nên mỗi tệp bị coi là một người. Kết quả là 64 % tệp chấm VLSP và 15 % tệp chấm FOSD trùng giọng với tệp học; nhóm đối chứng CV chỉ 1 %.

P4 đã tự sửa (12/11): dựng bộ chấm sạch `p4_that_ngoai_{vlsp2,fosd2}` (150 tệp mỗi bộ, ĐẠT `kiem_bo --moi` + `lockbox check`) rồi chấm lại vu oan. Bảng đầy đủ: `experts/P4/dem/N1111_Q09_SACH.md`. Việc này không ảnh hưởng 7a / 7b / Req 10 / 11, vì các chỉ tiêu đó tính trên natvi / naten.

Vu oan nhãn 03, dòng (b), cộng 3 seed:

| bộ | nền vft4v | chồng đầy đủ |
|---|---|---|
| VLSP cũ | 3 / 450 (0,7 %) | 1 / 450 (0,2 %) |
| **VLSP sạch** | **12 / 450 (2,7 %)** | **11 / 450 (2,4 %, CI 1,4–4,3)** |
| FOSD cũ | 0 / 450 | 0 / 450 |
| FOSD sạch | 1 / 450 | 1 / 450 |

- Bộ VLSP cũ **đánh giá thấp** vu oan vì rò giọng. Trên giọng chưa gặp, lời đọc tiếng Việt ngoài miền bị báo khoảng 2–3 % tệp, toàn ở kênh xoá (kênh ghép 0). Mức này cao hơn ngân sách 0,5 %/kênh, dù ngân sách đó tính trên natvi chứ không phải bộ ngoài.
- Chồng đầy đủ không làm vu oan xấu hơn nền.
- FOSD sạch vẫn giống tệp học hơn ngẫu nhiên (61 % so với 45 %), nên chưa chắc đã hết rò.
- Ngưỡng dùng kiểu E4, chưa đo bằng bound `ghep_thu`.

### C1. Ai khác đang dùng các bộ này
→ **Ngoài P4, có lane nào hoặc phần nào của P0 dùng `p4_that_ngoai_*`, `p4_hoc_am_ngoai` hoặc `p4_hoc_ft3` không** (ví dụ P2 lấy làm âm cứng)? Nếu có, P4 sẽ báo lại khi bộ sạch xong.

### C2. Giấy phép dữ liệu học
Một phần host dương tiếng Việt mà P4 dùng để học lấy từ VSS hoặc nguồn NC. Luật nhóm chỉ cho học trên CC BY / BY-SA / CC0. Nguồn: `lanes/P4/nghien_cuu_1111b/q09_dulieu_vi.md`.

→ **P0 xác nhận giúp: host VSS / NC có được dùng để học không, hay P4 phải thay bằng nguồn khác?**
