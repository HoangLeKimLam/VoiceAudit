# Đề xuất: VSS nằm trọn một fold — nguyên nhân chính của vu oan tiếng Việt ở ngân sách

- **Lane / người đề xuất:** P4 (Long), 22/10/2026.
- **Muốn đổi gì:** cách gom «người» của nguồn VSS khi chia fold (hoặc cách đặt ngưỡng cho VSS), để ngưỡng tiếng Việt không bị đặt trên một phân bố tệp thật thiếu hẳn VSS.

## Vì sao (OOF fuse1, ngân sách `--f03 0.005 --freg 0.005 --fh 0.0025`; nguồn `.tmp_v6/results/p4_chan_doan_vu_oan.md`, mã `experts/P4/chan_doan_vu_oan.py`)

1. **VSS chỉ có 2 «người»**: `meta.person = vss:nguyenkhangofficial` cho 2 066 / 2 094 bản ghi gốc → `crc32 % 5` dồn cả nguồn vào **fold 0** (355 / 358 tệp thật VSS). VSS = 38 % tệp thật vi.
2. **Hệ quả:** ngưỡng xoá của fold 0 (lấy từ fold 1–4, gần như không có VSS) = **0,885**, trong khi phân vị 99,5 % tệp thật của chính fold 0 = **0,995**. Vu oan theo fold (hợp kênh ghép + xoá, tiếng Việt): fold 0 **6,7 %**, fold 1–4: 0 / 0 / 1,2 / 1,4 %. 33 / 37 tệp vi bị báo là VSS, 28 / 37 qua kênh xoá.
3. **Chiều ngược lại:** VSS ở fold 0 đẩy ngưỡng xoá của fold 1–4 lên 0,992 → bóp phát hiện ở fold 1–4.

| vi, OOF ngân sách | có VSS | bỏ VSS (khỏi cả ngưỡng lẫn chấm) |
|---|---|---|
| 7a | 0,598 | 0,568 |
| 7b | 0,197 | **0,320** |
| vu oan dòng 03 trên tệp thật | 4,0 % (37 / 924) | **1,4 %** (8 / 570) |
| Req 4 | 7,0 % | 5,8 % |

Tiếng Anh có cùng bệnh nhẹ hơn: EdAcc fold 4 → 16,3 % (7 / 43).

4. **Nghi VSS không phải «01 chắc chắn»:** kênh `nguyenkhangofficial` là talk show có khách mời nổi tiếng, hậu kỳ chuyên nghiệp — trái quyết định 11 (chỉ kênh không chuyên) cho dữ liệu mới, và có thể chứa vết cắt thật (jump cut). Kênh **xoá** nổ trên VSS đúng kiểu một vết cắt — chưa nghe kiểm.

## Phương án (P0 chọn)

| | Làm gì | Được | Mất |
|---|---|---|---|
| A | `meta.person` của VSS = **tập phát sóng** (`meta.speaker` đã có tên tập: 179 tập, trung vị 5 tệp / tập) → mô phỏng chia lại: 334 / 504 / 474 / 425 / 357 tệp mỗi fold | ngưỡng mọi fold đều thấy VSS | người dẫn chương trình xuất hiện ở mọi tập → rò giọng giữa fold (chỉ một người) |
| B | Giữ fold, nhưng **bỏ VSS khỏi tập tệp thật dùng đặt ngưỡng** và báo VSS riêng (như MIST) | sạch, không rò | mất 38 % tệp thật vi khỏi ngưỡng |
| C | Gắn cờ `meta.chua_chac_01` cho VSS gốc (nghi hậu kỳ), không dùng làm tệp thật; vẫn dùng bản tự sửa trên nền VSS | đúng tinh thần quyết định 11 | như B, và mô hình phải học lại |

P4 nghiêng **A + nghe kiểm 30 tệp VSS bị báo** (bộ nghe `v6/data/listen_kit.py`): nếu đa số là vết cắt thật → chuyển sang C.

- **Ghép thử:** chưa — đây là đổi cách chia fold / tập ngưỡng của P0, không phải cột của P4. Số «bỏ VSS» ở trên tính bằng `Ctx9(drop_real_src=("vss",))` + bỏ tệp VSS khỏi tập chấm.
- **Ảnh hưởng tới lane khác:** mọi kênh tiếng Việt (P3 `den`/`voi` cũng đặt ngưỡng trên cùng tập tệp thật); baseline của cả nhóm đổi → cần chấm lại `nen` / `ngansach3`.
- **Cách quay lại:** giữ `meta.person` cũ trong `meta.person_cu`; `Ctx9` không đổi mã.
- **P0 duyệt:** 09/11/2026 · giải quyết bằng phương án C trong `0811_P4_vss-nguon-bien-tap.md` (đồng ý) — không đổi fold / `meta.person`. Long (P4) duyệt thay P0 — P0 đã uỷ quyền toàn quyền cho Long (Long báo Claude 09/11/2026).

## Bổ sung 23/10 — phân tích bằng số đo tay thay cho tai người (`experts/P4/dem/PHAN_TICH_VSS.md`)

Chưa ai nghe bộ mù; thay vào đó so 31 chỗ bị báo vs 31 đối chứng trên 44 đặc trưng hai phía (Mann-Whitney). Các cột phụ thuộc fuse1 tách hoàn toàn (AUC ≈ 1, hiển nhiên). Trong **số đo tay độc lập fuse1**, chỉ vài dấu hiệu lệch vừa phải: khoảng cách biểu diễn XLS-R trái/phải AUC 0,75 (p 0,001; nhưng cùng mô hình nền với fuse1), |lệch sàn nhiễu| 0,67 (p 0,02), lệch MFCC 0,65 (p 0,04), bên trái **nhỏ hơn** 2 dB (rms L−R, AUC 0,33, p 0,03). Gián đoạn mẫu, flux, F0, VAD **không lệch**.
→ **Đọc:** có dấu hiệu chỗ bị báo trùng với **đổi mức/đổi nền nhẹ** (có thể là chuyển cảnh talk show hoặc điểm nối tự nhiên), nhưng **không có vết cắt rõ** (gián đoạn mẫu, flux bình thường). Nghiêng về **A hoặc B** (lệch fold) hơn C. Tai người vẫn là trọng tài cuối — bộ nghe mù còn nguyên.

## Sau khi P0 kiểm lại 23/10

Thư trả lời của P0: `lanes/DE_XUAT/2310_P0_tra_loi_vss.md`. P4 nhận các điểm sửa sau:

1. **Tên kênh:** chuỗi đúng trong dữ liệu là `vss:nguoiviethaingoai`, không phải `nguoivietthaingoai`. Viết sai thì crc32 ra fold 4 thay vì fold 1.
2. **0,318 / 0,320:** 7b vi = 0,320 khi bỏ **cả** tệp sửa trên nền VSS; bỏ riêng tệp thật VSS thì ra 0,318.
3. **«Bỏ VSS» (C9) là bỏ một nhóm tệp khỏi phần chấm, không phải vu oan giảm.**
   - 4,0 → 1,4 % là do bỏ nhóm tệp thật VSS (33 vu oan / 354 tệp) khỏi mẫu số.
   - Trên tệp không VSS, vu oan thực ra **tăng gấp đôi**: 4 → 8 tệp (0,7 → 1,4 %), vì ngưỡng xoá fold 1–4 hạ từ 0,992 xuống 0,81–0,88.
   - 90–95 % mức tăng của 7b đến từ việc hạ ngưỡng đó.
   - **7a giảm** 0,598 → 0,568, vì ghép trên nền VSS dễ bắt hơn.
4. **Rò qua đoạn cho khi chia theo tập (phương án A):**
   - 270 lần ghép (khoảng 13 % tệp VSS được chấm) sẽ có tệp cho và tệp nhận nằm khác fold (hiện là 0); tính cả 6 manifest là 1 054.
   - Các tập dính thành cụm: cụm lớn nhất 144 / 180 tập, chứa 94,7 % tệp thật VSS.
   - Giọng người dẫn có thể có ở phần lớn các tập.
   - P0 không làm A. **P4 rút ý «nghiêng A»** đã ghi ở trên.
5. **Nguồn điểm cao là FT-2, không phải TCN.**
   - Điểm xoá của `ft2` ≥ 0,999 trên 6,8 % tệp thật VSS, so với 0 % tệp không VSS cùng fold.
   - Tại 28 chỗ vu oan xoá: `ft2` có trung vị 0,999, `tcn_reg` chỉ 0,25.
   - **Chưa biết FT-2 sai hay đúng**: nếu tệp gốc VSS có vết cắt thật thì FT-2 bắn đúng. Không cách đặt ngưỡng nào vừa giữ vu oan thấp vừa giữ độ bắt xoá trên VSS.
6. **Câu chữ về quyết định 11:** quyết định 11 chỉ áp cho việc **cào của nhóm** và vẫn giữ dữ liệu cũ của kênh lớn. VSS là kho nghiên cứu VietSuperSpeech (Hugging Face, giấy phép MIT). Viết «trái quyết định 11» là sai câu chữ, chỉ đúng tinh thần (`BAT_DAU.md` mục 6: kênh chuyên nghiệp đã qua hậu kỳ).
7. **4,3 % so với 4,0 %:**
   - 4,3 % trong `lanes/P4/CLAUDE.md` = 34 / 786, chỉ tính tệp 01 gốc (`nguyen_ban`, `nguyen_ban_vsasv`).
   - 4,0 % = 37 / 924, tính mọi tệp mang nhãn 01, gồm cả tệp khử ồn đơn sơ đổi nhãn ngày 20/10.
   - Cả hai ở ngansach3.

**Ghi chú của P4:**
- Mục «Bổ sung 23/10 — phân tích bằng số đo tay» ở trên được làm **trước** khi P0 yêu cầu «Claude không phân tích âm thanh các đoạn trong bộ nghe». Phân tích này chỉ là gợi ý, không thay kết quả nghe.
- Từ 24/10 P4 báo mọi số tiếng Việt theo **3 dòng** (a) / (b) / (c) bằng `experts/P4/bao_3_dong.py`, kèm điểm vận hành.
- Số 3 dòng của `verify_v1` (ngansach3), dạng nền → verify_v1:
  - (a) vu oan 37 → 33 / 924, 7a 0,598 → 0,648, 7b 0,197 → 0,272;
  - (b) vu oan 8 → 6 / 570, 7a 0,568 → 0,644, 7b 0,320 → 0,373;
  - (c) vu oan 33 → 30 / 354, 7a 0,663 → 0,702, 7b 0,299 → 0,328.
- Quyết định về phương án C chờ kết quả nghe mù (việc của P0 điều phối).

### Tiêu chí nghe mù (nguyên văn P0, `2310_P0_tra_loi_vss.md` mục 6.1)

**Tiêu chí.** Trước khi gửi bộ cho Nhật, chép nguyên văn tiêu chí dưới đây vào mục «Sau khi P0 kiểm lại 23/10» của `lanes/DE_XUAT/2210_P4_vss-mot-fold.md`, rồi commit và push lên `lane/p4` (chỉ tệp đề xuất, không kèm khoá hay bộ nghe). Tiêu chí áp cho **từng** người nghe:
- **«Có vết cắt nghe được ở chỗ bị báo»** khi đủ cả ba điều kiện:
  - tỉ lệ «có» ở đoạn bị báo ≥ 40 %;
  - cao hơn đối chứng âm ≥ 25 điểm;
  - trong các đoạn bị báo ghi «có», dưới một nửa ghi tiếng lạ là nhạc hiệu, cười hoặc vỗ tay, đổi micro hoặc nền.

  Khi đó P0 làm phương án C, gồm cả xử lý tệp sửa nền VSS. Độ nhạy ở nhóm đối chứng dương không chặn kết luận này.
- **«Không nghe ra vết cắt»** chỉ khi đoạn bị báo cao hơn đối chứng âm không quá 5 điểm **và** người nghe bắt được ≥ 60 % mối xoá của nhóm đối chứng dương. Khi đó giữ VSS làm tệp thật khó, không bỏ, và dòng (c) vẫn báo riêng. Kết luận này không bác được vết cắt khó nghe.
- **Mọi trường hợp khác:** nộp bảng chi tiết, P0 quyết. Ví dụ:
  - chênh trên 5 nhưng dưới 25 điểm;
  - đạt hai ngưỡng của «có» nhưng từ một nửa số đoạn «có» trở lên ghi tiếng lạ là nhạc hiệu, cười hoặc vỗ tay, đổi micro hoặc nền;
  - chênh không quá 5 điểm nhưng độ nhạy ở nhóm dương < 60 %.
- **«Không chắc»** tính là «không» trong số chính; báo thêm số khi tính «không chắc» là «có». Hai cách cho hai kết luận khác nhau thì xếp vào vùng giữa.
- **Hai người nghe:** chỉ kết luận khi cả hai ra cùng một kết luận; báo thêm hệ số kappa.
- **Cách báo:** k/n của từng nhóm, và khoảng tin cậy 95 % của hiệu hai tỉ lệ (Newcombe).
- **Độ tin của luật** (P0 tính bằng nhị thức chính xác, 31 + 31 đoạn, cho **một** người nghe; các số «thêm … điểm» tính với tỉ lệ «có» ở đối chứng âm là 15 %):
  - khi hai nhóm như nhau, luật hiếm khi kết luận nhầm «có»: 0–1,5 % nếu tỉ lệ «có» chung không quá 30 %; khoảng 2,5–3 % nếu tỉ lệ chung 40–60 %;
  - khi đoạn bị báo thật sự có thêm 30 điểm vết cắt nghe được, luật ra «có» khoảng 61 % số lần; thêm 40 điểm thì khoảng 90 %;
  - nếu đối chứng âm gần như không có «có» (khoảng 5 %), thêm 30 điểm chỉ ra «có» khoảng 26 % số lần, vì đoạn bị báo còn phải đạt ≥ 40 %;
  - khi chỉ có thêm 20 điểm, luật kết luận nhầm «không» nhiều nhất khoảng 8 %; tuỳ tỉ lệ nền là 4–11 %. Số này chưa tính điều kiện nhóm dương, nên thực tế còn thấp hơn;
  - vì cần cả hai người cùng kết luận, khả năng ra được kết luận chung thấp hơn các số trên.
