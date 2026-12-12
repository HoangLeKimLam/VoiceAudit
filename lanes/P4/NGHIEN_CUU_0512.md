# P4 — Nghiên cứu 05/12: lưới khung codec nguồn đổi pha tại chỗ cắt

Viết cho: Long (lane P4). Mã: `experts/P4/n1205/luoi_codec/` (`luoi.py`, `luoi_moi.py`). Bảng đủ: `experts/P4/n1205/luoi_codec/DINH_GIA_LUOI.md` (vi); `DINH_GIA_LUOI_EN.md` (en, đang chờ chạy).

## 1. Ý tưởng

Âm nguồn của natvi được giải mã từ codec có khung cố định: celeb / vsasv là MP3 48 kHz, bước 576 mẫu; vox là AAC 44,1 kHz, bước 1024 mẫu. Lưới khung này vẫn còn sau khi giải mã.

Khi cắt bỏ một đoạn rồi nối lại mà không mã hoá lại, pha của lưới bị nhảy đúng tại mối cắt. Bộ dò:

1. đo pha lưới theo thời gian;
2. tính z của bước nhảy pha;
3. lấy ngưỡng theo phân vị 0,5 % của z max trên tệp thật.

Bộ dò không học gì. Tham số đặt trước: dải 3–7,5 kHz, ngưỡng 1e-4, m 25 khung, cạnh 2 khung.

Đây là dấu vết vật lý của thao tác cắt — kỹ thuật pháp y đã biết (lệch khung MP3 / AAC). Nó không dựa vào việc «tệp có bị nén lại hay không». Tệp thật cũng có lưới (67 %) nhưng hiếm khi có bước nhảy pha.

## 2. Kết quả vi (natvi gốc, bỏ VSS; 521 tệp thật, 502 mối xoá)

Cổng đặt trước: ở ngân sách 0,5 %, bắt thêm ≥ 40 mối xoá vi mà hệ thống đang sót.

| | mối | hệ thống đang bắt | lưới @0,5 % (±0,5 s) | lưới bắt trong số đang sót | hợp |
|---|---|---|---|---|---|
| mọi loại | 502 | 164 (0,33) | 157 (0,31) | **92 / 338** | 256 (0,51) |
| xoa_loi | 205 | 82 | 92 | 59 / 123 | 141 (0,69) |
| xoa_loi_vung | 88 | 44 | 41 | 19 / 44 | 63 (0,72) |
| xoa_loi_ky (mã hoá lại) | 109 | 12 | **0** | 0 / 97 | 12 |

- Bắt thêm 92 mối, trên mức cổng 40 ⇒ **cổng về số bắt: ĐẠT**.
- Theo nguồn:
  - celeb (MP3) mạnh: xoa_loi 88/147;
  - vox (AAC) gần như không bắt: xoa_loi 4/58;
  - mọi thao tác «kỹ» đều 0, vì mã hoá lại xoá mất lưới.
- Thao tác ghép (khung [đầu − 0,5 s, cuối + 0,5 s]):
  - ghep_thay 0,50; ghep_chen 0,48; da_hai_cho 0,41;
  - mọi loại «kỹ» 0.

## 3. Cái giá — chưa đưa vào sản phẩm được

1. **Req 4 vi (vu oan tệp thật).**
   - Hệ thống hiện báo 15/521 tệp thật (2,88 %).
   - Lưới @0,5 % báo 3 tệp, cả 3 đều nằm ngoài nhóm hệ thống đã báo. Gộp lại thành 18/521 = **3,45 %**, vượt mức mà #446 coi là đã hết chỗ.
   - Ở lưới 1 % / 2 %: hợp 3,84 % / 4,80 %.
   - Với 521 tệp thật, mỗi tệp là 0,19 điểm %, nên ngưỡng 0,5 % do khoảng tệp thật hạng 3 quyết định — đúng ở sàn nhiễu của thước.
   - Mã kiểm: scratchpad `luoi_hop.py`, bound tham chiếu `gt_p4_ghep_xoa_v1_0412nm`.
2. **RTF.**
   - Mã định giá chạy đơn luồng: 17 450 s âm thanh mất 21 147 s ⇒ **RTF ≈ 1,2**.
   - E1 (08/11) đã đóng một phần vì RTF 0,5–0,7.
   - Muốn dùng thì phải nhanh hơn vài chục lần.
3. **Độ bền.**
   - Bằng 0 khi kẻ sửa mã hoá lại (thao tác «kỹ»).
   - Chỉ có tác dụng khi nguồn có lưới codec rõ: ở đây là MP3; AAC của vox gần như không.

## 4. Quan hệ với E1 / h05 (đóng 08/11)

E1 là lưới AAC, chạy trên nguồn vss / voxp. Kết quả: bắt 19 % mốc xoa_loi đang sót (cổng 25 %), RTF 0,5–0,7, và bộ dò tự vu oan 5,9 % tệp VSS thật.

Bản 05/12 khác ở hai điểm:
- dùng lưới MP3 cho celeb / vsasv;
- VSS đã ra khỏi thước đo (quyết định 22 của P0, 04/12).

Kết quả của bản mới: bắt 27 % mối đang sót trên mọi loại, 48 % ở xoa_loi. Hai vấn đề cũ là RTF và vu oan tệp thật vẫn còn nguyên.

## 5. Hướng tiếp (đề xuất, chưa chạy)

- **(a) en — ĐÓNG (05/12 15:10, `DINH_GIA_LUOI_EN.md`).** voxp (AAC 48 kHz bước 1024), 392 tệp thật, 270 mối:
  - tệp thật có lưới 90 %, nhưng z đổi pha giả cao (p99 6,88, max 9,30) ⇒ ngưỡng 0,5 % = 7,75;
  - lưới bắt 27 / 270, chỉ **4 / 73 mối đang sót** (hệ thống en đã bắt 73 %); ghép_chen 21 %, mọi loại «kỹ» 0.
  - Giống vox vi: lưới AAC gần như vô dụng. Không mở rộng `cuc_bo` sang en.
- **(b) Lưới CỤC BỘ tại ứng viên có sẵn.** Chỉ tính lưới trong ±0,5 s quanh đỉnh cột xoá hiện có, kể cả đỉnh dưới ngưỡng. Dùng z lưới làm bằng chứng cộng thêm, không làm kênh báo riêng. Cách này giải quyết cả RTF (chi phí tỉ lệ với số ứng viên) lẫn ngân sách (không thêm tệp báo ngoài ứng viên).
  - Cổng đặt trước:
    1. Req 4 vi không tăng (≤ 15/521);
    2. bắt thêm ≥ 40 mối vi đang sót;
    3. RTF phần thêm ≤ 0,01.
  - Bước 0 (CPU, đã đo 05/12, scratchpad `luoi_ung.py`; bảng ứng viên `cache/n1113_h6i8/ung.pkl` của nền sản phẩm):
    - 228 / 338 mối vi đang sót có đỉnh ứng viên trong ±0,5 s;
    - **68 / 92 mối lưới bắt được có ứng viên** ⇒ trần của (b) là 68 ≥ 40, hướng còn mở.
  - Bước 1 (05/12, `dem/N1205_LUOI_CUC_BO.md`, CONTEXT #451): λ 1, Z0 3 đặt trước, TB 3 nền.
    - mối xoá vi bắt +65 / +68 / +69; tệp thật bị báo không đổi (15 / 13 / 15) ⇒ cổng 1 và 2 ĐẠT;
    - 7b vi 0,474 → 0,514, 10x vi 0,347 → 0,475; nhưng 7a vi −0,008, 10g vi −0,009;
    - cổng 3 (RTF) trượt với mã CPU (ước 0,15).
  - Tăng tốc (CONTEXT #452): `luoi_gpu.py` khớp CPU 12/12 tệp, **RTF cả tệp 0,013** (×70).
  - Lỗ hổng của bước 1: codec nguồn lấy theo NHÃN nguồn, sản phẩm không có. Bản trung thực = max z qua 4 giả thuyết đặt trước (`91_lc_30` → `91_lc_40`, `dem/N1205_LUOI_CUC_BO_MU.md`, đang chờ).
  - Bước 2 (05/12, CONTEXT #456–#458): bản KHÔNG dùng nhãn nguồn (max z qua 4 giả thuyết codec đặt trước) bắt NHIỀU hơn bản theo nhãn.

    | bản (TB 3 nền) | mối xoá vi thêm | 7b vi | 10x vi | 7a vi | 10g vi | tệp thật bị báo |
    |---|---|---|---|---|---|---|
    | nền | — | 0,474 | 0,347 | 0,818 | 0,722 | 15 / 13 / 15 |
    | MULC (Z0 3) | +76 / +79 / +82 | 0,525 | 0,496 | 0,808 | 0,710 | 15 / 13 / 16 |
    | MULCQ99 (Z0 p99 tệp thật, theo fold) | +61 / +72 / +75 | 0,525 | 0,482 | 0,811 | 0,712 | 15 / 13 / 15 |
    | MULCQL (+ giữ loại) | +55 / +66 / +67 | 0,526 | 0,474 | 0,809 | 0,716 | 15 / 13 / 15 |

  - Cái giá 7a vi (F1 ghép) −0,008…−0,012 không gỡ được bằng Z0 cao (ngưỡng dâng) lẫn giữ loại (đổi loại dòng) ⇒ cơ chế chưa rõ; dừng chỉnh trên cùng tập đo.
  - **Chốt:** đòn bẩy 7b / 10x vi thật, vu oan không đổi, nhưng tốn ~0,01 biên 7a vi và 7b vẫn xa đích 0,65 ⇒ KHÔNG đưa vào ứng viên. Long quyết có đổi biên 7a lấy 7b / 10x.
- **(c)** Nếu (b) trượt cổng 2 thì đóng hướng lưới: trần bị chặn bởi bộ đề cử ứng viên. (Không áp: cổng 2 đạt.)
- **(d) 05/12 16:10 — giải phẫu + vá `--bo_ghep` (CONTEXT #459, #461):** cái giá 7a là ĐỔI LOẠI (dòng ghép thay bằng 2 dòng xoá ở hai mép đoạn ghép; FP xoá 175 → 532). Luật đặt trước: không cộng lưới nếu cột ghép nền ±0,5 s quanh đỉnh ≥ ngưỡng kênh ghép b0.

    | bản (TB 3 seed, thước cuối, vi) | mối xoá thêm | 7b | 10x | 7a | 10g | tệp thật báo |
    |---|---|---|---|---|---|---|
    | nền W6B2M3_RE | 0 | 0,474 | 0,347 | 0,818 | 0,722 | 15 / 13 / 15 |
    | **MULCQG** (Z0 p99 fold + bỏ ghép) | +47 / +57 / +61 | **0,536** | **0,462** | **0,817** | **0,719** | 15 / 13 / 15 |
    | MULCG (Z0 3 + bỏ ghép) | +55 / +63 / +65 | 0,538 | 0,473 | 0,816 | 0,718 | 15 / 13 / 16 |

  - Mốc ghép mất 33 → 8; FP xoá 175 → 393. **MULCQG qua cổng natvi.** Còn: cổng bộ thực tế (mục 5–7 BAO_DAY_TB, như DM3L) và RTF lưới 0,056 → ≤ 0,01.
- **(e) 05/12 17:45 — cổng bộ thực tế MULCQG (CONTEXT #474): TRƯỢT mục 6b.** Xoá vi gộp 131 → 165 / 553 (6 ô tăng / 0 giảm, p 0,016 — lãi thực tế mạnh nhất từ trước), nhưng vu oan vi 51 → 56 / 1590 = 3,52 % > trần 3 % (+3 ở catlang_B thật 0 → 3 / 13). Nền chạy lại đã 3,2 % (22/11: 2,7 %). Không nhận; thêm RTF 0,056 ≈ cả ngân sách làn. Muốn mở lại: (1) hiểu vì sao lưới bắn trên catlang_B thật; (2) RTF ≪ 0,01; (3) dựng trên nền int8 đủ tệp (DU).
- **(f) 05/12 18:00 — xoá vi «khoảng giữa từ» (thư P0 §4, CONTEXT #470, #475–#477): ĐÓNG.** Bước 0 (z) và bước 1 (h12 PCA 128) đều trượt I1 (AUC mối 0,735 / 0,753 < 0,80) và I2 (lãi chồng +1 / +6 mối < +40). Chuyển giao sang S3 được (AUC 0,767) nhưng tín hiệu yếu; không tách mép ghép (AUC ~0,52–0,59). Căn chỉnh CTC thêm RTF 0,20–0,31. Cùng kết luận với «hai bên mối»: hai bên vết cắt của cùng bản ghi không khác nhau trong không gian SSL.
- **(g) 05/12 20:25 — MULCQG trên nền int8 đủ tệp (CONTEXT #484, `dem/N1205_LUOI_DU.md`): qua natvi (C1–C3), TRƯỢT RTF.** 7b vi 0,474 → 0,534, 10x vi +0,109, 7a vi −0,001. RTF CPU 1 luồng 2,5–6,4 (MDCT mọi độ lệch 96–99 %), không thể ≤ 0,01 với thống kê này ⇒ không vào 1.1; chỉ mở lại nếu P0 cho chạy GPU hoặc đổi bộ dò (cổng mới). catlang_B: tệp thật «rút lặng» bị cắt sau giải mã ⇒ lưới bắt đúng một lần cắt mà nhãn coi là 01 — cần P0 nói tín hiệu «cắt sau giải mã» có nên báo riêng không.
