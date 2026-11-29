# BAO nen_cuc_bo — vì sao xoá tệp dài vi = 0 / 50 (18/11)

**Trạng thái (18/11 10:30): vòng 3 «tệp dài vi» — toàn bộ chuỗi 9l_* đã xếp và tự chạy tới bảng + cổng (§9). Đang chạy: 9l_11…14 (chấm CPU, ≈ 7–8 h). Kết quả sẽ ở `experts/P4/dem/N1118_TEPDAI_PHAN_LOAI.md`, `N1118_X1HN.md`, `N1118_X1TH.md` và `cache/n1118_nen_cuc_bo/CONG_x1{hn,th}_{1,3}`.**

Mã: `experts/P4/n1116/nen_cuc_bo/{giai_phau.py, theo_fold.py}` (chỉ đọc điểm dày đã có của `thuc_te`, không học, không chọn tham số).
Kết quả thô: `experts/P4/cache/n1118_nen_cuc_bo/{giai_phau_dev_vi.md, theo_fold_FTBE.md, theo_fold_TR3.md}` (< 1 MB).

Chạy tay (CPU, ≈ 2–3 phút mỗi lệnh):
```
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
nice taskset -c 20-26 .venv/bin/python -X utf8 -B -W ignore experts/P4/n1116/nen_cuc_bo/giai_phau.py --bo p4_tepdai_dev_vi --ban FTBE TR3 --nat --md experts/P4/cache/n1118_nen_cuc_bo/giai_phau_dev_vi.md
nice taskset -c 20-26 .venv/bin/python -X utf8 -B -W ignore experts/P4/n1116/nen_cuc_bo/theo_fold.py --ban FTBE --bo p4_tepdai_dev_vi p4_tepdai_dev_en --md experts/P4/cache/n1118_nen_cuc_bo/theo_fold_FTBE.md
```

## 1. Ngưỡng thực sự mà harness `thuc_te` áp cho tệp dài

`bao.muc_nat` → `do_dieu_kien.nguong`: τ(lang, fold f) = phân vị 0,995 của max điểm từng tệp thật natvi / naten gốc ở các fold ≠ f, **có tính tệp VSS**. Đây là một τ chung cho cả kênh, không theo độ dài, không dùng lencal. Tệp dài nhận τ theo `person_fold`. `decode_file` giữ tối đa 2 dòng mỗi khúc 14 s, nhưng giới hạn này không phải nguyên nhân: tệp thật dài không có dòng nào (vu oan 0/52).

| τ cột xoá vi | f0 | f1 | f2 | f3 | f4 |
|---|---|---|---|---|---|
| FTBE, harness (có VSS) | 0,960 | **0,999** | **1,000** | **0,999** | **1,000** |
| FTBE, bỏ VSS (chẩn đoán) | 0,960 | 0,963 | 0,963 | 0,972 | 0,977 |
| TR3, harness | 0,971 | 0,999 | 0,999 | 0,999 | 0,999 |

- **Cả 358 tệp thật VSS của natvi đều nằm ở fold 0.** Các tệp thật vi có max cột xoá ≥ 0,9975 đều là VSS fold 0 (2 tệp chạm trần f16 1,0).
- Vì vậy τ của fold 1–4 bị 5 tệp VSS đẩy lên trần f16 (0,999 / 1,000). Fold 0 tự loại chính nó nên chỉ có τ 0,96.
- **`p4_tepdai_dev_vi` không có tệp nào ở fold 0** (các shard `f0` rỗng). Tất cả 50 mối xoá đều gặp τ ≈ 0,999–1,000.

## 2. Giải phẫu 50 mối xoá trong tệp dài vi (FTBE; TR3 gần như y hệt)

Bảng đầy đủ từng mối ở `giai_phau_dev_vi.md`.

| | tệp dài vi (fold 1–4) | natvi ngắn fold 1–4 (OOF) |
|---|---|---|
| max ±0,5 s ≥ τ harness | **0 / 50** (điểm cao nhất là 0,995 so với τ 0,999) | — |
| max ±0,5 s: trung vị | 0,63 | — |
| ≥ 0,9 | **24 %** | 48 % |
| ≥ 0,5 | 64 % | 63 % |
| < 0,02 (không có ứng viên) | 20 % | 25 % |
| mối xoá cao hơn mọi đỉnh khác của chính tệp (ngoài ±2 s) | 34 / 50; hạng trung vị 1 / 2 đỉnh | — |
| trung vị / p99 điểm khung của tệp | 0,0000 / ≤ 0,011 | ≈ 0 |
| tệp thật có max ≥ 0,5 / ≥ 0,9 / ≥ 0,97 | 23 % / 9,6 % / 7,7 % | 6,9 % / 1,4 % / 0,5 % |
| AUC (đỉnh mối xoá so với max của tệp thật) | **0,67** | 0,80 |

- **Nền của tệp dài không «nuốt» mối xoá.** Nền ≈ 0 (p99 ≤ 0,01). Đỉnh nhiễu trên tệp thật dài là các gai cô lập, mỗi tệp 1–5 đỉnh ≥ 0,02 trên 30–110 s, chứ không phải vùng nền cao kéo dài. Mối xoá thường là đỉnh cao nhất của tệp.
- **Không có hiệu ứng vị trí.** Tương quan Spearman giữa điểm mối xoá và: thời lượng tệp −0,14; vị trí mối −0,16; khoảng cách tới biên khúc 32 s −0,06.

## 3. Cùng harness, tách theo fold (FTBE)

| bộ | τ | fold | thay | chèn | xoá | vu oan tệp thật |
|---|---|---|---|---|---|---|
| natvi gốc | harness | 0 | 72 % | 79 % | 37 % | **11 %** (45 / 424) |
| natvi gốc | harness | 1–4 | 54 % | 66 % | **10 %** (30 / 314) | 0 % |
| tệp dài vi | harness | 1–4 | 38 % | 28 % | **0 %** (0 / 50) | 0 % |
| natvi gốc | bỏ VSS | 1–4 | 69 % | 76 % | 39 % | 1 % |
| tệp dài vi | bỏ VSS | 1–4 | 60 % | 58 % | **14 %** (7 / 50) | **8 %** (4 / 52) |

- TR3, bỏ VSS: tệp dài xoá 8 / 50, vu oan 5 / 52.
- en: τ không đổi khi bỏ VSS (naten không có tệp VSS).
- **«Mức gốc» 23–25 % và hệ số ×0,00 trong các bảng `N111x_THUC_TE*` trộn fold 0 (τ thấp, vu oan 11 %) với fold 1–4.** Ngay tệp NGẮN ở fold 1–4 cũng chỉ bắt được 10 % mối xoá.
- Dòng «bỏ VSS» chỉ để chẩn đoán, không dùng để chọn gì: tập dev này là CHỈ CHẤM.

## 4. Kết luận

**(C) là nguyên nhân chính của con số 0 / 50.** Đó là tạo tác của ngưỡng, không phải do điểm cực trị trên tệp dài:
- τ của fold 1–4 bị các tệp thật VSS (đều ở fold 0) đẩy lên trần f16;
- bộ tệp dài không có tệp nào ở fold 0;
- nên với mọi bản có điểm < 0,9995 tại mối xoá, kết quả 0 / 50 là chắc chắn theo cách dựng harness. Điều này giải thích vì sao cả 6 bản đều ra 0.

Giả thuyết của điều phối («max của cả tệp dài chi phối ngưỡng») **bị bác cho phía bắt đúng**: τ không theo độ dài và không theo tệp. Giả thuyết **chỉ đúng cho phía vu oan**: số tệp thật có gai ≥ 0,9 tăng ≈ 7× trên tệp dài, khớp với thời lượng dài hơn ≈ 5×.

**Còn lại một phần (B)** sau khi gỡ tạo tác ngưỡng: tệp dài vẫn yếu hơn tệp ngắn cùng fold (xoá 14 % so với 39 %, vu oan 8 % so với 1 %, AUC 0,67 so với 0,80).
- Mô hình có bắn ở mối xoá (≥ 0,5 ở 64 %, như tệp ngắn), nhưng ít khi lên tới đỉnh ≥ 0,9 (24 % so với 48 %).
- Gai nhiễu cô lập trên tệp thật dài cao ngang mối xoá.

**Chuẩn hoá nền cục bộ (bước 2) vô ích:**
- Nền ≈ 0 ở mọi nơi, nên trung vị / MAD trượt suy biến về 0; phép chia chỉ khuếch đại mọi gai, cả gai thật lẫn gai giả.
- Gai giả và mối xoá đều là gai cô lập, nên chuẩn hoá cục bộ không tách được chúng.
- Mọi biến đổi đơn điệu toàn cục của điểm đều giữ nguyên thứ hạng so với τ, nên không vượt được τ 0,999.

⇒ **Không mở bước 2, không đặt job.**

## 5. Cổng (đặt trước; không dùng vì không có bản mới)

- Thước cuối natvi 3 seed (`tc.py --thuoc cuoi`; cột 0 = `oof/fbgm3_<s>.pkl`; cột 1 = bản mới) so FBGM3_FTBE3:
  - 7a vi giảm ≤ 0,005;
  - 7b vi / en giảm ≤ 0,01;
  - vu oan ≤ +1.
- Bộ thực tế (harness `thuc_te`):
  - tệp dài vi xoá tăng ≥ +10 điểm %;
  - không bộ nào tụt quá 2 điểm %;
  - vu oan tệp thật ngoài và tệp dài tăng không quá 1 tệp.
- Với τ harness hiện tại, vế «tệp dài vi xoá +10 điểm» gần như không thể đạt bằng bất kỳ đổi điểm P4 nào, trừ khi đẩy điểm mối xoá lên trần f16. Cổng này cần sửa τ trước thì mới có nghĩa.

## 6. Đề xuất

1. **P0 / harness `thuc_te`** (không phải phần P4, chưa sửa): tính τ bỏ tệp thật VSS cho nhất quán với thước cuối vi «(b) không VSS», hoặc ít nhất báo theo fold. Không có sửa này thì mọi bản vẫn ra 0 / 50.
   - Cùng nguồn VSS fold 0 có thể là một phần của bất thường «vu oan vi 4,3 %» trong `lanes/P4/CLAUDE.md` §3: natvi fold 0 vu oan 11 %. Chưa kiểm.
2. **P4, sau khi sửa τ, cho phần (B):**
   - (a) Học thêm mẫu âm nhắm đích là gai giả trên tệp thật dài cào, kiểu TR 15/11. Nguồn: `p4_dd_tepdai_vi`, hợp lệ để học. Đỉnh ≥ 0,5 có ở 23 % tệp thật dài.
   - (b) Tìm vì sao đỉnh mối xoá trên tệp dài ít lên ≥ 0,9.
     - Ứng viên rẻ: `tt.khung` chuẩn hoá z = h12 − trung vị của CẢ tệp. Khi tệp dài, trung vị này là của nhiều phút âm, khác với tệp ngắn.
     - Cách thử: thay bằng trung vị cửa sổ ≈ 15 s. Cần chấm lại bằng GPU, chọn trên `p4_dd_tepdai_vi`.
     - Chưa đo.
3. **Chưa đo:** en; các bản NG / DD / FBBE (chỉ đo FTBE và TR3 — cột xoá của FBG_FTBE = FTBE); trên `p4_dd_tepdai_*` (chưa có điểm dày, cần GPU).

## 7. Vòng 2 (điều phối 18/11): harness τ bỏ VSS + chấm lại bộ thực tế

**Bước 1 — harness sửa:** `experts/P4/n1116/nen_cuc_bo/bao_kv.py` = bản sao `thuc_te/bao.py`, chỉ đổi:
- τ vi = phân vị 0,995 max tệp thật natvi gốc fold khác, **bỏ VSS** (như thước cuối «(b)»); en giữ nguyên;
- mức gốc vu oan natvi báo hai dòng: không VSS và có VSS (cùng τ);
- thêm bản FBG_FTBE (chép logic `ket_hop/kh.py tt_bang`), `KV_FT=dd` cho bản DD (ft_dd), bảng tách fold 0 / 1–4.
- Phép thử tái lập: `KV_GIU_VSS=1` (τ cũ) cho ra đúng từng dòng `N1117_THUC_TE_KH.md` (tepdai_dev_vi, icsi, vangtruoc × TR3 / FTBE / FBG_FTBE) và mức gốc cũ (173/750, 43/800…) → `cache/n1118_nen_cuc_bo/smoke_cu.md`.

**Bước 2–3 — chuỗi job (CPU, hàng đợi cuda0 `cho/`):**
- `9c_01_kv_main` (TR3 FTBE FBG_FTBE), `9c_02_kv_dd`, `9c_03_kv_ng`, `9c_04_kv_fbbe` → `cache/n1118_nen_cuc_bo/kv_<x>.md` (ghi .tmp rồi đổi tên);
- `9c_05_kv_gop` (DEP: đủ 4 tệp) → `gop.py` → `experts/P4/dem/N1118_THUC_TE_KHONGVSS.md` (bảng gộp + mức gốc + tách fold + định giá lại các cặp FTBE/TR3, FBG_FTBE/FTBE, DD/NG/FBBE vs FTBE bằng một luật chung = cổng G-tt ket_hop, so τ cũ ↔ τ mới, ghi LẬT).

Chạy tay (nếu chuỗi chết): `FT_* ...` như trong từng `.job`, rồi `.venv/bin/python -X utf8 -B -W ignore experts/P4/n1116/nen_cuc_bo/gop.py`.

## 8. Kết quả vòng 2 (τ vi bỏ VSS; `experts/P4/dem/N1118_THUC_TE_KHONGVSS.md`)

### 8.1 Bộ thực tế, τ mới (vi; ô = bắt / n, × so mức gốc natvi mới)

| bộ | ô | TR3 | FTBE | FBG_FTBE | τ cũ (TR3 / FTBE / FBG_FTBE) |
|---|---|---|---|---|---|
| tệp dài vi | thay | 31/52 ×0,85 | 31/52 ×0,85 | 34/52 ×0,91 | 20 / 20 / 29 |
| tệp dài vi | chèn | 29/50 ×0,75 | 29/50 ×0,75 | 31/50 ×0,77 | 14 / 14 / 24 |
| tệp dài vi | **xoá** | **8/50 ×0,47** | **7/50 ×0,37** | **7/50 ×0,37** | 0 / 0 / 0 |
| tệp dài vi | vu oan | 5/52 | 4/52 | 6/52 | 0 / 0 / 0 |
| tệp dài en | xoá | 3/19 | 8/19 | 8/19 | (không đổi; en không có VSS) |
| vang trước | thay / chèn / xoá vi | 6/13, 9/12, 3/12 | 6/13, 9/12, 3/12 | 6/13, 10/12, 3/12 | 5, 6–8, 2 |
| sửa tay Claude | thay / chèn / xoá vi | 14/26, 8/21, 9/26 | 14/26, 8/21, 12/26 | 15/26, 10/21, 12/26 | xoá 2 / 5 / 5 |
| catlang B | xoá vi | 8/32 | 9/32 | 9/32 | 5 / 4 / 4 |
| tách kênh | xoá vi / vu oan | 112/480, 22/480 | 120/480, 27/480 | 120/480, 30/480 | xoá 76–78, vu oan 18–25 |
| thật ngoài yodas2 vi | vu oan | 7/135 | 6/135 | 7/135 | 0 / 0 / 1 |
| thật ngoài vlsp2 vi | vu oan | 3/150 | 3/150 | 2/150 | 1 / 0 / 0 |
| thật ngoài icsi / cven en | vu oan | 5/100, 0/150 | 4/100, 0/150 | 4/100, 0/150 | không đổi |

- Mức gốc natvi mới (FTBE): vi thay 71 %, chèn 78 %, xoá 38 % (cũ 25 %); vu oan tệp thật natvi không VSS 6/504 = 1,2 %, có VSS 49/800 = 6,1 % (cùng τ). TR3 xoá gốc 34 %.
- τ mới vi xoá FTBE: f0–f4 = 0,960 / 0,963 / 0,963 / 0,972 / 0,977 (cũ f1–f4 0,999–1,000).
- **Cái giá của τ mới:** vu oan vi tăng ở tệp thật ngoài (yodas2 0 → 6/135 = 4,4 %, vlsp2 0 → 3/150) và tệp dài (0 → 4/52 = 8 %). Đây là con số thật — τ cũ «0 % vu oan» có được nhờ τ nằm ở trần.
- Bảng tách fold (fold 0 / 1–4) có trong tệp N1118 cho mọi bộ (tệp dài chỉ có fold 1–4).

### 8.2 Định giá lại quyết định (một luật chung = cổng G-tt ket_hop, trên τ cũ và τ mới)

| cặp | τ cũ | τ mới | lật? |
|---|---|---|---|
| FTBE vs TR3 | QUA (0 tụt, 12 tăng) | QUA (0 tụt, 12 tăng) | không |
| FBG_FTBE vs FTBE | TRƯỢT (vu oan yodas2 0→1) | TRƯỢT (vu oan tệp dài vi 4→6, yodas2 6→7) | không — nhưng lý do đổi: nay có thêm +2 vu oan tệp dài vi |
| DD vs FTBE | TRƯỢT (catlang en xoá 5→3; cven +1) | TRƯỢT (y hệt) | không |
| NG vs FTBE | TRƯỢT (3 tụt, 2 vu oan) | TRƯỢT (2 tụt, 2 vu oan) | không |
| FBBE vs FTBE | TRƯỢT (5 tụt, 1 vu oan) | TRƯỢT (5 tụt, 2 vu oan) | không |

Không quyết định nào lật. Tệp dài vi xoá dưới τ mới: TR3 8, FTBE 7, FBG_FTBE 7, DD 7, NG 7, FBBE 6 / 50 — **không bản nào hơn bản nào** (chênh ≤ 2 mối).

### 8.3 Phần (B) còn lại: lớn

Tệp dài vi xoá ×0,37 (chỉ tiêu P0 ≥ 0,60×) và vu oan tệp dài 8 %. Phân rã điểm tại đỉnh (dev, chỉ chẩn đoán, không chọn gì):

| đỉnh | n | nền verify (cột 3) | z a2z | z x1x | z x1g | z ft | điểm cuối |
|---|---|---|---|---|---|---|---|
| mối xoá (điểm cuối ≥ 0,5) | 32 | 0,22 | 3,1 | 3,1 | 2,2 | 3,5 | 0,78 |
| gai giả tệp thật dài (≥ 0,9) | 8 | **0,73** | 3,0 | **5,3** | 1,6 | **4,2** | 0,99 |

Gai giả trên tệp thật dài được MỌI thành viên đồng ý, mạnh nhất ở nền verify và X1-x; thành viên LoRA (ft) còn cao hơn ở gai giả (4,2) so với mối xoá (3,5).

### 8.4 Bước 4 — không xếp vòng học (lý do)

1. Đề xuất (a) dạng «âm cứng học từ dữ liệu» ĐÃ được đo: DD = LoRA cột xoá học thêm âm (c) = các đỉnh cao nhất của ssl_ft trên chính tệp thật dài cào `p4_dd_tepdai_vi` (`n1116/dd_hoc`). Dưới τ mới: tệp dài vi xoá 7/50, vu oan 4/52 — **bằng hệt FTBE**.
2. Phân rã §8.3: nguồn gai giả là nền verify + X1-x, không phải riêng thành viên LoRA; vòng âm ở mức LoRA không có đòn bẩy.
3. Dạng TR (tổng hợp đúng loại vật lý gây gai) cần biết nguyên nhân vật lý của gai giả trên dữ liệu HỢP LỆ (không phải dev chỉ chấm). Việc này đòi chấm dày đủ chuỗi TR3 trên tệp thật `p4_dd_tepdai_vi` (214 tệp thật) — cần `oof/fuse1_p4_dd_tepdai_vi.pkl` (chưa có; tầng fuse1 của chuỗi sản phẩm) rồi `tt.cham` RTF ≈ 1,0–1,7 một luồng CPU. Đây là việc mở dữ liệu + học lại nền verify / X1, lớn hơn phạm vi «chỉ nếu rẻ» — để điều phối quyết.
4. Đề xuất (b) (trung vị cửa sổ ~15 s trong `tt.khung`): z lấy từ `xlsr_frames` dựng sẵn (không tính lại trong khung khi đã có), muốn đổi phải chấm lại cả chuỗi trên tệp dài (RTF ≈ 1) và chọn trên `p4_dd_tepdai_vi` (cũng thiếu fuse1) — không rẻ, không đo.

**Hướng đề xuất nếu mở tiếp:** (i) dựng fuse1 + `tt.cham` cho tệp thật `p4_dd_tepdai_vi` (CPU, nhiều giờ); (ii) phân loại vật lý gai giả (nền verify cao + X1-x cao) trên tập đó; (iii) tổng hợp âm đúng loại cho verify / X1 kiểu TR 15/11, sàng lọc 1 seed với cổng §5 (τ mới).

## 9. Vòng 3 — vòng lớn tệp dài vi (Long duyệt 18/11)

Mục tiêu: xoá tệp dài vi ×0,37 → ≥ ×0,60; vu oan tệp dài vi 8 % → ≤ 2 %, yodas2 vi giảm; natvi không tụt so FBGM3_FTBE3. Thước thực tế = `bao_kv.py` (τ vi bỏ VSS).

### 9.0 Cổng (đặt TRƯỚC khi có số bản mới; luật dừng nằm trong job)

- **G-nat** (thước cuối 3 seed, `tc.py --thuoc cuoi`, so FBGM3_FTBE3 = `gt_p4_kh_fbgm3f3_{s}_ns005`; bản mới = cột 0 `fbgm3_<s>` + cột 1 mới): 7a vi TB giảm ≤ 0,005; 7b vi TB và 7b en TB giảm ≤ 0,01; vu oan natvi (vg + v03 vi, tổng 3 seed) ≤ +1.
- **G-tt** (bộ thực tế, `bao_kv.py`, so bản FTBE/FBG_FTBE cùng cột 0): (xoá tệp dài vi ≥ +8 điểm % HOẶC vu oan tệp dài vi giảm ≥ 3 tệp); không ô nào tụt > 2 điểm % và > 1 tệp; vu oan tệp thật ngoài (mỗi bộ) tăng ≤ 1 tệp.
- **Sàng lọc 1 seed** (nền vft4v): chỉ G-nat seed vft4v (cùng ngưỡng) + G-tt; qua cả hai mới chạy 3 seed. Chọn tham số (số mẫu âm, loại) CHỈ trên `p4_dd_tepdai_vi` (dữ liệu cào hợp lệ) + natvi fold OOF, không trên tập chỉ chấm.

### 9.1 Bước 1 — chấm đủ chuỗi tệp thật `p4_dd_tepdai_vi` (214 tệp, 17,96 h, fold 1–4, 88 kênh)

Mã: `experts/P4/n1116/nen_cuc_bo/tep_dai/chi_that.py` (bọc `json.load`: manifest `p4_dd_tepdai_vi` chỉ còn tệp thật; chạy NGUYÊN script có sẵn, không sửa).

Chuỗi (hàng đợi cuda0 `cho/`):
- `9l_01_trich` (GPU 3,5 GB): `trich_khung.py chay/gop` → `oof/fuse1_p4_dd_tepdai_vi.pkl` (214/214, RTF 0,013) — XONG 08:52.
- `9l_02_ft2` (GPU): `ft3.py chambo --tag ft2` fold 1–4 → `oof/ft_ft2_f{k}_p4_dd_tepdai_vi.pkl`.
- `9l_03_ftday` (GPU, DEP 9l_02): `thuc_te/ft.py day` → `cache/n1116_thuc_te/ft/day_ft_p4_dd_tepdai_vi.pkl`.
- `9l_11…14_cham_f{1..4}` (CPU, DEP 9l_02): `thuc_te/tt.py cham --fold k` → `cache/n1116_thuc_te/tr3/p4_dd_tepdai_vi_f{k}_s0of1.pkl` (RTF ≈ 1–1,7 ⇒ ≈ 5–8 h mỗi fold).
- `9l_20_phan_loai` (CPU, DEP 9l_03 + 9l_11…14) → bước 2.

Chạy tay: lệnh nguyên văn trong từng `experts/P4/dem/hang/{cho,xong}/9l_*.job`.

### 9.2 Bước 2 — phân loại vật lý (đang chờ bước 1)

`tep_dai/phan_loai.py`: mọi đỉnh cột xoá FTBE ≥ 0,5 trên tệp thật cào (nhóm ≥ τ bỏ VSS / 0,5–τ) + 3 mốc ngẫu nhiên trong lời mỗi tệp (nền so sánh). Đặc trưng: phân rã (nền verify, z a2z / x1x / x1g / ft), AST AudioSet (MIT/ast-finetuned-audioset-10-10-0.4593, BSD-3, CPU, nội bộ), ECAPA (speechbrain spkrec-ecapa-voxceleb, Apache-2.0) cos trái/phải, năng lượng / độ dốc phổ. Luật nguyên nhân cố định: nhạc > cười-vỗ tay > đổi người nói (cos < p5 mốc ngẫu nhiên) > đột ngột > ngắt lặng > liền mạch. → `experts/P4/dem/N1118_TEPDAI_PHAN_LOAI.md`.

Ghi chú phạm vi: BRIEF liệt «X1 + dữ liệu cào / HN / TR» là đã đóng — đó là đo trên natvi với âm MUSAN; vòng này nhắm loại gai giả tệp dài (khác loại âm, khác thước), Long duyệt 18/11.

### 9.3 Bước 3 — học lại thành viên X1 (đang xếp)

**Vì sao X1 trước, chưa đụng nền verify:** phân rã §8.3 cho thấy X1-x là thành viên «sai chiều» mạnh nhất (z 5,3 ở gai giả vs 3,1 ở mối xoá). X1 có sẵn đường học + suy + ghép (x1c / h6ft) và chấm lại ở chế độ sản phẩm chỉ cần cửa sổ tại các đỉnh đã lưu (rẻ, CPU). Nền verify là chuỗi `arm_verify` / `cham_bo_moi` (đổi nền ⇒ phải chấm lại mọi bảng ứng viên natvi) — để sau nếu X1 không đủ.

Hạ tầng (đã kiểm):
- `tep_dai/x1m.py`: `hs` (hằng số z H6 cho x1x / x1g mới — phép thử: với X1 gốc tái lập ĐÚNG `hang_so.json`, |Δ| = 0), `cham` (X1 mới tại các đỉnh `h6["D"]` đã lưu của tt.py — phép thử: X1 gốc tái lập h6 lưu sẵn, |Δ| = 0), `kiem`.
- `bao_kv.py` thêm bản `X1M` / `FBG_X1M` (biến `X1M_D`, `FT_NAT`). Phép thử: X1M với X1 gốc cho đúng từng ô của FTBE / FBG_FTBE (tepdai_dev_vi, yodas2).
- `tep_dai/x1c_fold.py` = bản sao `x1c.py`, thêm `fold_c.npy` (fold người nói cho hàng thêm ⇒ mô hình fold k không học mẫu của tệp cào fold k ⇒ chấm `p4_dd_tepdai_vi` vẫn OOF).
- `tep_dai/cong.py`: cổng §9.0, ghi `CONG_*` = `qua` | `dung <lý do>`; bộ `p4_dd_*` (dev hợp lệ) báo riêng, không vào cổng.

**V1 = X1HN** (âm = cửa sổ 2 s tại gai giả thật, chưa cần tên nguyên nhân): mọi đỉnh cột xoá FTBE ≥ 0,3 trên tệp thật `p4_dd_tepdai_vi`, ×3 lệch khung {−2, 0, +2}, nhãn ghép = xoá = 0, fold = fold người nói (`tep_dai/am_hn.py`). Chuỗi:
- `9l_30_x1hn_am` (CPU, DEP bước 1) → `cache/n1118_nen_cuc_bo/x1hn/`
- `9l_31…35_x1hn_f0…f4` (GPU 2,9 GB, xích lần lượt) → `x1hn/m_f*.pt`, `pred_f*.npy`
- `9l_36_x1hn_suy` (GPU) → `x1hn/h6i8/pred_f*.npy`
- `9l_37_x1hn_sang` (CPU): `x1m hs` + `x1m cham` (18 bộ + dieukien gốc + dd) → `h6ft.py` (FTBE, X1 mới) seed vft4v → `oof/h6x1hn_vft4v.pkl` → `ghep_thu p4_nc_x1hn_vft4v_ns005` (cột 0 `fbgm3_vft4v`) → `bao_kv` (FBG_FTBE / FBG_X1M / FTBE / X1M) → `cong.py` 1 seed → `CONG_x1hn_1`
- `9l_38_x1hn_xn3` (CPU): chỉ khi `CONG_x1hn_1 = qua` → seed vft4vs1 / vft4vs2 → cổng 3 seed `CONG_x1hn_3` + `tc.py` → `experts/P4/dem/N1118_X1HN.md` (trượt sàng lọc → chép bảng 1 seed vào đó, dừng).

**V2 = X1TH, âm tổng hợp đúng loại** (kiểu TR), `tep_dai/am_tong_hop.py`: CHỌN TỰ ĐỘNG loại từ bảng phân loại bước 2 = nguyên nhân có nhiều đỉnh ≥ 0,5 nhất mà tỉ lệ ở đỉnh / tỉ lệ ở mốc ngẫu nhiên ≥ 1,5 (luật đặt trước, ghi ở đây trước khi có bảng). Tổng hợp 2 500 cửa sổ trên tệp thật cào (hai đoạn luôn cùng fold người nói):
- `doi_nguoi_noi`: đoạn A (kết ở chỗ lặng) + lặng 0,08–0,4 s (tiếng nền = khung 20 ms êm nhất của A) + đoạn B tệp KHÁC kênh, chuẩn âm lượng ±6 dB;
- `nhac`: chèn nhạc MUSAN (`data/musan_nhac_noi`, cột dùng = 1, CC BY / BY-SA) mép đầu HOẶC cuối đột ngột giữa lời, −12…+3 dB, fade 5–30 ms;
- `dot_ngot`: như TR (MUSAN noise CC BY 4.0, hệ số đỉnh ≥ 4, 0,08–0,35 s, +0…+12 dB);
- `ngat_lang` / `lien_mach` / `cuoi_vo_tay`: KHÔNG tổng hợp (hai loại đầu trùng dạng mẫu dương — cắt ở chỗ lặng / cắt trong lời; không có nguồn tiếng cười hợp lệ) ⇒ ghi `x1th/KHONG_AP_DUNG`, mọi job V2 sau thoát 0.

Chuỗi V2 (GPU xích SAU V1 — 1 job GPU / lần): `9l_40_x1th_am` (DEP 9l_20) → `9l_41…45_x1th_f0…f4` (DEP 9l_40 + job GPU trước) → `9l_46_x1th_suy` → `9l_47_x1th_sang` (`CONG_x1th_1`) → `9l_48_x1th_xn3` (chỉ khi qua; `CONG_x1th_3`, `experts/P4/dem/N1118_X1TH.md`).

Smoke đã chạy: `am_hn.py` trên dữ liệu chấm dở (21 cửa sổ / 3 tệp, fold đúng), `am_tong_hop.py` cả 3 loại (6 cửa sổ mỗi loại), `cong.py` (ref vs ref → tụt 0, trượt đúng ở vế «+8 điểm»), `phan_loai.py` (3 tệp). Chưa smoke: `x1c_fold.py hoc` (GPU; chỉ khác `x1c.py` ở dòng fold).

Cache: mỗi biến thể ≈ 1,3 GB (5 mô hình X1 × 258 MB) + nhỏ ⇒ tổng < 3 GB. Không xoá dữ liệu khác.

Chạy tay: lệnh nguyên văn trong `experts/P4/dem/hang/{cho,xong}/9l_3*.job` (biến `HN_D`, `Q03X1_CD`, `X1M_D`, `FT_NAT` ghi trong job).
