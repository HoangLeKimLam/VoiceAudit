# N1111 q09 — kiểm rò người nói (ECAPA speechbrain/spkrec-ecapa-voxceleb, Apache-2.0; CPU 1 luồng; job tự ghi)

natvi: 738 tệp / 128 id · ngoài: 2229 tệp. Cắt ≤ 8 s giữa tệp; bỏ tệp < 1,5 s.

## 1. Hiệu chuẩn ngưỡng cos (cặp khác id = khác người, theo id thật)

| tập | tệp | cặp cùng id | ngưỡng FAR 1 % | FAR 0,1 % | TPR cùng id @1 % | @0,1 % |
|---|---|---|---|---|---|---|
| CV vi (client_id) | 487 | 383 | 0.474 | 0.581 | 0.73 | 0.44 |
| natvi không VSS (id; cặp khác id có thể chứa chính chỗ rò) | 726 | 1781 | 0.527 | 0.621 | 0.79 | 0.72 |

Dùng ngưỡng CV: τ1 = 0.474 (FAR 1 %), τ01 = 0.581 (FAR 0,1 %).

## 2. FOSD / VLSP: tệp chấm `p4_that_ngoai_*` trùng giọng tệp học (`p4_hoc_am_ngoai`; `p4_hoc_ft3` lấy host từ đây)

τN = phân vị cos cặp khác người CV ở 1 − 0,01 / N_học (hiệu chỉnh so sánh bội: kỳ vọng ≤ 0,01 trùng giả mỗi tệp chấm).

| nguồn | tệp chấm | N học | τN | max cos TB | ≥ τN (kỳ vọng giả ≈ 1 %) | ≥ τ01 (kỳ vọng giả ≈ 1 − 0,999^N) | tệp học bị trùng ≥ τN | cặp học–học khác «người», khác fold, ≥ τN |
|---|---|---|---|---|---|---|---|---|
| vlsp | 150 | 700 | 0.770 | 0.770 | 96 (64%) | 137 (91%; giả ≈ 50%) | 189 / 700 | 1458 / 244650 |
| fosd | 150 | 597 | 0.767 | 0.624 | 23 (15%) | 94 (63%; giả ≈ 45%) | 11 / 597 | 293 / 177906 |
| cvvi | 150 | 339 | 0.754 | 0.486 | 1 (1%) | 16 (11%; giả ≈ 29%) | 1 / 339 | 2 / 57291 |

Đọc: cv (client_id thật, E4 đã loại câu trùng) là đối chứng — tỉ lệ ≥ τ01 của vlsp / fosd vượt cv bao nhiêu thì đó là phần rò do «người = tệp».

## 3. natvi: cặp id KHÁC nhau mà cùng giọng (trung vị cos mọi cặp tệp ≥ τ01)

6 cặp; 5 cặp khác fold ⇒ gắn cờ 10 id.

| trung vị cos | id 1 | id 2 | cos tâm | fold 1 / 2 |
|---|---|---|---|---|
| 0.636 | vox:id00036 | vox:id00100 | 0.696 | 3 / 2 ⚠ |
| 0.606 | celeb:id00882 | celeb:id00888 | 0.663 | 4 / 3 ⚠ |
| 0.600 | celeb:id00926 | celeb:id00938 | 0.684 | 4 / 0 ⚠ |
| 0.590 | vsasv:id00408 | vsasv:id01138 | 0.654 | 0 / 3 ⚠ |
| 0.587 | celeb:id00911 | vox:id00040 | 0.666 | 3 / 2 ⚠ |
| 0.585 | celeb:id00926 | vox:id00085 | 0.690 | 4 / 4 |

Cặp cùng nguồn (celeb–celeb, vox–vox) có thể là nhãn trùng của kho gốc; cặp khác nguồn (celeb–vox) là cùng người nổi tiếng ở hai kho.

## 4. Bước C (phần làm được không cần tập khoá): YouTube ngoài ↔ người natvi

τC = 0.760 = phân vị cos tệp natvi ↔ tâm id KHÁC ở 1 − 0,01 / 128 (kỳ vọng ≤ 1 % trùng giả mỗi tệp).

| bộ | tệp | ≥ τC với tâm một id natvi | id natvi trùng |
|---|---|---|---|
| p4_that_ngoai_yodas2 | 135 | 0 (0%) |  |
| p4_hoc_tepdai_vi | 8 | 0 (0%) |  |

Đối chiếu YODAS ↔ tập khoá (kênh cào crc32 % 5 == 0, người mới celeb / vox) KHÔNG làm: luật cấm dùng bản ghi `meta.lockbox` ⇒ P0 chạy cùng mã với `--nat` thay bằng embedding tập khoá.

## 5. Tác động lên OOF 7a vi (b) @ 0,5 % (Ctx9 trong bộ nhớ, ngưỡng (b) giữ nguyên, không tính lại)

| tag | 7a vi (b) đủ | 7a bỏ người gắn cờ | Δ | 7a riêng nhóm gắn cờ | tệp gắn cờ (sửa / thật) | vu oan thật gắn cờ |
|---|---|---|---|---|---|---|
| gt_p4_vft4v_ns005 | 0.706 | 0.696 | -0.010 | 0.810 | 173 / 27 | 0 |
| gt_p4_vft4vs1_ns005 | 0.701 | 0.689 | -0.012 | 0.828 | 173 / 27 | 0 |
| gt_p4_vft4vs2_ns005 | 0.684 | 0.676 | -0.008 | 0.769 | 173 / 27 | 0 |
| gt_p4_m01_nen_vi_vft4v_ns005 | 0.743 | 0.733 | -0.009 | 0.847 | 173 / 27 | 0 |
| gt_p4_m01_nen_vi_vft4vs1_ns005 | 0.749 | 0.741 | -0.009 | 0.847 | 173 / 27 | 0 |
| gt_p4_m01_nen_vi_vft4vs2_ns005 | 0.733 | 0.725 | -0.008 | 0.820 | 173 / 27 | 0 |
