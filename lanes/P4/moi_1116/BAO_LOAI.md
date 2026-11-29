# LOAI — đầu phân loại «mối xoá ↔ mép ghép» bằng LoRA trên ÂM THANH (không phải trên điểm)

Viết 22/11 ~09:29, **TRƯỚC khi học**. Long 22/11: «research nhiều hướng vào».

## Vì sao (giải phẫu ứng viên FBGME3_W6B2M3, 22/11, `cache/n1118_giai_phau/nat_gt_p4_w6b2m3_*`)

- Dòng xoá sai của 7b gần như chỉ có một loại: **dòng xoá đặt trên mép GHÉP** — vi 51 / 58 dòng sai, en 101 / 109 dòng sai mỗi nền (tệp thật chỉ 4). Bỏ hết loại này (giữ nguyên số bắt): 7b en 0,678 → ≈ 0,76, 7b vi 0,469 → ≈ 0,51.
- LoRA xoá (OOF `_w6b2m3`, hàng nhóm a) tách mối xoá khỏi tệp THẬT rất tốt (AUC vi 0,956, en 0,982) nhưng tách khỏi **mép ghép** kém: AUC vi 0,868, en 0,861; ở 5 % mép ghép lọt, chỉ giữ 50 % (vi) / 40 % (en) mối xoá.
- Bảng học hiện có chỉ chứa mép ghép khi nó là ứng viên H6 (~1 000 hàng / ngôn ngữ, 3 % bảng).
- Đã đóng: D1 (#340–#341) = HGB trên ĐIỂM của hai cột (AUC 0,82–0,86 ở cặp «cùng cao»), lãi +0,034 trên nền đã xem co còn +0,005 trên nền chưa xem. Khác ở đây: học trực tiếp trên âm thanh (đoạn 6 s thấy cả mép thứ hai của đoạn ghép), mọi mốc sửa thật, không qua điểm.

## Bước 1 — thăm dò khả năng tách (cổng dừng)

- Bảng `cache/n1122_loai/tam_loai.pkl` (`experts/P4/n1122/loai/bang.py`): mọi mốc sửa thật của tệp gốc natvi / naten: mối xoá y = 1 (1 498), mép ghép y = 0 (5 246); không có tệp thật; fold theo người.
- Học: `ssl_ft8.py hoc --tag _loai --ep 4` với cấu hình W6 (`FT8_K=6 FT8_DOAN=6 FT8_TAM=0.75 FT8_ONLINE=1`), 1 seed, 5 fold. 4 epoch vì bảng nhỏ (≈ 170 bước / epoch); khai trước, không quét.
- **Cổng dừng (OOF 5 fold, khai trước):** AUC xoá vs mép ghép ≥ **0,93** ở CẢ vi (bỏ VSS) và en. Trượt ⇒ đóng hướng (mô hình âm thanh cũng không tách được ⇒ loại là thông tin ở mức cấu trúc cặp mép, không ở mức mối).
- Báo thêm (không vào cổng): AUC trên đúng các hàng mà cột ứng viên đang ra dòng (dòng xoá đúng vs dòng xoá ở mép ghép, từ giải phẫu).

## Bước 2 — chỉ khi qua bước 1 (khai dạng trước khi xem số thước cuối)

Chấm dày đầu LOAI trên tệp gốc (như `dn.py`), r = σ(logit LOAI) tại đỉnh cột xoá. Cột xoá mới = cột × min(1, 2r) trong ±7 khung quanh mỗi đỉnh (đúng dạng «chỉ hạ cột 1» của D1; cột 0 không đụng). Áp lên cột ứng viên (`h6w6b2m3_<s>`) → bản **W6B2M3L**.
Cổng natvi (thước cuối, TB 3 nền, so ứng viên): 7b vi ≥ +0,02 **hoặc** 7b en ≥ +0,02, ngôn ngữ kia ≥ −0,01; 7a / 10g / 11g ≥ −0,005; vu oan ≤ +1 / ngôn ngữ; bootstrap gộp không áp dụng (lãi là độ chính xác) ⇒ thay bằng: lãi 7b cùng dấu ở cả 3 nền. Bộ thực tế: mục 5–7 của `BAO_B3.md`.

## Kết quả bước 1 (22/11 14:40): **QUA**

AUC OOF 5 fold (mối xoá vs mép ghép, mọi mốc sửa thật): **vi (bỏ VSS) 0,935** (fold 0,949 / 0,933 / 0,926 / 0,948 / 0,929), vi VSS 0,937, **en 0,950** (0,941–0,960). Cùng các mốc, điểm dày LoRA xoá W6B2 hiện có (max ±60 ms) chỉ tách được 0,715 (vi) / 0,826 (en). (Chỉ số «AUC (a) vi» in trong log học là nan vì bảng không có tệp thật — bỏ qua.)
⇒ Chạy bước 2 đúng như khai: `9d_20` chấm dày `_loai` 9 010 tệp → `9d_21` W6B2M3L natvi + cổng (`experts/P4/n1122/loai/ap.py`) → nếu QUA: `9d_22` chấm dày 18 bộ thực tế → `9d_23` bộ thực tế + cổng (`loai_tt.py`, `dm_tt.py cong`).

## Kết quả bước 2 — natvi (22/11 ~18:30, `experts/P4/dem/N1122_LOAI_TC.md`): **TRƯỢT**

7b vi **−0,0396** (0,4695 → 0,4299; cả 3 nền −0,036..−0,044), 7b en −0,0074, 10x vi −0,056 / en −0,064. 7a / 10g / 11g và vu oan giữ nguyên. Job bộ thực tế `9d_22`/`9d_23` huỷ (đưa sang `loi/`, DEP không bao giờ thoả).

Giải phẫu (TB mỗi nền): LOAI làm đúng việc được thiết kế: dòng xoá sai trên mép ghép vi **51 → 15,7**, en **101 → 43**. Nhưng nó cũng dập mối xoá thật: bắt đúng vi 171,7 → 143,7, en 334 → 300 (chuyển sang «không ứng viên» và «nhầm loại»).
**Vì sao lỗ dù AUC 0,935:** ở chế độ F1 mà FN ≫ FP, mỗi TP mất bằng (FP + N_thật) / TP lần một FP bớt được: vi (58 + 502) / 172 ≈ **3,3**, en (109 + 541) / 334 ≈ **1,9**. LOAI bớt 35 FP / mất 28 TP (tỉ lệ 1,3) ở vi và 58 / 34 (1,7) ở en, đều dưới hoà vốn. ⇒ Bộ lọc hạ FP chỉ có lời ở vi khi bỏ > 3 FP cho mỗi TP mất; ngưỡng r < 0,5 quá mạnh. Bản ngưỡng mềm hơn sẽ là lựa chọn sau khi xem số (phải xác nhận trên bộ thực tế) — chưa làm.

## RT «đổi loại dòng» — định giá 22/11 ~21:30 (trong mẫu, `experts/P4/n1122/rt/gia.py`): CHẾT, không dựng

Ý: mối xoá «nhầm loại» (vi 30, en 55 mỗi nền) là mối mà cột 0 đã vượt τ (z0 ≥ 1 ở 30 / 32 vi, 48 / 55 en) nhưng cột 1 dưới τ ⇒ ra dòng ghép ngắn. Dùng LOAI để đổi `via` dòng ghép → xoá.
Kết quả mô phỏng trên bản ghi ứng viên (TB 3 nền): tốt nhất «dài ≤ 1 s và min r ≥ 0,5»: 7b vi +0,001, en +0,013, đổi lại 10g vi −0,017, en −0,013. Các luật khác: 7b GIẢM, 10g −0,05..−0,56.
Vì sao: base rate. Dòng ghép trúng thao tác ghép thật 595 (vi) / 844 (en) so với 44 / 117 dòng tại mối xoá; 13–19 % dòng ghép thật có r ≥ 0,5 ở một mép ⇒ số dòng ghép thật bị đổi nhầm (≈ 100) lớn hơn số mối xoá cứu được (≈ 30).
