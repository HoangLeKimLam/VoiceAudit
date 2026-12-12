# BAO A4T — lưới có kiểu (06/12 tối)

Luồng A4T (HUONG_FABLE_0612 mục A4). Mã: `experts/P4/n1206/a4t/a4t.py`. Báo cáo: `experts/P4/dem/N1206_A4T.md`.

## 1. Cổng định giá (đặt sẵn trong phần giao việc, không đổi)

(b-cả-hai-mép): số thao tác ghép vi đang SÓT trên MULCQG_DU (thước cuối, A2X + A1R) mà CẢ HAI mép (≤ 0,5 s) đều có đỉnh lưới riêng (z − Z0 > 0, trước bo_ghep), TB ≥ 30 / nền. Dưới 30 ⇒ đóng luồng, không chạy thước cuối.

## 2. Kết quả định giá (job `9f_a4t_01_dinh_gia`, 19:25)

| nền | sót, cả hai mép có đỉnh | sót, một đỉnh phủ cả hai mép | sót, một mép | ghép sót / tổng |
|---|---|---|---|---|
| vft4v | 16 | 14 | 21 | 175 / 885 |
| vft4vs1 | 18 | 20 | 23 | 193 / 885 |
| vft4vs2 | 20 | 16 | 23 | 190 / 885 |
| **TB** | **18,0** | 16,7 | 22,3 | 186,0 |

**18,0 < 30 ⇒ cổng định giá TRƯỢT ⇒ đóng luồng.** Không dựng `h6w6b2m3mulcqt_<s>` / `fbgme3t_<s>`, không chạy thước cuối, không xếp job 9f_a4t_10…12.

## 3. Luật CẶP (đã viết, chưa từng chạy — ghi lại để phiên chính biết bản nào bị đóng)

Áp riêng vi, trên tập lưới (natvi gốc không VSS), theo từng nền s:

1. Đỉnh: với mỗi ứng viên H6 t (`cache/n1113_h6i8/ung.pkl` của cây DU), d = argmax cột xoá nền `h6w6b2m3_<s>`[:, 1] trong t ± 2 khung; z(d) = max z lưới 4 giả thuyết (`cache/n1205_luoimu`) trong d·0,02 ± 0,5 s. Đỉnh lưới = d có z(d) > Z0 (Z0 theo fold = p99 z cục bộ tại ứng viên tệp thật fold khác, như MULCQG: 4,25 / 4,25 / 4,29 / 4,25 / 3,94).
2. Cặp: xếp đỉnh lưới theo thời gian; trái → phải, đỉnh chưa dùng ghép với đỉnh lưới KẾ TIẾP nếu (d2 − d1)·0,02 ∈ [dmin, dmax] của fold tệp; [dmin, dmax] = phân vị 1 % / 99 % độ dài đoạn ghép thật (tập lưới) của các fold khác = (0,080, 2,975) / (0,074, 3,016) / (0,080, 3,037) / (0,070, 2,996) / (0,074, 3,037) s.
3. Mỗi cặp: add = λ·max(0, min(z1, z2) − Z0), λ = 1, cộng vào logit cột GHÉP `fbgme3_<s>`[:, 0] tại argmax cột ghép trong d1 ± 2 khung VÀ trong d2 ± 2 khung (`cuc_bo.cong`, 2 khung kề nhân tỉ lệ). Chỉnh kỹ thuật so gợi ý «đỉnh cột ghép giữa hai đỉnh»: cột ghép là xác suất MỐC, nhãn ở hai mép đoạn ghép (`detect.joints`/`labels`), giải mã ghép cặp hai đỉnh ghép ≤ 5 s thành một dòng đoạn. Không cộng cột xoá tại d1, d2.
4. Đỉnh lẻ: y như MULCQG (bỏ nếu cột ghép bound nền ± 0,5 s ≥ ngưỡng b0 thước cuối, không thì cộng max(0, z − Z0) vào cột xoá).

Hàm: `a4t.dinh`, `a4t.cap`, `a4t.dung`. Không có bản phụ.

## 4. Cổng nhận (đặt sẵn trong phần giao việc — không dùng vì không chạy thước cuối)

G1 tệp thật vi (vg + v03, tổng 3 nền) ≤ DU + 1, en không đổi; G2 7b vi ≥ MULCQG_DU + 0,010; G3 7a vi, 10g vi ≥ DU − 0,005; G4 mọi chỉ số en ≥ DU − 0,005.
