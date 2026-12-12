# BAO A4N — gán loại ghép / xoá cho bằng chứng lưới theo BIÊN so với ngưỡng kênh (06/12 tối)

Luồng A4N. Mã: `experts/P4/n1206/a4n/a4n.py`. Báo cáo: `experts/P4/dem/N1206_A4N.md`. Ghi lúc 21:41, TRƯỚC mọi phép đo của luồng (kể cả định giá).

## 1. Bản chính MULCQN (khoá)

Chỉ vi (`ctx.lang == "vi"`), tệp có z lưới (`cache/n1205_luoimu`), từng nền s ∈ {vft4v, vft4vs1, vft4vs2}, trong cây VA_i8du.

1. Sự kiện: với mỗi ứng viên H6 t (`cache/n1113_h6i8/ung.pkl`), d = argmax `h6w6b2m3_<s>`[:, 1] trong t ± 2 khung (mỗi d tính một lần). z = max z lưới 4 giả thuyết trong d·DT ± 0,5 s. Sự kiện nếu z > Z0 (Z0 theo fold = p99 z cục bộ tại ứng viên tệp thật fold khác, đúng MULCQG). Tất cả TRƯỚC `bo_ghep`.
2. b0, b1 = ngưỡng kênh ghép / xoá thước cuối (phân vị higher, @ 0,5 %, tệp thật cùng ngôn ngữ ở các fold KHÁC, bỏ VSS) của (vi, fold tệp), trên bound nền DU `gt_p4_w6b2m3_<s>_ns005` (`Ctx9.th("b0"/"b1", mb[:, 0/1], 0.005)`).
3. m_x = logit(`h6w6b2m3_<s>`[d, 1]) − logit(b1). m_g = logit(max `fbgme3_<s>`[d − 25 … d + 25, 0]) − logit(b0) (cửa sổ ± 0,5 s, như `bo_ghep`). e = argmax cột ghép trong cửa sổ đó.
4. m_g > m_x: cộng λ·max(0, z − Z0), λ = 1, vào logit `fbgme3_<s>`[e, 0] (`cuc_bo.cong`: 2 khung kề nhân tỉ lệ). Không cộng cột xoá.
5. Ngược lại: y như MULCQG. Cột ghép bound nền ± 0,5 s ≥ b0 ⇒ bỏ (`bo_ghep`). Không thì cộng λ·max(0, z − Z0) vào logit cột xoá tại d.

Ra: `oof/h6w6b2m3mulcqn_<s>.pkl`, `oof/fbgme3n_<s>.pkl`, bound `gt_p4_w6b2m3mulcqn_<s>_ns005` (`gt p4_w6b2m3mulcqn_<s>_ns005 fbgme3n:0 h6w6b2m3mulcqn:1`). A1R học lại trên bound mới. Không có bản phụ, không quét tham số.

## 2. Cổng định giá (đặt sẵn trong phần giao việc, không đổi)

Trên các sự kiện mục 1 (trước bo_ghep), vi (b) không VSS, tập lưới, từng nền. «Sót / bắt» = thao tác ghép không / có dòng ghép seg_match trên MULCQG_DU (thước cuối, A2X + A1R). Nhóm KHÔNG loại trừ nhau (một sự kiện có thể vừa (a) vừa (b)); (e) = không thuộc (a)–(d). Khoảng cách: (d + 0,5)·DT tới mép / mối ≤ 0,5 s.

- (a) mép thao tác ghép đang SÓT, (b) mối xoá thật, (c) mép ghép đã bắt, (d) tệp thật, (e) còn lại.
- **QUA khi:** TB 3 nền tỉ lệ m_g > m_x ở (a) ≥ 70 % VÀ TB 3 nền tỉ lệ m_x ≥ m_g ở (b) ≥ 90 %. Trượt ⇒ đóng luồng, không chạy thước cuối.

## 3. Cổng nhận (đặt sẵn, A2X + A1R, thước cuối, TB 3 nền)

- G1: tệp thật vi bị báo (vg + v03, tổng 3 nền) ≤ nền DU + 1 (nền 31 ⇒ ≤ 32).
- G2: 7b vi ≥ MULCQG_DU + 0,010 (MULCQG_DU 0,5340 ⇒ ≥ 0,5440).
- G3: 7a vi ≥ nền DU (0,8238) VÀ 10g vi ≥ nền DU + 0,005 (0,7311 ⇒ ≥ 0,7361).
- G4: mọi chỉ số en (7a, 7b, 10g, 10x, 11g) ≥ nền DU − 0,005 (en không bị áp, phải bằng nền).
- Qua G1, G3, G4, trượt G2 mà 7b vi ≥ MULCQG_DU ⇒ ghi «lãi ở ghép, ngang ở xoá», không tự nhận.

## 4. Số đã thấy trước khi đặt cổng

Chỉ số đã có trong N1206_A4T.md / LUAT_AGENT.md: MULCQG_DU thêm +67,7 dòng xoá sai / nền, +34,7 ở mép ghép sót; 186 thao tác ghép sót / 885; nền DU và MULCQG_DU như LUAT_AGENT §4. Chưa thấy số m_g, m_x nào.

## 5. Kết quả định giá

Job `9f_a4n_01_dinh_gia` chạy 21:42–21:47. Số thô: `experts/P4/cache/n1206_a4n/dinh_gia.md`.

| nhóm | vft4v | vft4vs1 | vft4vs2 | TB |
|---|---|---|---|---|
| (a) mép ghép sót: m_g > m_x | 25 / 70 | 36 / 82 | 36 / 84 | **0,408** |
| (b) mối xoá thật: m_x ≥ m_g | 162 / 214 | 174 / 216 | 178 / 213 | **0,799** |

**(a) 0,408 < 0,70 và (b) 0,799 < 0,90 ⇒ cổng định giá TRƯỢT ⇒ đóng luồng.**

Không dựng MULCQN, không chạy thước cuối. Các job 02–04 tự thoát (rc 0, ghi «cong dinh gia TRUOT»). Chi tiết: `experts/P4/dem/N1206_A4N.md`.
