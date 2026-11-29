# N1118 — giải phẫu 11g en: FBGM3_FTBE3 (A) vs FBGME3_FTBE3 (B)

Thước cuối (higher + tách xoá, A2X @ 0,5 %, en = naten), mẫu số như req_check (bỏ tệp Constraint 04). Thao tác ghép en có dòng giao (IoU > 0) với dòng ghép:
(i) cả A và B · (ii) chỉ B · (iii) chỉ A. 11g = TB IoU trên thao tác có giao. Luật kết luận đặt trước: phần Δ do nhóm (i) = n_i·(TB_B(i) − TB_A(i)) / n_B; nếu |phần (i)| ≥ 50 % |Δ| → lệch mép, ngược lại → chọn mẫu.

| seed | 11g A → B (Δ) | n A / n B | (i) n · TB A → TB B | (ii) n · TB B | (iii) n · TB A | phần Δ do (i) | phần còn lại (chọn mẫu) | (ii) dài TB s · (i) dài TB s |
|---|---|---|---|---|---|---|---|---|
| vft4v | 0.8613 → 0.8590 (-0.0023) | 884 / 903 | 881 · 0.8620 → 0.8638 | 22 · 0.6670 | 3 · 0.6727 | +0.0018 | -0.0041 | 1.03 · 1.03 |
| vft4vs1 | 0.8660 → 0.8532 (-0.0129) | 856 / 897 | 854 · 0.8658 → 0.8675 | 43 · 0.5678 | 2 · 0.9799 | +0.0017 | -0.0145 | 1.25 · 1.02 |
| vft4vs2 | 0.8523 → 0.8474 (-0.0048) | 876 / 911 | 874 · 0.8531 → 0.8563 | 37 · 0.6366 | 2 · 0.4978 | +0.0031 | -0.0080 | 1.16 · 1.04 |

Tổng 3 seed: phần (i) +0.0022, phần còn lại -0.0089 (TB / seed) ⇒ **nguyên nhân chính: chọn mẫu**

