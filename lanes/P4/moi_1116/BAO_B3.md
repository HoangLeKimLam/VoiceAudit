# B3 — W6B2 gộp 3 seed LoRA (giảm dao động theo seed)

Long, 21/11 09:30: «Đi tiếp từ B2 đi, tầm 2 đến 3 seed». Viết 21/11 09:40, **TRƯỚC khi có số**.

## Vì sao
B2 (W6B2, LoRA seed 0) — CONTEXT #383, #385:
- bộ thực tế: vu oan en về đúng mức ứng viên (catlang_B 2/23, ICSI 4/100, gộp 2,1 %) mà vẫn bắt thêm xoá en +60 / 901;
- natvi trượt sát: 7b en 0,668 (hụt «≥ W6 − 0,01» 0,0014), ổn định bootstrap gộp P(Δ>0) 0,84;
- 2 ô bắt tụt ở bộ thực tế (vangtruoc en xoá 9 → 6 / 33, whatsapp vi xoá 10 → 8 / 40).
Giả thuyết: phần hụt natvi + 2 ô tụt là nhiễu học lại LoRA (1 seed). Gộp 3 seed LoRA làm một thành viên sẽ giảm nhiễu đó.

## Cách làm
- Học thêm W6B2 với `FT_SEED=1` và `FT_SEED=2` (cấu hình, bảng học `tam_b2.pkl`, fold y hệt seed 0), 5 fold mỗi seed.
- **Bản chính W6B2M3:** cột ft = TRUNG BÌNH logit của 3 seed LoRA (OOF natvi và điểm dày bộ thực tế), coi là MỘT thành viên mới tag `_w6b2m3` (hằng số z tính lại từ OOF trung bình). Dùng cho cả 3 nền.
- Bản phụ W6B2BE3 (chỉ báo): mỗi nền ghép một seed LoRA (vft4v ↔ seed 0, vft4vs1 ↔ seed 1, vft4vs2 ↔ seed 2), như FTBE3.

## Cổng đặt trước (W6B2M3 so ứng viên FBGME3_FTBE3) — giống hệt cổng B2

Natvi (thước cuối, 3 nền):
1. 7b en TB ≥ ứng viên + 0,02 **và** ≥ W6 − 0,01.
2. 7a vi, 7a en ≥ −0,005.
3. Vu oan vi, en (vg + v03, tổng 3 nền) ≤ +1.
4. Ổn định: bootstrap gộp 3 nền cột xoá en P(Δ>0) ≥ 0,90.

Bộ thực tế (bao_kv, nền vft4v, so FBGE_FTBE ứng viên):
5. catlang_B en vu oan ≤ 3 / 23; ICSI en vu oan ≤ 5 / 100.
6. Gộp: xoá en tăng (kiểm dấu theo ô p ≤ 0,05); vu oan mỗi ngôn ngữ tăng ≤ 1 điểm % và ≤ 3 %.
7. Không ô bắt nào tụt > 2 điểm % và > 1 tệp.

Qua cả 7 ⇒ đề nghị Long nhận W6B2M3. Trượt ⇒ ghi lại, không chỉnh cổng. Bộ thực tế chạy dù natvi trượt (chẩn đoán), nhưng chỉ «nhận» khi qua cả 7.

## Ghi chú luật
- Long cho phép 2–3 seed cho B3 (21/11). Đây là thành viên gộp 3 seed của sản phẩm, không phải seed xác nhận cho W6B2 một seed.
