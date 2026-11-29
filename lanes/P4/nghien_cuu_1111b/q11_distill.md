# q11_distill — chưng cất bag seed thành 1 học trò / kiến trúc (P4, 12/11)

## 1. Công thức (ĐẶT TRƯỚC, ghi 12/11 12:20, trước mọi số học trò)
- Thầy: 3 seed có sẵn s0 / s1 / s2 (`m{,_s1,_s2}_f<f>.pt`) cho cả whisper A1 (`a1.py`) và Zipformer A2 (`a2z.py`).
- Không rò: thầy fold f (học trên fold ≠ f) suy luận trên ứng viên tập học fold f (fold ≠ f); chỉ các dòng đó đổi nhãn. Dòng fold f giữ nhãn cứng, chỉ để in AUC cuối.
- Nhãn mềm: `y* = α·y + (1−α)·TB_s σ(z_s / T)`, **α = 0,5, T = 2**. Học trò học BCE-with-logits trên `y*` (cùng vòng học `hoc` của a1 / a2z, thay `ung.pkl` bằng bảng có `y` mềm).
- Học trò: **seed 0**, siêu tham số y như thầy (A1: 3 epoch, bs 64, lr 2e-5; A2: 3 epoch, bs 32, lr 5e-5) ⇒ so cặp với s0 chỉ khác nhãn.
- Không chỉnh α / T sau khi có số.
- Bước 0 «bag» = bag2 (arm đang thay); bag3 chỉ báo.
- Kiến trúc trượt bước 0: thành viên đó giữ bag2 trong ZW(distill).

## 2. Cổng (CONTEXT #215, không đổi)
- Bước 0 (fold 0, đo như cổng A-0: vi, bỏ thật∧VSS, đỉnh vft4v): AUC học trò ≥ (AUC s0 + AUC bag2) / 2.
- Cổng nhận: xem `experts/P4/dem/N1112_DISTILL.md`.

## 3. Mã / job
- `experts/P4/n1111/q11_distill/dst.py` (nhan / buoc0 / bao), `run_dst.sh` (gộp zipwh → chồng → ghep_thu 3 seed → bao).
- Cache nhãn mềm: `experts/P4/cache/n1111_q11_distill/<kt>_f<f>/`; dự đoán học trò: `pred_dst_f<f>.npy` trong cache A1 / a2z.

## 4. Smoke + bước 0 (12/11)
- Thầy trên tập học của chính mình đã thuộc bài: AUC thầy trên dòng học fold 0 = 0,997–0,998 (cả A1 và Zip), corr logit giữa seed 0,97 (A1) / 0,96 (Zip); y* dương TB 0,95, âm TB 0,03; chỉ 0,75 % dòng có |y* − y| > 0,25 ⇒ công thức thực chất ≈ làm mềm nhãn + chút thứ hạng của thầy.
- Bước 0 (fold 0, n 7883, dương 1996): A1 học trò 0,8504 vs ngưỡng 0,8498 (s0 0,8471, bag2 0,8525; s1 0,8462, s2 0,8517) ⇒ ĐẠT sát nút, vẫn trong dải 1 seed (s2 một mình 0,8517). Zip học trò 0,8668 vs ngưỡng 0,8599 (s0 0,8577, bag2 0,8622, bag3 0,8689) ⇒ ĐẠT rõ, hơn mọi seed đơn và bag2.
- Cả hai qua ⇒ 5 fold đã xếp (`20_q11_*`, `21_q11_cham`).

## 5. Cổng nhận (12/11 14:09) — BẠI

**AUC ứng viên vi OOF (chỉ báo, nền vft4v, vi bỏ thật ∧ VSS, n 12 667; fold 1–4 n 4 784):**

| kiến trúc | phạm vi | s0 | s1 | s2 | bag2 | bag3 | dst |
|---|---|---|---|---|---|---|---|
| A1 | 5 fold | 0.8482 | 0.8488 | 0.8516 | 0.8541 | 0.8567 | 0.8535 |
| A1 | fold 1–4 | 0.8658 | 0.8664 | 0.8685 | 0.8716 | 0.8736 | 0.8702 |
| Zip | 5 fold | 0.8561 | 0.8491 | 0.8620 | 0.8623 | 0.8689 | 0.8639 |
| Zip | fold 1–4 | 0.8634 | 0.8664 | 0.8756 | 0.8746 | 0.8811 | 0.8704 |

**Kết luận:** BẠI ở 1/6 mục: Req 10 ghép vi TB 0,6772 so với bag2 0,6847 (Δ −0,0075, cổng −0,005), do vft4v −0,0124 và vft4vs1 −0,0158 (SE ≈ 0,006), vft4vs2 +0,0056. 7a vi TB bằng nhau (0,801 vs 0,801), vu oan bằng nhau (13 vs 13), 7b +0,0025, en y nguyên. Ở mức thành viên, học trò ≈ bag2 trên 5 fold (A1 −0,0006, Zip +0,0016) nhưng thua bag2 ở fold 1–4 (−0,0014 / −0,0042), nơi thầy học trên nhiều dữ liệu hơn và thuộc bài hơn. Lý do: AUC của thầy trên tập học đạt 0,998, nên nhãn mềm gần như trùng nhãn cứng (chỉ 0,75 % dòng lệch > 0,25). Muốn chưng cất có tác dụng thì cần nhãn mềm out-of-fold lồng trong (thầy học trên fold ≠ f, g; suy luận fold g), tốn khoảng 4× GPU thầy. Đây chưa phải cổng.

- RTF: học trò = 1 seed / kiến trúc ⇒ như s0, tiết kiệm ≈ 0,0116 cpu-s/s (4 nhân) so với bag2; không dùng được vì trượt Req 10 vi.
- Sự cố hàng đợi: Zip f1/f3 OOM lúc eval (bs 128, VRAM thật ≈ 3,9 GiB theo nvidia-smi > khai 3113) khi 3 job Zip + process ngoài chạy cùng lúc; f3 chạy lại khai 4000 MiB. Khuyến nghị khai a2z hoc = 4000.
