# N1112 DISTILL — chưng cất bag seed thành 1 học trò / kiến trúc (q11_distill, job tự ghi)

**Công thức (đặt trước 12/11 12:20, trước mọi số học trò):** thầy = s0 / s1 / s2 của whisper A1 và Zipformer A2. Thầy fold f (học trên fold ≠ f) suy luận trên ứng viên fold ≠ f; nhãn mềm `y* = 0,5·y + 0,5·TB_s σ(z_s / 2)` (α 0,5, T 2) chỉ trên dòng học; dòng fold f giữ nhãn cứng (chỉ để in AUC). Học trò seed 0, siêu tham số y như thầy, BCE-with-logits trên `y*`; gộp muộn zipwh y như bag (λ 0,5 mỗi thành viên). RTF = 1 seed / kiến trúc (như s0). Mã: `experts/P4/n1111/q11_distill/dst.py`, `run_dst.sh`. Ghi chú: `lanes/P4/nghien_cuu_1111b/q11_distill.md`.

**Bước 0 (đặt trước, CONTEXT #215):** fold 0, đo như cổng A-0 (vi, bỏ thật ∧ VSS, đỉnh vft4v): AUC học trò ≥ (AUC s0 + AUC bag2)/2; trượt ⇒ kiến trúc đó không chạy 5 fold (giữ bag2).
**Cổng nhận (đặt trước):** ZW(dst)+X0+W+X vs ZW(bag2)+X0+W+X, seed nền vft4v / vft4vs1 / vft4vs2 @ 0,5 %: 7a vi TB ≥ bag2 − 0,002; không seed 7a vi < bag2 cùng seed − 0,005; vu oan (b) ghép tổng 3 seed ≤ bag2 + 1; 7b vi TB ≥ bag2 − 0,01; Req 10 ghép vi / en TB ≥ bag2 − 0,005. Kèm dải 0,2 / 1 / 2 %.

## Bước 0 (fold 0, 12/11 12:22)

| kiến trúc | AUC s0 | AUC s1 | AUC s2 | AUC bag2 | AUC bag3 | AUC học trò | ngưỡng (s0+bag2)/2 | (chỉ báo) (s0+bag3)/2 | kết luận |
|---|---|---|---|---|---|---|---|---|---|
| a1 | 0.8471 | 0.8462 | 0.8517 | 0.8525 | 0.8557 | **0.8504** | 0.8498 | 0.8514 | ĐẠT |
| zip | 0.8577 | 0.8463 | 0.8610 | 0.8622 | 0.8689 | **0.8668** | 0.8599 | 0.8633 | ĐẠT |

n 7883 ứng viên (dương 1996). BUOC0_a1_OK BUOC0_zip_OK

## Cổng nhận @ 0,5 % (12/11 14:09)

Hai arm cùng giải mã A1 + A2X, chồng ZW+X0+W+X; chỉ thành viên gộp muộn vi (zipwh) khác: **bag2** = TB logit s0+s1; **dst** = học trò 1 seed / kiến trúc. vi = (b) không VSS, en = toàn bộ naten. Δ Req 10 ghép: SE bootstrap 2 000 theo tệp.

| seed | arm | lang | 7a | 7b | Req 10 ghép (Δ, SE, fold +/−) | Req 10 xoá | Req 11 ghép | vu oan ghép / 03 trên tệp thật |
|---|---|---|---|---|---|---|---|---|
| vft4v | bag2 | vi | 0.812 | 0.350 | 0.712 | 0.225 | 0.799 | 5 / 9 trên 570 |
| vft4v | dst | vi | 0.810 | 0.355 | 0.699 (-0.0124, 0.0063, 1/3) | 0.229 | 0.795 | 6 / 10 trên 570 |
| vft4v | bag2 | en | 0.863 | 0.486 | 0.813 | 0.349 | 0.853 | 6 / 10 trên 660 |
| vft4v | dst | en | 0.863 | 0.486 | 0.813 (+0.0000, 0.0000, 0/0) | 0.349 | 0.853 | 6 / 10 trên 660 |
| vft4vs1 | bag2 | vi | 0.799 | 0.342 | 0.690 | 0.219 | 0.812 | 4 / 8 trên 570 |
| vft4vs1 | dst | vi | 0.795 | 0.345 | 0.675 (-0.0158, 0.0064, 1/4) | 0.221 | 0.807 | 3 / 7 trên 570 |
| vft4vs1 | bag2 | en | 0.864 | 0.525 | 0.800 | 0.392 | 0.859 | 5 / 9 trên 660 |
| vft4vs1 | dst | en | 0.864 | 0.525 | 0.800 (+0.0000, 0.0000, 0/0) | 0.392 | 0.859 | 5 / 9 trên 660 |
| vft4vs2 | bag2 | vi | 0.791 | 0.420 | 0.652 | 0.291 | 0.810 | 4 / 8 trên 570 |
| vft4vs2 | dst | vi | 0.798 | 0.420 | 0.658 (+0.0056, 0.0057, 3/2) | 0.291 | 0.802 | 4 / 8 trên 570 |
| vft4vs2 | bag2 | en | 0.868 | 0.561 | 0.784 | 0.442 | 0.852 | 5 / 9 trên 660 |
| vft4vs2 | dst | en | 0.868 | 0.561 | 0.784 (+0.0000, 0.0000, 0/0) | 0.442 | 0.852 | 5 / 9 trên 660 |

Dải đuôi — 7a · 7b · Req 10 ghép · vu oan ghép / 03 (bag2 → dst):

| seed | lang | f03 | bag2 | dst | Δ7a |
|---|---|---|---|---|---|
| vft4v | vi | 0.2% | 0.800 · 0.279 · 0.689 · 2/4 | 0.789 · 0.290 · 0.664 · 4/6 | -0.010 |
| vft4v | vi | 1.0% | 0.815 · 0.424 · 0.729 · 7/14 | 0.815 · 0.430 · 0.728 · 7/14 | +0.000 |
| vft4v | vi | 2.0% | 0.814 · 0.448 · 0.745 · 10/22 | 0.817 · 0.452 · 0.741 · 12/24 | +0.002 |
| vft4v | en | 0.2% | 0.867 · 0.416 · 0.801 · 7/10 | 0.867 · 0.416 · 0.801 · 7/10 | +0.000 |
| vft4v | en | 1.0% | 0.859 · 0.584 · 0.820 · 8/15 | 0.859 · 0.584 · 0.820 · 8/15 | +0.000 |
| vft4v | en | 2.0% | 0.848 · 0.639 · 0.810 · 10/24 | 0.848 · 0.639 · 0.810 · 10/24 | +0.000 |
| vft4vs1 | vi | 0.2% | 0.772 · 0.311 · 0.643 · 2/5 | 0.764 · 0.310 · 0.623 · 2/5 | -0.009 |
| vft4vs1 | vi | 1.0% | 0.808 · 0.412 · 0.707 · 6/13 | 0.808 · 0.413 · 0.706 · 5/12 | +0.000 |
| vft4vs1 | vi | 2.0% | 0.808 · 0.458 · 0.734 · 11/23 | 0.806 · 0.455 · 0.721 · 10/22 | -0.002 |
| vft4vs1 | en | 0.2% | 0.867 · 0.427 · 0.782 · 3/6 | 0.867 · 0.427 · 0.782 · 3/6 | +0.000 |
| vft4vs1 | en | 1.0% | 0.859 · 0.592 · 0.801 · 9/16 | 0.859 · 0.592 · 0.801 · 9/16 | +0.000 |
| vft4vs1 | en | 2.0% | 0.853 · 0.639 · 0.807 · 13/28 | 0.853 · 0.639 · 0.807 · 13/28 | +0.000 |
| vft4vs2 | vi | 0.2% | 0.778 · 0.377 · 0.635 · 4/7 | 0.781 · 0.377 · 0.632 · 3/6 | +0.003 |
| vft4vs2 | vi | 1.0% | 0.805 · 0.449 · 0.681 · 6/12 | 0.810 · 0.455 · 0.693 · 6/12 | +0.005 |
| vft4vs2 | vi | 2.0% | 0.814 · 0.451 · 0.725 · 11/24 | 0.818 · 0.457 · 0.730 · 11/24 | +0.004 |
| vft4vs2 | en | 0.2% | 0.866 · 0.444 · 0.772 · 4/6 | 0.866 · 0.444 · 0.772 · 4/6 | +0.000 |
| vft4vs2 | en | 1.0% | 0.859 · 0.584 · 0.797 · 8/16 | 0.859 · 0.584 · 0.797 · 8/16 | +0.000 |
| vft4vs2 | en | 2.0% | 0.848 · 0.619 · 0.802 · 15/28 | 0.848 · 0.619 · 0.802 · 15/28 | +0.000 |

**Cổng nhận (đặt trước, CONTEXT #215)**

| mục | dst | bag2 | kết luận |
|---|---|---|---|
| 7a vi TB ≥ bag2 − 0,002 | 0.801 | 0.8009 | ĐẠT |
| không seed 7a vi < bag2 cùng seed − 0,005 (Δ min) | -0.004344 | 0 | ĐẠT |
| vu oan (b) ghép tổng 3 seed ≤ bag2 + 1 | 13 | 13 | ĐẠT |
| 7b vi TB ≥ bag2 − 0,01 | 0.3732 | 0.3707 | ĐẠT |
| Req 10 ghép vi TB ≥ bag2 − 0,005 | 0.6772 | 0.6847 | BẠI |
| Req 10 ghép en TB ≥ bag2 − 0,005 | 0.799 | 0.799 | ĐẠT |

Δ7a vi theo seed: -0.003 / -0.004 / +0.007. ⇒ **BẠI**


**AUC ứng viên vi OOF (chỉ báo, nền vft4v, vi bỏ thật ∧ VSS, n 12 667; fold 1–4 n 4 784):**

| kiến trúc | phạm vi | s0 | s1 | s2 | bag2 | bag3 | dst |
|---|---|---|---|---|---|---|---|
| A1 | 5 fold | 0.8482 | 0.8488 | 0.8516 | 0.8541 | 0.8567 | 0.8535 |
| A1 | fold 1–4 | 0.8658 | 0.8664 | 0.8685 | 0.8716 | 0.8736 | 0.8702 |
| Zip | 5 fold | 0.8561 | 0.8491 | 0.8620 | 0.8623 | 0.8689 | 0.8639 |
| Zip | fold 1–4 | 0.8634 | 0.8664 | 0.8756 | 0.8746 | 0.8811 | 0.8704 |

**Kết luận:** BẠI ở 1/6 mục: Req 10 ghép vi TB 0,6772 so với bag2 0,6847 (Δ −0,0075, cổng −0,005), do vft4v −0,0124 và vft4vs1 −0,0158 (SE ≈ 0,006), vft4vs2 +0,0056. 7a vi TB bằng nhau (0,801 vs 0,801), vu oan bằng nhau (13 vs 13), 7b +0,0025, en y nguyên. Ở mức thành viên, học trò ≈ bag2 trên 5 fold (A1 −0,0006, Zip +0,0016) nhưng thua bag2 ở fold 1–4 (−0,0014 / −0,0042), nơi thầy học trên nhiều dữ liệu hơn và thuộc bài hơn. Lý do: AUC của thầy trên tập học đạt 0,998, nên nhãn mềm gần như trùng nhãn cứng (chỉ 0,75 % dòng lệch > 0,25). Muốn chưng cất có tác dụng thì cần nhãn mềm out-of-fold lồng trong (thầy học trên fold ≠ f, g; suy luận fold g), tốn khoảng 4× GPU thầy. Đây chưa phải cổng.

