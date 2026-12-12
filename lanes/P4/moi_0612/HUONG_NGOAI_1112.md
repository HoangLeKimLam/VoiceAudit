# Đối chiếu bản phân tích ngoài (Long dán 11/12) với nhật ký — và phân việc

Bản phân tích viết theo mốc 05/12 (nền DU, 7b vi 0,479). Nền hiện hành từ 10/12 = MULCQG + LEN (vi LEN7V-R1, en LEN2), A2X + A1R, f03 0,5 %:
vi 7a 0,830 / 7b 0,569 / 10P4 0,661 / 11P4 0,827 / Req 4 2,68 % / tệp thật 13,7 trên mỗi nền;
en 7a 0,881 / 7b 0,709 / 10P4 0,815 / 11P4 0,869 / Req 4 2,78 % / 17,3 (`experts/P4/n1210/chac/out/chac.md`, dòng 0,5 % R1 vi / R0 en).

## 1. Từng hướng: đã có hay mới
| Hướng (theo bản dán) | Trạng thái | Căn cứ (CONTEXT) | Việc |
|---|---|---|---|
| A1 bước 1 — NMS liên kênh: bỏ dòng xoá ở mép ghép | ĐÃ ĐÓNG (bỏ mù) | HAP2 #577: dòng xoá sát mép ghép đúng ngang sai; A4L #522 (LOAI định tuyến); D1S #500 | phần mới duy nhất là chỉ bỏ khi LOAI / d_2bên nói «ghép" → luồng W định giá |
| A1 bước 2 — đầu 3 lớp thật / mép ghép / mối xoá | ĐÃ ĐÓNG | RT #402 định giá chết; D1S #500 | không chạy |
| A2 — gộp cộng log-odds dày + KC + LOAI rồi đặt lại τ | MỚI một phần (DM3L chỉ nhân; D1S không có LOAI / KC) | DM3L #410, memory hoà vốn FP | luồng W |
| A2 — chuẩn hoá nội tệp L − λ·Q90 | ĐÃ ĐÓNG trên cột H6 | E1 (§5.4, vu oan nổ), CFAR1 #510 (cột H6 99 % khung = 0) | luồng W thử MỘT lần trên đường cong dày nếu có sẵn |
| A3 — mất mát file-max / pAUC cho LoRA xoá dày | MỚI (D1P #524 chỉ thử pAUC ở số hạng chồng) | | luồng X |
| A4 — mạng chuỗi âm tiết trên ranh giới ASR | MỚI | | luồng Z (bước 0 định giá) |
| A4 — PhoWhisper | ĐÃ ĐO: yếu hơn whisper-small | #105 | Z dùng whisper-small nếu cần |
| A5 — LM văn bản | ĐÃ ĐỊNH GIÁ CHẾT + cần P0 | #578, #227, #448 | không chạy |
| B1 — G6T học lại với pAUC | MỚI (G6T trượt vì vu oan) | G6 #4xx, G6TT #434 | luồng X, phần 2 |
| B2 — GLR / CUSUM tìm «mép kia» | ĐỊNH GIÁ CHẾT trên DU | #446(b): bỏ sót 509 vs lệch mép 47; mép hoàn hảo thì phần P4 vi ≤ 0,63 | luồng W đo lại phân rã trên nền hiện hành |
| B3 — cổng mềm thay g = 0,1; BAM | BAM ĐÃ NHẬN (#211, đầu whisper); cổng g chưa định giá | | luồng W đếm thao tác ghép vi bị cổng chặn |
| C1 — một thân FT-4v đa nhiệm | ĐÃ CÓ: hai cột chạy cùng một checkpoint; score.py dùng chung w2v-BERT | #446, #442 | không chạy |
| C2 — H1 cửa sổ trên hs[0] + halo | ĐÃ ĐÓNG đúng cách này | #478 | không chạy |
| C3 — int8 chọn lọc / SmoothQuant | int8 theo kênh, giữ fp32 fc1 / fc2: ĐÃ ĐÓNG; SmoothQuant chưa thử | #481, #488 | luồng R (sàng lọc không nhãn như #488) |
| C4 — chưng cất w2v-BERT về học sinh nhỏ | MỚI, nhiều ngày | | luồng R chỉ định giá; RTF lớn nhất hiện nay là LƯỚI trên CPU → R đo và gỡ trước |
| D1 — RIR TRƯỚC khi sửa (vangtruoc) | MỚI (k02 #130 chỉ RIR sau khi sửa) | | luồng Y |
| D2 — ngưỡng Gumbel theo N_eff | ĐÃ ĐÓNG | DUR1 #529 (tệp ngắn vsasv ghim ngưỡng) | không chạy |
| D2 — ngưỡng đa nguồn | chính sách P0 | | thư P0 |
| D3 — codec Zalo / AMR | thư P0 mục 8 | #580 | không chạy |

## 2. Cổng chung (phiên chính đặt 11/12 09:45, TRƯỚC mọi số; luồng nào dựng bản mới phải qua cả bốn)
Thước: bound mới thay đúng một thành phần của `gt_p4_w6b2m3mulcqg_<s>_ns005`, A1R học lại trên bound mới, rồi thêm LEN như `n1210/chac/chac.py cham` (vi R1, en R0, f03 0,5 %), TB 3 nền, bootstrap tệp 500 lần.
- **G1** tệp thật bị báo: vi ≤ nền + 1, en ≤ nền + 1 (TB 3 nền).
- **G2** 7b vi ≥ 0,5688 + 0,010 (dành cho luồng nhắm xoá; luồng nhắm ghép thì 10P4 vi ≥ 0,6609 + 0,010).
- **G3** 7a vi, 10P4 vi, 11P4 vi ≥ nền − 0,005.
- **G4** en: 7b ≥ 0,65 và 10P4 ≥ 0,78 vẫn đạt, mỗi số ≥ nền − 0,005.
Qua cả bốn thì chạy bộ thực tế (`n1210/chac/tt_cur.py`), cổng #430 / #480: không bộ nào tăng tệp thật > 1, không ô bắt nào tụt > 1 tệp.
Mỗi luồng tự thêm cổng bước 0 (định giá rẻ) vào `BAO_<LUỒNG>.md` trước khi có số.
