# N1111 M03_XOA_TINHIEU — entropy CTC âm vị (espeak, Apache-2.0) tại mối, cột HGB kênh xoá (11/11 11:53, tự ghi)

Thiết kế + cổng đặt trước: `lanes/P4/nghien_cuu_1111/m03_xoa_tinhieu.md` §6–§8. Mô hình vi NC (wav2vec2-base-vietnamese-250h) chỉ dùng để đo ở đợt nghiên cứu.

## Bước 0 — AUC mức ứng viên (nền ft4v; dương = ứng viên xoá y = 1, âm = ứng viên trên tệp thật; vi bỏ VSS; LR theo fold [logit s] → [+3 cột]; bootstrap người nói 300)

| ngôn ngữ | n (dương / âm) | AUC riêng B_ent / B_js / B_conf_dip | AUC s → s+CTC | ΔAUC (SE, P>0) | Δ dải cao (SE, P>0) |
|---|---|---|---|---|---|
| vi | 805 (376 / 429) | 0.582 / 0.604 / 0.558 | 0.873 → 0.872 | -0.0006 (0.0024, 0.45) | +0.0055 (0.0068, 0.81) |
| en | 808 (498 / 310) | 0.636 / 0.622 / 0.625 | 0.920 → 0.919 | -0.0003 (0.0009, 0.34) | +0.0025 (0.0037, 0.75) |

Đối chiếu (mô hình NC, đợt nghiên cứu): vi ΔAUC +0,0067 (P 0,94), Δ dải cao +0,0404 (P 0,99); AUC riêng B_ent 0,659.

**Cổng 0: TRƯỢT** — vi Δ dai cao >= 0,02: TRUOT, vi P(Δ dai cao > 0) > 0,95: TRUOT, en Δ dai cao >= 0: dat

