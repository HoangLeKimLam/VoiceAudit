# Đóng gói cổng 01 bản 1 — THỬ NGHIỆM (GPU fp32, OOF)

Sinh bởi `lanes/P2/cong01/dong_goi.py`. Gói: `experts/P2/cong01_v1/` (biến thể C). OOF trong gói tính bằng chính `score.py` (numpy).

## Số đo

| | vi | en |
|---|---|---|
| auc_tu_nhien | 0.8476 | 0.9355 |
| auc_ngoai_doi | 0.8609 | 0.9088 |
| tep_that_bi_bao_tu_nhien | 0.1857 | 0.1027 |
| tep_that_bi_bao_ngoai_doi | 0.0391 | 0.2038 |
| tep_that_bi_bao_tu_nhien — không fold (5 mô hình, ngưỡng `tat_ca`, lạc quan) | 0.0473 | 0.0995 |
| tep_that_bi_bao_ngoai_doi — không fold (5 mô hình, ngưỡng `tat_ca`, lạc quan) | 0.0312 | 0.172 |

| ngân sách | ngôn ngữ | Req 2 không cổng | Req 2 có cổng | Req 4 không cổng | Req 4 có cổng |
|---|---|---|---|---|---|
| ns3 | vi | 0.448 | 0.399 | 4.9 % | 4.2 % |
| ns3 | en | 0.600 | 0.593 | 3.2 % | 2.7 % |
| F | vi | 0.561 | 0.486 | 9.6 % | 7.3 % |
| F | en | 0.712 | 0.692 | 7.1 % | 4.0 % |

## Kiểm tra

- Lệch lớn nhất logit OOF torch (GPU) ↔ numpy, đủ 9010 tệp tự nhiên: 1.75e-06 (giới hạn 0.0001).
- Đặc trưng `score.py` ↔ `hoc_cong.py`: tự nhiên 0.00e+00, ngoài đời (giao diện nhiều kênh e2e) 0.00e+00.
- Tương quan hạng (Spearman) với OOF lượt `hoc_cong` (học lại, GPU không tất định): tự nhiên 1.0000, ngoài đời 1.0000.
- RTF (chỉ phần cổng, tệp 300 s): {'giay_moi_tep_300s': 0.0014, 'rtf_300s': 4.59e-06}.
- Bộ nhớ trọng số: 178030 byte.
