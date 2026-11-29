# N1120 — W6 có ổn định không: so cặp bootstrap GỘP 3 nền (cột xoá)

Proxy bắt mốc xoá (±0,5 s quanh mốc; ngưỡng = thước 0,5 % «higher» theo fold, tính lại trên mỗi mẫu). 3000 lần lấy lại: (A) chỉ tệp thật; (B) tệp thật + tệp có mốc xoá. Cùng chỉ số cho mọi bản / mọi nền ⇒ so cặp. Δ gộp = trung bình Δ của 3 nền.

## vi — 581 tệp thật, 527 tệp có mốc xoá

| so sánh | Δ gốc (TB 3 nền) | (A) Δ TB ± sd | (A) P(Δ>0) | (A) KTC 90 % | (A) Δ>0 cả 3 nền | (B) Δ TB ± sd | (B) P(Δ>0) | (B) KTC 90 % |
|---|---|---|---|---|---|---|---|---|
| W6 − ứng viên | +0.009 | +0.016 ± 0.019 | 0.789 | [-0.015; +0.047] | 0.533 | +0.016 ± 0.019 | 0.787 | [-0.016; +0.047] |
| W8 − ứng viên | +0.010 | +0.008 ± 0.013 | 0.696 | [-0.011; +0.032] | 0.388 | +0.008 ± 0.014 | 0.687 | [-0.013; +0.034] |

## en — 679 tệp thật, 589 tệp có mốc xoá

| so sánh | Δ gốc (TB 3 nền) | (A) Δ TB ± sd | (A) P(Δ>0) | (A) KTC 90 % | (A) Δ>0 cả 3 nền | (B) Δ TB ± sd | (B) P(Δ>0) | (B) KTC 90 % |
|---|---|---|---|---|---|---|---|---|
| W6 − ứng viên | +0.080 | +0.056 ± 0.049 | 0.882 | [-0.024; +0.128] | 0.597 | +0.056 ± 0.050 | 0.874 | [-0.026; +0.131] |
| W8 − ứng viên | +0.080 | +0.061 ± 0.036 | 0.942 | [-0.005; +0.108] | 0.708 | +0.061 ± 0.038 | 0.935 | [-0.005; +0.113] |

**Chưa đo được:** dao động theo seed LoRA của W6 (cả 3 nền dùng chung LoRA seed 0) — bootstrap ở đây chỉ phủ nhiễu do chọn tệp thật / tệp sửa, KHÔNG phủ nhiễu học lại.
