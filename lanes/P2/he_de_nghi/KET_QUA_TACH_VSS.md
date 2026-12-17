# Tiếng Việt khi tách nguồn VSS — THĂM DÒ (GPU fp32)

Sinh bởi `lanes/P2/he_de_nghi/tach_vss.py`. Cùng luật chọn và cùng lưới với `KET_QUA_HE.md`, nhưng mọi tệp nguồn VSS (thật và sửa) không vào quần thể đặt ngưỡng, ràng buộc Req 4 và Req 2 của luật chọn. Cổng và các đầu vẫn học cả VSS. VSS: 314 tệp thật trên 824 tệp 01 tiếng Việt.

**Không phải cách làm đẹp số:** cột «vu oan VSS» và «Req 4 cả bộ» cho thấy cái giá thật nếu P0 chấp nhận tách.

## 1. Điểm chọn

| Họ | Điểm chọn | Req 4 (bỏ VSS) | Req 2 (bỏ VSS) | Vu oan cào | Bắt cào | Req 4 cả bộ | Vu oan VSS | Req 2 cả bộ |
|---|---|---|---|---|---|---|---|---|
| mốc: đầu cũ, không cổng | f03 0,125 % · freg 2 % · fh 2 % · ngưỡng «max» | 2,4 % | 46,9 % | 7,6 % | 50,8 % | 4,7 % | 8,6 % | 48,2 % |
| đầu cũ, cổng mọi kênh | f03 1 % · freg 1 % · fh 2 % · ngưỡng «max» + cổng 90 % | 2,9 % | 48,1 % | 4,3 % | 48,6 % | 6,2 % | 11,5 % | 49,8 % |
| đầu cũ, cổng riêng 03 | f03 4 % · freg 1 % · fh 0,25 % · ngưỡng «max» + cổng 03 97 % | 2,9 % | 50,7 % | 4,9 % | 48,2 % | 6,6 % | 12,4 % | 53,0 % |
| đầu mới, không cổng | f03 0,125 % · freg 3 % · fh 0,5 % · ngưỡng «max» | 2,5 % | 44,9 % | 6,2 % | 50,4 % | 5,1 % | 9,2 % | 47,3 % |
| đầu mới, cổng mọi kênh | f03 1 % · freg 0,5 % · fh 1 % · ngưỡng tự nhiên + cổng 95 % | 2,7 % | 43,8 % | 4,5 % | 51,1 % | 5,0 % | 8,6 % | 45,1 % |
| đầu mới, cổng riêng 03 | f03 1 % · freg 1 % · fh 0,5 % · ngưỡng «max» + cổng 03 97 % | 2,9 % | 43,5 % | 4,7 % | 46,0 % | 4,1 % | 6,1 % | 45,3 % |

## 2. Chọn lồng theo fold (số đáng tin hơn; tiếng Việt không có tập sạch)

| Họ | Req 4 (bỏ VSS) | Req 2 (bỏ VSS) | Vu oan cào | Bắt cào | Fold không có điểm |
|---|---|---|---|---|---|
| mốc: đầu cũ, không cổng | 3,5 % | 47,5 % | 6,6 % | 50,0 % | — |
| đầu cũ, cổng mọi kênh | 4,9 % | 48,9 % | 4,7 % | 48,2 % | — |
| đầu cũ, cổng riêng 03 | 4,3 % | 48,6 % | 7,8 % | 50,9 % | — |
| đầu mới, không cổng | 3,7 % | 46,4 % | 10,9 % | 52,0 % | — |
| đầu mới, cổng mọi kênh | 4,9 % | 27,1 % | 5,3 % | 38,5 % | 0, 2 |
| đầu mới, cổng riêng 03 | 4,7 % | 26,3 % | 4,3 % | 34,9 % | 0, 2 |
