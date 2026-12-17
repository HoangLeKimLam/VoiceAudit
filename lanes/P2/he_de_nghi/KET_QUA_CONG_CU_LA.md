# Công cụ lạ: cấu hình nào còn lợi khi chưa từng học họ công cụ đó? — THĂM DÒ (GPU fp32)

Sinh bởi `lanes/P2/he_de_nghi/cong_cu_la.py`. Ba lượt, mỗi lượt giấu một nhóm họ công cụ (V1 + V2 + N1; V3 + V4 + N2; V5 + V6 + N3 + N5) khỏi mọi dữ liệu học của hai đầu cả tệp và của cổng, học lại, rồi đo trên đúng các họ bị giấu. Điểm vận hành giữ nguyên như `KET_QUA_HE.md`.

- Cấu hình «đầu cũ»: cột «đã học» dùng đầu sản phẩm; cột «bị giấu» dùng bản sao do P2 học lại cùng công thức (XLS-R tầng 12, chỉ dữ liệu tự nhiên).
- Các kênh đoạn là mô hình sản phẩm, đã học mọi họ, có mặt ở mọi cấu hình: đây chưa phải công cụ lạ với cả hệ thống. Các họ N4, N7 và VC (VSASV) luôn có trong dữ liệu học.
- «Bắt» = gán 02 hoặc 03.

## 1. 47 nhóm kênh tiếng Anh mới — bản sửa 02 (739 tệp)

| Loại | mốc: đầu cũ, không cổng: đã học | **bị giấu** | đầu mới, cổng mọi kênh: đã học | **bị giấu** | đầu cũ, cổng kênh đoạn: đã học | **bị giấu** |
|---|---|---|---|---|---|---|
| giong_toan_cuc (185) | 45,9 % | 27,6 % | 50,8 % | 15,7 % | 43,8 % | 26,5 % |
| giong_cuc_bo (186) | 60,8 % | 59,1 % | 80,1 % | 78,0 % | 61,8 % | 59,7 % |
| nen_toan_cuc (181) | 30,4 % | 23,2 % | 27,1 % | 12,7 % | 28,7 % | 21,0 % |
| nen_cuc_bo (187) | 65,2 % | 65,8 % | 78,1 % | 73,8 % | 69,0 % | 69,0 % |
| mọi loại 02 (739) | 50,7 % | 44,1 % | 59,3 % | 45,3 % | 51,0 % | 44,2 % |
| loại 03 (559; «bị giấu» = trung bình ba lượt) | 59,7 % | 60,0 % | 74,6 % | 73,9 % | 71,6 % | 70,8 % |
| **vu oan** (373 tệp thật; «bị giấu» = trung bình ba lượt) | 7,0 % | 5,6 % | 6,4 % | 5,8 % | 8,0 % | 7,1 % |

Hiệu ghép cặp so với mốc khi cả hai đều bị giấu, trên mọi loại 02 (khoảng 95 % theo nhóm kênh):

- đầu mới, cổng mọi kênh: +1,2 điểm (-2,4 đến +4,6)
- đầu cũ, cổng kênh đoạn: +0,1 điểm (-1,5 đến +1,7)

## 2. naten (OOF người nói)

| Loại | mốc: đầu cũ, không cổng: đã học | **bị giấu** | đầu mới, cổng mọi kênh: đã học | **bị giấu** | đầu cũ, cổng kênh đoạn: đã học | **bị giấu** |
|---|---|---|---|---|---|---|
| khử ồn (584) | 47,8 % | 46,7 % | 50,7 % | 46,1 % | 48,5 % | 46,9 % |
| đổi giọng (880) | 61,0 % | 51,6 % | 68,8 % | 53,3 % | 61,6 % | 51,4 % |
| **Req 4** (639 tệp 01) | 2,5 % | 2,4 % | 2,8 % | 2,9 % | 2,8 % | 3,1 % |
