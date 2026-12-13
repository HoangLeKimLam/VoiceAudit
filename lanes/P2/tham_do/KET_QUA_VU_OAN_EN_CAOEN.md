# Thăm dò: thêm `p2x_caoen` vào quần thể đặt ngưỡng «max» — vu oan ghi âm thật tiếng Anh

Tạo bởi `lanes/P2/tham_do/vu_oan_en_caoen.py`. Điểm: e2e GPU fp32 (`_p2_scrape_all_gpu`, `_p2_caoen2_gpu`), giải mã lại bằng `lanes/P2/nguong_gop` (luật điểm, chế độ `max_diem`). **Số thăm dò** — dữ liệu cào là tập kiểm thử của cả nhóm; nhóm giữ riêng không vào quần thể, không vào bảng. Ngưỡng fold k chỉ dùng tệp ở fold ≠ k.
`p2x_caoen` **chưa có luật giữ riêng** (`giu_rieng.BO_GIU` chỉ có `p2x_caovi`, `scrapeen`): mọi nhóm của bộ vào quần thể «sau». Nếu sau này định nhóm giữ riêng cho bộ này thì phải chọn trước khi dùng các ngưỡng ở đây.

- Kiểm công cụ trên bộ mới: 0. Kiểm công cụ: giải mã lại bằng ngưỡng sản phẩm trong `scores.npz` → khớp nhãn e2e ở 337/337 tệp (100.00 %)
- Tệp thật tiếng Anh trong quần thể đặt ngưỡng ngoài đời: trước 157 → sau 487.
- Tệp đo: `scrapeen` thật 157 tệp / 12 nhóm · `p2x_caoen` 330 tệp / 42 nhóm · `scrapeen` bản sửa 251 tệp (bỏ 1 tệp sửa không được nhận là tiếng Anh). Khoảng 95 %: bootstrap theo nhóm kênh (1000 lần).

## Ngân sách F

| Chỉ số | trước (quần thể `scrapeen`) | sau (+ `p2x_caoen`) |
|---|---|---|
| Vu oan `scrapeen` thật (đích ≤ 8 %) | 16/157 = 10,2 % (4,6–16,2) | 14/157 = 8,9 % (5,1–12,5) |
| Vu oan `p2x_caoen` thật | 22/330 = 6,7 % (3,7–10,3) | 14/330 = 4,2 % (1,9–6,9) ¹ |
| Bắt bản sửa `scrapeen` (Req 2 ngoài đời) | 170/251 = 67,7 % | 171/251 = 68,1 % |
| Req 4 naten OOF (đích ≤ 3 %) | 2,7 % (1,5–4,1) | 3,4 % (2,0–4,9) |
| Req 2 naten OOF | 60,8 % (58,7–63,0) | 61,1 % (59,1–63,3) |

| `scrapeen` thật — fold | tệp | vu oan trước | vu oan sau |
|---|---|---|---|
| 1 | 55 | 5/55 = 9,1 % | 5/55 = 9,1 % |
| 2 | 23 | 1/23 = 4,3 % | 1/23 = 4,3 % |
| 3 | 70 | 10/70 = 14,3 % | 8/70 = 11,4 % |
| 4 | 9 | 0/9 = 0,0 % | 0/9 = 0,0 % |

| Fold | ngưỡng «max» trước → sau (`den` · `ghep` · `giong` · `nen` · `voi` · `xoa`; tên kênh như `lanes/P2/nguong_gop/nguong.py` KHOA) |
|---|---|
| 1 | 0.746 → 0.746 · 0.920 → 0.946 · 0.927 → 0.926 · 0.955 → 0.967 · 0.991 → 0.916 · 0.829 → 0.829 |
| 2 | 0.963 → 0.748 · 0.922 → 0.922 · 0.926 → 0.930 · 0.953 → 0.970 · 0.957 → 0.906 · 0.864 → 0.864 |
| 3 | 0.965 → 0.757 · 0.983 → 0.971 · 0.903 → 0.921 · 0.946 → 0.970 · 0.839 → 0.787 · 0.842 → 0.842 |
| 4 | 0.886 → 0.729 · 0.952 → 0.979 · 0.925 → 0.925 · 0.952 → 0.968 · 0.966 → 0.932 · 0.829 → 0.829 |

Kênh gây vu oan `scrapeen` (sau): {'02_giong_cuc_bo': 5, '02_nen_cuc_bo': 4, '03_ghep_giong_that': 2, '02_giong_toan_cuc': 2, '03_xoa_loi': 1}.

## Ngân sách ns3

| Chỉ số | trước (quần thể `scrapeen`) | sau (+ `p2x_caoen`) |
|---|---|---|
| Vu oan `scrapeen` thật (đích ≤ 8 %) | 9/157 = 5,7 % (1,6–10,6) | **2/157 = 1,3 %** (0,0–3,7) |
| Vu oan `p2x_caoen` thật | 15/330 = 4,5 % (2,3–7,2) | 8/330 = 2,4 % (0,6–4,4) ¹ |
| Bắt bản sửa `scrapeen` (Req 2 ngoài đời) | 154/251 = 61,4 % | 150/251 = 59,8 % |
| Req 4 naten OOF (đích ≤ 3 %) | 1,6 % (0,7–2,8) | 1,3 % (0,4–2,4) |
| Req 2 naten OOF | 52,3 % (50,1–54,8) | 50,3 % (48,1–52,6) |

| `scrapeen` thật — fold | tệp | vu oan trước | vu oan sau |
|---|---|---|---|
| 1 | 55 | 1/55 = 1,8 % | 1/55 = 1,8 % |
| 2 | 23 | 1/23 = 4,3 % | 1/23 = 4,3 % |
| 3 | 70 | 7/70 = 10,0 % | 0/70 = 0,0 % |
| 4 | 9 | 0/9 = 0,0 % | 0/9 = 0,0 % |

| Fold | ngưỡng «max» trước → sau (`den` · `ghep` · `giong` · `nen` · `voi` · `xoa`; tên kênh như `lanes/P2/nguong_gop/nguong.py` KHOA) |
|---|---|
| 1 | 0.985 → 0.985 · 0.944 → 0.981 · 0.928 → 0.933 · 0.958 → 0.968 · 0.994 → 0.995 · 0.926 → 0.926 |
| 2 | 0.986 → 0.986 · 0.944 → 0.944 · 0.928 → 0.935 · 0.957 → 0.972 · 0.994 → 0.994 · 0.976 → 0.976 |
| 3 | 0.984 → 0.983 · 0.986 → 0.983 · 0.905 → 0.934 · 0.956 → 0.972 · 0.949 → 0.980 · 0.887 → 0.887 |
| 4 | 0.985 → 0.985 · 0.989 → 0.988 · 0.927 → 0.930 · 0.957 → 0.971 · 0.994 → 0.994 · 0.917 → 0.917 |

Kênh gây vu oan `scrapeen` (sau): {'03_ghep_giong_that': 2}.

¹ Cột «sau» của `p2x_caoen`: tệp được đặt ngưỡng bởi chính bộ của nó ở fold khác (ngoài fold của tệp nhưng cùng nguồn), còn cột «trước» là ngoài nguồn — hai cột không so trực tiếp được.

Lưu ý: `scrapeen` cũng nằm trong quần thể ở cả hai cột (ngoài fold), chỉ có 12 nhóm và fold 3 chiếm 70 tệp, nên rất dao động; phương pháp lại được chọn để hạ đúng hàng này. In đậm chỉ khi đạt đích ≤ 8 %.
