# Thăm dò: điểm vận hành đề nghị — ngưỡng «max» so với tự nhiên, F và ns3, vi và en

Tạo bởi `lanes/P2/tham_do/diem_van_hanh.py`. Điểm: e2e GPU fp32 (`_p2_scrape_all_gpu`, `_p2_caovi2_gpu`, `_p2_caovisua2_gpu`, `_p2_caoen2_gpu`), giải mã lại bằng `lanes/P2/nguong_gop` (luật điểm, cả 6 kênh). **Số thăm dò**: dữ liệu cào là tập kiểm thử của cả nhóm; nhóm giữ riêng (`scrapeen`, `p2x_caovi`) không vào quần thể, không vào bảng. Ngưỡng fold k chỉ dùng tệp ở fold ≠ k.
`p2x_caoen` **chưa có luật giữ riêng** (`giu_rieng.BO_GIU`): mọi nhóm của bộ vào quần thể «max», 4 bộ; nếu áp luật crc32 của `giu_rieng.py` thì 20 / 42 nhóm của bộ sẽ bị giữ riêng. Phải chọn trước khi dùng các ngưỡng này cho sản phẩm.

- Kiểm công cụ (giải mã ngưỡng sản phẩm, luật xác suất đầu cả tệp): giải mã lại bằng ngưỡng sản phẩm trong `scores.npz` → khớp nhãn e2e ở 3717/3718 tệp (99,97 %). Các bảng dưới dùng luật điểm thô cho đầu cả tệp với ngưỡng mới.
- Cách đặt ngưỡng: **tự nhiên** = chỉ natvi / naten · **«max», 3 bộ** = max(tự nhiên, chỉ tệp thật ngoài đời của `scrapevi`, `scrapeen`, `p2x_caovi`) · **«max», 4 bộ** = thêm `p2x_caoen`.
- Tệp đo: `scrapevi` thật 305 tệp / 8 nhóm · `p2x_caovi` thật 207 tệp / 27 nhóm · `scrapeen` thật 157 tệp / 12 nhóm · `p2x_caoen` thật 330 tệp / 42 nhóm · bản sửa vi 1680 tệp, en 251 tệp.
- Khoảng 95 %: bootstrap theo nhóm kênh (ngoài đời) hoặc theo người nói (tự nhiên), 1000 lần. In đậm khi **số điểm** đạt đích (ngoài đời ≤ 8 %, Req 4 ≤ 3 %); không xét khoảng, nên in đậm chưa phải «ĐẠT» theo `req_check` (cần cả khoảng nằm dưới đích).

## Vu oan trên ghi âm thật ngoài đời, theo nguồn (đích ≤ 8 % mỗi cơ chế; bảng này gộp mọi cơ chế của một nguồn)

| Ngân sách | Ngưỡng | `scrapevi` | `p2x_caovi` | `scrapeen` | `p2x_caoen` | Bắt bản sửa vi | Bắt bản sửa en |
|---|---|---|---|---|---|---|---|
| F | tự nhiên | 19,0 % (14,3–23,0) | 10,6 % (2,9–21,9) | 19,1 % (10,4–27,5) | 19,1 % (13,3–25,7) | 56,8 % | 78,5 % |
| F | «max», 3 bộ | **7,2 %** (4,3–11,4) | **2,4 %** (0,0–5,9) | 10,2 % (4,6–16,2) | **6,7 %** (3,7–10,3) | 47,7 % | 67,7 % |
| F | «max», 4 bộ | **7,2 %** (4,3–11,4) | **2,4 %** (0,0–5,9) | 8,9 % (5,1–12,5) | **4,2 %** (1,9–6,9) | 47,7 % | 68,1 % |
| ns3 | tự nhiên | 9,2 % (6,3–12,0) | 10,1 % (2,3–21,4) | 10,8 % (3,5–19,6) | **6,7 %** (3,7–10,3) | 46,0 % | 69,3 % |
| ns3 | «max», 3 bộ | **2,3 %** (0,5–4,8) | **1,9 %** (0,0–5,5) | **5,7 %** (1,6–10,6) | **4,5 %** (2,3–7,2) | 35,4 % | 61,4 % |
| ns3 | «max», 4 bộ | **2,3 %** (0,5–4,8) | **1,9 %** (0,0–5,5) | **1,3 %** (0,0–3,7) | **2,4 %** (0,6–4,4) | 35,4 % | 59,8 % |

## Tập tự nhiên OOF (đích Req 4 ≤ 3 %)

| Ngân sách | Ngưỡng | Req 4 natvi | Req 4 natvi bỏ VSS | Req 2 natvi | Req 4 naten | Req 2 naten |
|---|---|---|---|---|---|---|
| F | tự nhiên | 9,6 % (3,1–13,9) | 4,5 % (2,7–6,7) | 56,1 % (48,0–60,4) | 7,1 % (4,9–9,5) | 71,2 % (69,6–72,9) |
| F | «max», 3 bộ | 7,5 % (1,6–11,6) | **2,7 % (1,4–4,4)** | 51,4 % (43,1–55,8) | **2,7 % (1,5–4,1)** | 60,8 % (58,7–63,0) |
| F | «max», 4 bộ | 7,5 % (1,6–11,6) | **2,7 % (1,4–4,4)** | 51,4 % (43,1–55,8) | 3,4 % (2,0–4,9) | 61,1 % (59,1–63,3) |
| ns3 | tự nhiên | 4,9 % (0,9–7,6) | **1,8 % (0,7–3,2)** | 44,8 % (38,5–47,9) | 3,2 % (1,8–4,8) | 60,0 % (57,9–62,1) |
| ns3 | «max», 3 bộ | 4,2 % (0,4–7,0) | **1,0 % (0,2–2,1)** | 37,9 % (31,6–40,8) | **1,6 % (0,7–2,8)** | 52,3 % (50,1–54,8) |
| ns3 | «max», 4 bộ | 4,2 % (0,4–7,0) | **1,0 % (0,2–2,1)** | 37,9 % (31,6–40,8) | **1,3 % (0,4–2,4)** | 50,3 % (48,1–52,6) |

Đọc bảng:
- **So «tự nhiên» với «max» bị nhiễu ở các bộ trong quần thể.** Ở hàng «tự nhiên» mọi bộ cào là nguồn chưa thấy; ở hàng «max» `scrapevi`, `scrapeen`, `p2x_caovi` (và `p2x_caoen` ở «max», 4 bộ) được chấm bằng ngưỡng có chính nguồn đó ở fold khác, nên mức giảm của chúng một phần là do cùng nguồn. Hai phép so sạch: cột `p2x_caoen` ở «tự nhiên» → «max», 3 bộ (nguồn chưa thấy ở cả hai), và bảng tập tự nhiên.
- **Cái giá:** «max» hạ «bắt bản sửa» và Req 2 tự nhiên ở cả hai ngân sách; thêm `p2x_caoen` làm Req 4 naten ở F vượt 3 %. Req 4 natvi không đạt ở F, và ở ns3 khoảng của nó vẫn vượt 3 % (phần lớn do VSS).
- `scrapevi` 8 nhóm, `scrapeen` 12 nhóm: khoảng rộng (theo fold: `KET_QUA_VU_OAN_EN_CAOEN.md`).
- «Bắt bản sửa» là Req 2 trên tệp cào đã sửa (02 / 03), không phải Req 2 của hợp đồng; tệp sửa của cùng một nhóm không độc lập, nên tỉ lệ này kém chính xác hơn số tệp gợi ý.
