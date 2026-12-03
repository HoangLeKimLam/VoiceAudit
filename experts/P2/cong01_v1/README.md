# Cổng 01 bản 1 (`cong01_v1`) — P2, THỬ NGHIỆM

Cổng cho xác suất cả tệp «có dấu vết sửa» (02 / 03) so với tệp thật (01). Cổng chỉ đọc điểm sẵn có của sản phẩm v9F: điểm khung 6 kênh và 3 đầu cả tệp. Nó không đọc wav và không chạy XLS-R, nên phần cổng tốn khoảng 1 ms cho một tệp 300 s.

Mọi số ở đây là OOF chạy GPU fp32, chưa phải số nộp. Số nộp (int8 trên CPU) do P0 chạy khi ghép.

## Cắm vào K7

Theo luật tạm P0 duyệt ở câu 8:

- nếu `p < nguong[lang][fold]` và tệp đang mang nhãn 02 / 03, đổi thành 01 và bỏ mọi dòng;
- nhãn 04 giữ nguyên.

```python
import sys; sys.path.insert(0, "experts/P2/cong01_v1")
from score import score
r = score(None, {"pb": pb, "pr": pr, "head": {"nen": .., "giong": .., "ttsf": ..}, "lang": "vi", "fold": f})
# r = {"cong01": p, "nguong": t, "qua_cong": p < t}
```

Các trường của `ctx`:

| Trường | Nội dung |
|---|---|
| `pb`, `pr` | `(T, 6)` theo đúng cột H3 (ghep, xoa, den, voi, spl, ttsr). Cũng có thể đưa thẳng `P = pb[:, :2] ‖ pr[:, 2:]`. |
| `kenh` | Tệp nhiều kênh âm thanh: `{"kenh": [{pb, pr, head}, ...]}`. Cổng lấy max từng đặc trưng, như lúc học. |
| `fold` | `crc32(người / nhóm kênh) % 5`, định tuyến giống sản phẩm. **Nên luôn đưa.** Nếu không có, cổng lấy trung bình 5 mô hình fold và dùng ngưỡng `tat_ca`; khi đó tỉ lệ 10 % chỉ còn xấp xỉ (`card.json` → `so_do.nguong_khong_fold`). |

## Nội dung gói

| Tệp | Nội dung |
|---|---|
| `score.py` | Cổng, chỉ cần numpy (scipy tùy chọn). |
| `signs.py` | 3 dấu hiệu có số, mỗi dấu hiệu kèm phân vị so với tệp thật cùng ngôn ngữ (cho K9). |
| `weights/cong01_c.npz` | 5 mô hình fold × 3 hạt giống: Linear(28, 64) → GELU → Linear(64, 1). |
| `weights/nguong.json` | Phân vị 90 % điểm tệp thật tự nhiên cùng ngôn ngữ ở fold khác; `tat_ca` lấy mọi fold. |
| `weights/kho_that.json` | Phân vị 0..100 trên tệp thật tự nhiên, dùng cho `signs.py`. |
| `oof_cong01.pkl` | H3 `{"ids", "P": (N, 1)}`, đủ id goc natvi / naten. Tệp K1 04 chỉ được dự đoán, không dùng để học. |
| `card.json` | Dữ liệu, fold, hạt giống, số đo, RTF, bộ nhớ, hạn chế. |
| `tests/` | Chạy `python experts/P2/cong01_v1/tests/test_cong01.py` (không cần pytest); `mau.pkl` gồm 24 tệp tự nhiên ngắn kèm điểm OOF và logit torch (GPU) để so độc lập. Đạt 14/14. |

## Học lại

Mã học và đóng gói ở `lanes/P2/cong01/`, chạy trên GPU:

- `hoc_cong.py` học và so sánh 4 biến thể;
- `dong_goi.py` học bản cuối, xuất trọng số, rồi ghi OOF bằng chính `score.py`.

Dữ liệu học:

- tập tự nhiên natvi / naten, chia fold theo người nói;
- ghi âm ngoài đời gồm scrapevi / scrapeen / p2x_caovi / p2x_caovisua, chia fold theo nhóm kênh;
- nhóm giữ riêng (tập đo chung) không được dùng.

## Hạn chế

- AUC chưa đạt 0,98: tự nhiên vi 0,85 · en 0,94; ngoài đời vi 0,86 · en 0,91.
- Với tiếng Việt tự nhiên, cổng báo 18,6 % tệp thật, vượt mức 10 %. Nguyên nhân: tệp thật VSS dồn ở fold 0, nên ngưỡng fold 0 được đặt từ các fold không có VSS.
- Ngưỡng hiện chỉ lấy từ tệp thật tự nhiên. Còn chờ P0 trả lời có gộp thêm tệp thật ngoài đời hay không.
