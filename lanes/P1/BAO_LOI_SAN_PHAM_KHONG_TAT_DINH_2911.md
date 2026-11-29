# Báo lỗi: sản phẩm v9 (op F) cho hai kết quả khác nhau giữa các lần chạy (29/11/2026)

**Người gửi:** P1 (Huấn); Claude chẩn đoán.
**Gửi:** nhóm trưởng và người giữ `v6/product`.
**Mức độ:** cao. Cùng một tệp, cùng mã, nhưng mỗi tiến trình mới rơi ngẫu nhiên vào một trong hai chế độ. Hai chế độ cho điểm ca tệp khác xa nhau, đủ làm đổi nhãn.

## Hiện tượng

Lệnh `Product(None, None, None, "thresholds_v9F.json", True, 4, fold=0, strict=True).analyse(<tệp>, extended_k1=True)` được chạy trên `data_labels/v6/natvi/da_ghep_giong/v6nat_da_ghep_giong_0001.wav`, mỗi lần một tiến trình Python mới, trên cùng máy, không đổi mã:

| Chế độ | Số lần gặp | `nen` | `giong` | `ttsf` |
|---|---|---|---|---|
| X | 13/16 + 3/4 + 6/6 | 0,6517 | 0,6094 | **0,5265** |
| Y | 3/16 + 1/4 | 0,6407 | 0,6413 | **0,9217** |

Trên cả bộ e2e (`v6.product.e2e_test --n 60 --n-real 60`), mỗi lượt chạy đều rơi trọn vào một chế độ:
- Lượt ở chế độ Y lệch điểm đầu ca tệp ở 790/878 tệp so với lượt ở chế độ X, và đổi 20–26 nhãn tệp.
- Hai lượt cùng chế độ thì trùng nhau tuyệt đối.
- Các lượt `e2e_v9F_p1_2611`, `_2611_k1goc`, `_2811_F`, `_2811_F2`, `_2911_k1F0` ở chế độ X. Các lượt `_2811_k1F0` và `_2911_k1B4` ở chế độ Y.

## Khoanh vùng (P1 chỉ đo, không sửa `v6/product`)

- **Không do K1:** mảng âm thanh K1 truyền xuống (`ck["channels"]`) và kết quả LID trùng 100 % giữa hai chế độ. K1 bản cũ (HEAD) cũng gặp đủ hai chế độ.
- **Trùng giữa hai chế độ:** trọng số XLS-R sau lượng tử hoá int8, và mọi tầng ẩn XLS-R trên 1 s ồn cố định.
- **Bắt đầu lệch:** **đặc trưng gộp XLS-R của tệp thật** (11,4 s). Mọi thứ phía sau (`pb`, `pr`, điểm ca tệp) lệch theo.
- Engine lượng tử hoá: `torch.backends.quantized.engine == "onednn"`. Bản torch trong `.venv` **không hỗ trợ** `x86` hay `fbgemm` (RuntimeError), nên không đổi engine được.
- **fp32 (`int8=False`):** đặc trưng gộp lệch 1/10 lần, nhưng sai lệch rất nhỏ; điểm ca tệp trùng tới 4 chữ số ở 10/10 lần.
- **Kết luận:** kernel CPU (oneDNN) có sai lệch số học cực nhỏ giữa các tiến trình, kể cả ở fp32. Bước lượng tử hoá int8 động khuếch đại sai lệch đó thành hai chế độ khác hẳn nhau.

## Hệ quả

1. Kết quả sản phẩm cho người dùng có thể đổi giữa các lần chạy. Ví dụ ở trên, `ttsf` đi từ 0,53 lên 0,92.
2. So sánh e2e giữa hai lượt (ví dụ bài kiểm «Req 9 không tăng» khi đổi K1) **chỉ có nghĩa khi hai lượt cùng chế độ**. Cách nhận ra: điểm đầu ca tệp lệch 0 tệp so với lượt mốc.
3. Các số e2e đã báo trước đây có thể thuộc một trong hai chế độ. Mỗi chế độ là một ước lượng khác nhau của cùng một hệ thống.

## Hướng sửa (để nhóm quyết; mỗi hướng đều đổi số và có thể phải hiệu chỉnh lại ngưỡng)

- Chạy XLS-R ở fp32 trên CPU. Điểm ổn định, nhưng chậm hơn và tốn bộ nhớ hơn (Req 15: RTF ≤ 0,6). Phải hiệu chỉnh lại ngưỡng vì điểm fp32 khác điểm int8 (ví dụ `nen` 0,771).
- Thử các cờ tất định của oneDNN / torch: `torch.use_deterministic_algorithms(True)`, cố định 1 luồng, hoặc biến môi trường oneDNN. P1 **chưa thử**.
- Lượng tử hoá tĩnh (scale cố định thay cho scale động theo đầu vào), để sai lệch nhỏ không làm lật bước làm tròn.

## Tái hiện

Script chẩn đoán (chỉ đọc) nằm trong thư mục tạm của phiên Claude trên máy P1: `thu_head.py`, `do_che_do.py`, `do_engine.py`. Có thể chép ra nếu nhóm cần. Lặp khoảng 10–20 lần, mỗi lần một tiến trình mới; chế độ Y xuất hiện khoảng 1/5 số lần.
