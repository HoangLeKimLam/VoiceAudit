# P2 · Báo cáo 03/12: bộ âm cứng v2 và kho phân vị v2

**Tóm tắt.**
- Đã dựng **bộ âm cứng v2** (`experts/P2/am_cung_v2/`, dữ liệu `data_labels/v6/p2xamcung2/`). Bộ có 245 tệp thật:
  - 75 tệp hệ thống báo nhầm;
  - 170 tệp sát ngưỡng;
  - không có nhóm giữ riêng;
  - mỗi tệp kèm vector gộp và fold.

  Bộ đạt `kiem_bo --moi` và `lockbox check`.
- Đã dựng **kho phân vị v2** (`experts/P2/kho_that_v2/`) đúng hai điều kiện P0 đặt ở câu 10: không có nhóm giữ riêng, và nhãn ghi «01 có khả năng». Tiếng Việt tăng từ 8 lên 35 nhóm kênh.
- Không chạy mô hình nào mới:
  - Điểm và nhãn lấy từ các lượt e2e GPU fp32 đã có, giải mã lại bằng `lanes/P2/nguong_gop`.
  - Kho phân vị chạy K1 trên GPU (311 s).
- Hai thư gửi thẳng, kèm bản cho P0: `lanes/DE_XUAT/0312_P2_gui-P3-P4-am-cung-v2.md` và `lanes/DE_XUAT/0312_P2_gui-P1-kho-that-v2.md`.

## 1. Bộ âm cứng v2

**Chọn tệp.** Xét mọi tệp thật của `scrapevi`, `scrapeen` và `p2x_caovi`, trừ tệp K1 04 và nhóm giữ riêng: vi 512 tệp, en 157 tệp.

| Loại | Định nghĩa | vi | en |
|---|---|---|---|
| `no` | bị gán 02 / 03 ở điểm F, theo ngưỡng tự nhiên tính lại sau câu 7 (`tn_hc`) hoặc theo ngưỡng sản phẩm hiện có (`sp`) | 49 | 26 |
| `sat_nguong` | không nổ, nhưng điểm một kênh (quy về độ dài tham chiếu như lencal) ≥ ngưỡng tự nhiên ở ngân sách gấp đôi F | 130 | 40 |

- Chuyên gia của dòng nổ: giong 29, voi 23, den 15, nen 7, ghep 5, xoa 1.
- Kênh sát ngưỡng: giong 77, den 73, nen 71, voi 40, ghep 7, xoa 4.
- Theo lane: P3 236 tệp, P4 11 tệp, P5 0.
- 84 tệp trong bộ ra 04 ở luật hiện tại. Đây là tệp có đầu cả tệp nằm trong vùng xám.

**So với v1.** 65 / 82 tệp v1 còn trong v2. 17 tệp bỏ ra đều thuộc nhóm giữ riêng. Có 180 tệp mới.

**Rà mã** (agent độc lập). Đã kiểm hai điều kiện:
- không có tệp nào thuộc nhóm giữ riêng;
- ngưỡng dùng cho tệp fold k chỉ lấy từ các fold khác.

Agent tìm ra hai lỗi, mình đã sửa cả hai:
- **`meta.fold` chép từ bộ cào gốc là số cũ**, lệch fold đúng ở 184 / 245 bản ghi. Đã đặt bằng `meta.am_cung.fold`. Bản manifest cũ chép vào `data_labels/v6/_quarantine/p2xamcung2_manifest_truoc_0312.json`, nhật ký ở `sua_am_cung2_0312.jsonl`. Bộ v1 đã gửi P3 cũng có lỗi này (64 / 82 bản ghi). Hệ thống tự tính fold từ `meta.person` nên lỗi không ảnh hưởng mã chung; thư gửi P3 đã nhắc.
- **`card.json` bị ghi dở** vì một khoá dạng tuple. Đã sửa, và nay mã lập xong mọi nội dung rồi mới ghi tệp. Mã dựng cũng từ chối chạy nếu thư mục ra đã có.

## 2. Kho phân vị v2

| | v1 | v2 |
|---|---|---|
| Tệp thật nguyên bản vi | 285 / 8 nhóm | 492 / 35 nhóm |
| Tệp thật nguyên bản en | 303 / 20 nhóm | 150 / 12 nhóm |
| Thành viên | 2 260 | 1 983 |

- Độ phủ đạt ở mọi hàng, trừ **khử ồn đơn sơ của ứng dụng, tiếng Anh: 7 tệp / 5 nhóm**.
- Trên 35 nhóm kênh, kết luận của v1 vẫn đúng:
  - kho tự nhiên ghi «bất thường» cho 47 % tệp thật tiếng Việt ngoài đời về sàn nhiễu;
  - 44 % về điểm khử ồn cả tệp;
  - 20 % tệp có điểm khử ồn cả tệp ≥ p99 của kho tự nhiên.
- Lỗi đã sửa trong lượt đầu: mã xếp hàng coi `p2x_caovi` là bộ lành tính, nên 207 tệp tiếng Việt mới không vào hàng tệp gốc. Mã nay báo lỗi nếu gặp hàng lạ.

## 3. Chưa làm

- **Chấm lại bằng int8** (P0 câu 10, cho bảng điểm chuyên gia của kho): chưa làm, vì bạn chọn chỉ dùng GPU. Đã ghi trong README và thư gửi P1.
- Tăng tệp khử ồn ứng dụng tiếng Anh lên ≥ 10.
- Sinh lại bản sửa và cặp đối chứng bằng `v6/tools/backends.py`.

## 4. Tái tạo

```
bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/am_cung/dung_am_cung_v2.py     # cần thư mục ra chưa có
PYTHONPATH="$PWD/.cache/gpu_lib" bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/kho_that/dung_kho.py --phien-ban v2 --gpu
```

Bản bộ âm cứng v2 hiện có đã qua thêm `lanes/P2/am_cung/sua_am_cung_v2_0312.py`. Mã dựng đã được sửa, nên lần dựng mới không cần bước này.
