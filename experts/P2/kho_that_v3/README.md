# kho_that_v3 — kho phân vị tệp thật ngoài đời (P2 → P1, P0)

Kho này dùng cho hồ sơ (K9): hồ sơ ghi tệp đang xét nằm ở phân vị nào so với ghi âm thật ngoài đời.

- Ngày dựng: 13/12/2026.
- Thay `kho_that_v2`. Thay đổi duy nhất là thêm bộ tiếng Anh mới `p2x_caoen` (379 tệp, 46 nhóm kênh, cào 11–13/12).
- Trạng thái: **bản thử, chưa gắn vào sản phẩm.** P1 quyết định cách đọc kho.

## Khác v2

| | v2 (03/12) | v3 (13/12) |
|---|---|---|
| Tệp thật nguyên bản vi | 492 tệp / 35 nhóm kênh | 492 tệp / 35 nhóm kênh (không đổi) |
| Tệp thật nguyên bản en | 150 tệp / 12 nhóm kênh | **341 tệp / 35 nhóm kênh** (thêm 23 nhóm của `p2x_caoen`) |
| Tổng thành viên | 1 983 | 2 174 |
| Nhóm giữ riêng | đã bỏ | đã bỏ. Riêng `p2x_caoen`: bỏ 23 / 46 nhóm theo cùng luật crc32 (xem dưới) |

Bộ `p2x_caoen` chưa có trong luật giữ riêng của nhóm (`lanes/P2/nguong_gop/giu_rieng.py`, `BO_GIU`); việc thêm vào chờ P0 chốt. Để kho không chứa tệp mà sau này có thể thành tập đo chung, kho v3 vẫn bỏ các nhóm `crc32('giu_rieng:<nhom>') % 3 == 0` của bộ này. Khi P0 thêm `p2x_caoen` vào `BO_GIU`, danh sách thành viên giữ nguyên.

Tệp `refbank_signals.json` chung của sản phẩm không bị ghi đè; kho nằm ở đường dẫn riêng này.

## Trong gói có gì

Cùng các tệp, cùng định dạng với v1 / v2:
- `refbank_signals.json`: phân vị 0–100 của 5 số đo tín hiệu.
- `refs_diem.json`: phân vị điểm 9 chuyên gia, riêng vi / en.
- `theo_hang.json`: các bảng trên tính riêng từng hàng «Nhãn 01 phủ những gì».
- `thanh_vien.json`, `card.json`, `DO_PHU.md`.

Hai bảng mặc định chỉ tính trên 833 tệp thật nguyên bản. `v6.product.refbank.rank` chạy được trên mọi bảng.

## Độ phủ

Mọi hàng đạt đích (≥ 10 tệp, ≥ 5 nhóm kênh), trừ một ô như ở v2: **khử ồn đơn sơ của ứng dụng, tiếng Anh, 7 tệp / 5 nhóm**. Bộ cào mới không lấp được ô này vì nó chỉ có tệp nguyên bản. Muốn đủ cần áp WebRTC NS mức ≤ 2 lên tệp tiếng Anh không giữ riêng; gói `webrtc-noise-gain` hiện chưa cài được trên máy P2. Bảng đầy đủ ở `DO_PHU.md`.

## Tệp thật tiếng Anh ngoài đời so với kho hiện tại (tệp thật tự nhiên)

Số tiếng Việt không đổi so với v2. Với tiếng Anh, số nhóm kênh gần gấp ba nên các con số dưới đây vững hơn v2:

| Điểm | Trung vị kho hiện tại | Trung vị v2 → v3 | Bị kho hiện tại ghi «bất thường», v2 → v3 (kỳ vọng 10 %) | ≥ p99 của kho hiện tại, v2 → v3 (kỳ vọng 1 %) |
|---|---|---|---|---|
| khử ồn cả tệp (`nen`) | 0,559 | 0,391 → **0,621** | 30 % → 30 % | 4,0 % → **8,2 %** |
| đổi giọng cả tệp (`giong`) | 0,382 | 0,618 → 0,537 | 33 % → 26 % | 15,3 % → **10,9 %** |
| đổi giọng đoạn (`voi`) | 0,004 | 0,011 → 0,012 | 18 % → 16 % | 13,3 % → **10,6 %** |
| sàn nhiễu cả tệp (`nf_file`, số đo) | −60,1 dB | → −59,7 dB | → 12 % | → 5,9 % |

Kết luận không đổi: với kho tự nhiên, khoảng một phần mười tệp thật tiếng Anh ngoài đời có điểm `giong` / `voi` vượt p99. Hồ sơ sẽ ghi những tệp đó «rất bất thường» dù chúng là tệp thật. Trung vị điểm `nen` của tiếng Anh tăng so với v2; chưa tách được nguyên nhân.

## Chưa xong — phải làm trước khi gắn vào sản phẩm

1. **Bảng điểm chuyên gia chấm bằng GPU fp32.** Theo P0 (câu 10), bảng này phải chấm lại bằng int8 khi ghép. Bảng số đo tín hiệu không phụ thuộc mô hình nên dùng được ngay.
2. **Nhãn là «01 có khả năng»**; chưa có tệp tự thu.
3. **Hàng 1–5 là giả lập bằng ffmpeg** trên tệp thật, chưa qua ứng dụng thật. Các hàng này vẫn lấy từ bộ lành tính cũ (12 nhóm en), chưa có bản cho `p2x_caoen`.
4. **Chỉ dùng để hiển thị phân vị** trong hồ sơ (cờ «bất thường» không đổi nhãn tệp). Không dùng kho này để đặt ngưỡng hay chọn mô hình.

## Tái tạo

```
PYTHONPATH="$PWD/.cache/gpu_lib" bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/kho_that/dung_kho.py --phien-ban v3 --gpu
```

Cần bốn lượt e2e trong `.tmp_v6/`: `_p2_scrape_all_gpu`, `_p2_lanh_gpu`, `_p2_caovi2_gpu`, `_p2_caoen3_gpu`. Chạy khoảng 6 phút.
