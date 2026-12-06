# kho_that_v2 — kho phân vị tệp thật ngoài đời (P2 → P1, P0)

Kho để hồ sơ (K9) ghi «phân vị so với tệp thật» dựa trên ghi âm thật ngoài đời. Ngày dựng: 03/12/2026. Bản này thay `kho_that_v1` theo điều kiện P0 đặt ngày 01/12 (câu 3 và câu 10). Trạng thái: **bản thử, chưa gắn vào sản phẩm.** P1 quyết định cách đọc kho.

## Khác v1

| | v1 (27/11) | v2 (03/12) |
|---|---|---|
| Nhóm giữ riêng (tập đo chung, `lanes/P2/nguong_gop/GIU_RIENG.md`) | có trong kho | **đã bỏ**, kể cả các bản lành tính ghép cặp sinh từ nhóm đó |
| Tệp thật nguyên bản vi | 285 tệp / 8 nhóm kênh | **492 tệp / 35 nhóm kênh** (thêm 27 nhóm mới của `p2x_caovi`) |
| Tệp thật nguyên bản en | 303 tệp / 20 nhóm kênh | 150 tệp / 12 nhóm kênh |
| Tổng thành viên | 2 260 | 1 983 |
| Ghi «01 có khả năng» trong thẻ | có | có (`card.json` → `do_tin_cay_nhan`, `refbank_signals.json` → `nguon`) |

Tệp `refbank_signals.json` chung của sản phẩm không bị ghi đè; kho nằm ở đường dẫn riêng này.

## Trong gói có gì

Cùng các tệp, cùng định dạng với v1:
- `refbank_signals.json`: phân vị 0–100 của 5 số đo tín hiệu.
- `refs_diem.json`: phân vị điểm 9 chuyên gia, riêng vi / en.
- `theo_hang.json`: các bảng trên tính riêng từng hàng «Nhãn 01 phủ những gì».
- `thanh_vien.json`, `card.json`, `DO_PHU.md`.

Hai bảng mặc định chỉ tính trên 642 tệp thật nguyên bản. `v6.product.refbank.rank` chạy được trên mọi bảng.

## Độ phủ

Đạt đích (≥ 10 tệp, ≥ 5 nhóm kênh) ở mọi hàng, trừ một ô: **khử ồn đơn sơ của ứng dụng, tiếng Anh, chỉ còn 7 tệp / 5 nhóm**, vì nhóm giữ riêng lấy đi phần còn lại. Muốn đủ cần áp WebRTC NS mức ≤ 2 lên thêm tệp `scrapeen` không giữ riêng. Bảng đầy đủ ở `DO_PHU.md`.

## Tệp thật ngoài đời so với kho hiện tại (tệp thật tự nhiên)

| Số đo / điểm | Ngôn ngữ | Trung vị kho hiện tại | Trung vị kho v2 | Tệp ngoài đời bị kho hiện tại ghi «bất thường» (kỳ vọng 10 %) | ≥ p99 của kho hiện tại (kỳ vọng 1 %) |
|---|---|---|---|---|---|
| sàn nhiễu cả tệp (`nf_file`) | vi | −45,8 dB | −58,8 dB | **47 %** | 0,6 % |
| điểm khử ồn cả tệp (`nen`) | vi | 0,415 | 0,770 | **44 %** | **20,1 %** |
| điểm đổi giọng cả tệp (`giong`) | vi | 0,490 | 0,626 | 30 % | **10,6 %** |
| điểm khử ồn cả tệp (`nen`) | en | 0,559 | 0,391 | 30 % | 4,0 % |
| điểm đổi giọng cả tệp (`giong`) | en | 0,382 | 0,618 | 33 % | **15,3 %** |
| điểm đổi giọng đoạn (`voi`) | en | 0,004 | 0,011 | 18 % | **13,3 %** |

Kết luận giữ như v1 và nay có trên 35 nhóm kênh tiếng Việt: nếu dùng kho tự nhiên, hồ sơ sẽ ghi «bất thường» cho gần một nửa tệp thật tiếng Việt ngoài đời.

## Chưa xong — phải làm trước khi gắn vào sản phẩm

1. **Bảng điểm chuyên gia chấm bằng GPU fp32.** P0 yêu cầu chấm lại bằng int8 (câu 10). P2 chỉ chạy GPU, nên việc này để P0 làm lúc ghép, hoặc P2 làm khi được giao lại. Bảng số đo tín hiệu không phụ thuộc mô hình nên dùng được ngay.
2. **Nhãn là «01 có khả năng»**; chưa có tệp tự thu.
3. **Hàng 1–5 là giả lập bằng ffmpeg** trên tệp thật, chưa qua ứng dụng thật.
4. **Chỉ dùng để hiển thị phân vị** trong hồ sơ (cờ «bất thường» không đổi nhãn tệp). Không đặt ngưỡng, không chọn mô hình trên kho này.

## Tái tạo

```
PYTHONPATH="$PWD/.cache/gpu_lib" bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/kho_that/dung_kho.py --phien-ban v2 --gpu
```

Cần ba lượt e2e `_p2_scrape_all_gpu`, `_p2_lanh_gpu`, `_p2_caovi2_gpu` trong `.tmp_v6/`. Chạy khoảng 5 phút.
