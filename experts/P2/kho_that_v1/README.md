# kho_that_v1 — kho phân vị tệp thật ngoài đời (P2 → P1, P0)

Kho này để hồ sơ (K9) ghi «phân vị so với tệp thật» dựa trên **ghi âm thật ngoài đời**, thay cho kho hiện tại dựng từ 400 tệp thật tự nhiên. Ngày dựng: 27/11/2026. Trạng thái: **bản thử để P1 / P0 xem định dạng và số liệu, chưa gắn vào sản phẩm** (lý do ở mục «Chưa xong»).

## Trong gói có gì

| Tệp | Nội dung | Thay cho |
|---|---|---|
| `refbank_signals.json` | phân vị 0–100 của 5 số đo tín hiệu (`nf_file`, `tilt_file`, `noise_step`, `inout_nf`, `inout_tilt`), riêng vi / en | `.tmp_v6/results/refbank_signals.json` |
| `refs_diem.json` | phân vị 0–100 của điểm 9 chuyên gia (ghep, xoa, den, voi, spl, ttsr, nen, giong, ttsf), riêng vi / en | mục `refs` trong `thresholds_v9F.json` |
| `theo_hang.json` | hai loại bảng trên, tính riêng cho từng hàng «Nhãn 01 phủ những gì» | — (mới) |
| `thanh_vien.json` | danh sách 2 260 tệp thành viên: id, ngôn ngữ, hàng, điều kiện, nhóm kênh, tệp gốc, fold, nhãn hệ thống trả | — |
| `card.json` | thẻ: số tệp, số nhóm kênh, fold, độ phủ từng hàng, cấu hình chấm, giới hạn | — |
| `DO_PHU.md` | bảng độ phủ và bảng so với kho hiện tại (sinh tự động) | — |

Hai tệp đầu **cùng khoá, cùng dạng** với thứ sản phẩm đang đọc (mỗi bảng 101 điểm, không giảm); `v6.product.refbank.rank` chạy được trên mọi bảng. Hai bảng mặc định chỉ tính trên 588 tệp thật **nguyên bản** (vi 285 tệp / 8 nhóm kênh, en 303 tệp / 20 nhóm kênh).

## Độ phủ

Cả sáu hàng «Nhãn 01 phủ những gì», cả hai ngôn ngữ, đều đạt đích ≥ 10 tệp và ≥ 5 người nói (bảng đầy đủ: `DO_PHU.md`). Hàng mỏng nhất là khử ồn đơn sơ của ứng dụng: vi 20 tệp / 6 nhóm kênh, en 14 tệp / 9 nhóm kênh.

## Vì sao cần đổi kho

Dùng kho hiện tại, hồ sơ sẽ ghi «bất thường» (ngoài khoảng p5–p95) cho rất nhiều tệp thật ngoài đời, dù kỳ vọng chỉ 10 %:

| Số đo / điểm | Ngôn ngữ | Trung vị kho hiện tại | Trung vị tệp ngoài đời | Tệp ngoài đời bị ghi «bất thường» | Tệp ngoài đời ≥ p99 của kho hiện tại (kỳ vọng 1 %) |
|---|---|---|---|---|---|
| sàn nhiễu cả tệp (`nf_file`) | vi | −45,8 dB | −59,9 dB | **52 %** | 1,1 % |
| điểm khử ồn cả tệp (`nen`) | vi | 0,415 | 0,746 | **41 %** | **17,9 %** |
| điểm đổi giọng cả tệp (`giong`) | vi | 0,490 | 0,643 | 34 % | **14,0 %** |
| điểm khử ồn cả tệp (`nen`) | en | 0,559 | 0,432 | 29 % | 4,6 % |
| điểm đổi giọng cả tệp (`giong`) | en | 0,382 | 0,589 | 27 % | **10,9 %** |
| điểm đổi giọng đoạn (`voi`) | en | 0,004 | 0,008 | 16 % | **10,2 %** |
| bậc sàn nhiễu hai bên đoạn (`noise_step`) | vi | 6,3 dB | 9,5 dB | 23 % | 11,6 % |

Ghi âm thật tiếng Việt ngoài đời có nền yên hơn tệp tự nhiên của nhóm 14 dB. Cột cuối cũng cho thấy vu oan đến từ đâu: các đầu cả tệp và kênh đổi giọng đoạn cho tệp thật ngoài đời điểm cao hơn hẳn tệp thật tự nhiên.

## Chưa xong — phải làm trước khi gắn vào sản phẩm

1. **Bảng điểm chuyên gia chấm bằng GPU fp32**, khác cấu hình phát hành (int8 trên CPU). Phải chấm lại bằng int8 rồi dựng lại `refs_diem.json`. Bảng số đo tín hiệu không phụ thuộc mô hình nên dùng được ngay.
2. **Nhãn là «01 có khả năng»**: tệp cào đã qua QC, chưa phải tệp chắc chắn 01. Chưa có tệp tự thu (`source = "tuthu"`).
3. **Hàng 1–5 là giả lập bằng ffmpeg** trên tệp thật, chưa qua ứng dụng thật. Hàng 6 là WebRTC NS áp lên tệp cào.
4. **Tiếng Việt chỉ 8 nhóm kênh**, tất cả từ YouTube.
5. **Bộ cào là tập kiểm thử của nhóm.** Kho chỉ dùng để ghi phân vị trong hồ sơ; cờ «bất thường» không đổi nhãn tệp. Không dùng kho này để đặt ngưỡng. Xin P0 xác nhận cách dùng này là được.

## Tái tạo

```
PYTHONPATH="$PWD/.cache/gpu_lib" bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/kho_that/dung_kho.py --gpu
```

Cần hai lượt e2e `_p2_scrape_all_gpu` và `_p2_lanh_gpu` trong `.tmp_v6/`. Chạy khoảng 5 phút. Bỏ `--gpu` vẫn chạy được nhưng chậm gấp 10 lần.
