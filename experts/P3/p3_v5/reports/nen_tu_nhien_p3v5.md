# Kiểm định tiếng nền tự thay đổi (`p3nen_tn`) & khử ồn WebRTC 1–2 một đoạn — `p3_v5` (luật P0 01/12)

Dùng ngưỡng OOF hệ thống trên tệp thật `natvi`/`naten`: `B_can_bang` (0,5 % FA) và `C_nhay` (1,5 % FA, tương đương điểm nhạy sản phẩm).

| Tình huống | Nhãn đúng | VI `B` (0,5 %) | VI `C` (1,5 %) | EN `B` (0,5 %) | EN `C` (1,5 %) |
|---|---|---:|---:|---:|---:|
| quạt / điều hoà tắt đột ngột (1 mép) | `01` | 1.0% | 4.0% | 0.0% | 1.0% |
| quạt bật đột ngột (1 mép) | `01` | 1.0% | 2.0% | 0.0% | 2.0% |
| quạt tắt dần 1,5–2,5 s (1 mép) | `01` | 2.0% | 3.0% | 1.0% | 1.0% |
| tiếng đóng cửa | `01` | 0.0% | 0.0% | 0.0% | 0.0% |
| **đổi thiết bị giữa chừng** (cắt cao tần, −4 dB, đổi nền — 1 mép) | `01` | 0.0% | 3.0% | 0.0% | 2.0% |
| ứng dụng khử ồn cả tệp WebRTC mức 1–2 (có đoạn bắt nhịp) | `01` | 1.0% | 2.0% | 0.0% | 0.0% |
| *đối chứng dương: khử ồn thật 1 đoạn 1,5–2,5 s (2 mép)* | `02` | 96.0% | 100.0% | 98.0% | 99.0% |
| *đối chứng dương (`p3nen`): khử ồn 1 đoạn WebRTC mức 1* | `02` | 95.7% | 97.8% | 90.8% | 99.0% |
| *đối chứng dương (`p3nen`): khử ồn 1 đoạn WebRTC mức 2* | `02` | 97.2% | 100.0% | 99.0% | 100.0% |

- Vu oan kênh `voi` trên `doi_thiet_bi` (điểm `B`): VI = **`0.0%`**, EN = **`0.0%`**.
