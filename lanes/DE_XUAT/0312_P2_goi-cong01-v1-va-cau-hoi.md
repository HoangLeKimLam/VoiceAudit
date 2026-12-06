# 0312 · P2 · Gói cổng 01 bản 1 (`experts/P2/cong01_v1/`) — ba câu hỏi trước khi ghép vào K7

Gói đã sẵn sàng để P0 ghép thử. Trước khi chốt, P2 cần P0 trả lời ba câu dưới đây, vì cả ba thuộc phạm vi P0 (điểm vận hành, ngưỡng sản phẩm, chính sách dữ liệu). Chi tiết số đo: `lanes/P2/BAO_CAO_0212.md` mục 7 và 8, `lanes/P2/cong01/DONG_GOI_CONG01.md`, `lanes/P2/cong01/KET_QUA_CONG01.md`.

**Cách trả lời:** ghi vào dòng «P0 trả lời» dưới mỗi câu; chỉ cần chọn (a / b / …) hoặc một câu ngắn.

- **Lane / người đề xuất:** P2 / Nhật
- **Muốn đổi gì:** cắm cổng 01 vào K7 theo luật tạm đã duyệt ở câu 8 (tệp dưới ngưỡng cổng mà đang mang nhãn 02 / 03 → 01, bỏ mọi dòng; nhãn 04 giữ nguyên).
- **Gói gồm:** `score.py` (chỉ numpy, chạy CPU, không mạng, không đọc wav — chỉ đọc điểm khung 6 kênh và 3 đầu cả tệp sản phẩm đã có), `signs.py` (3 dấu hiệu kèm phân vị so với tệp thật, cho K9), `card.json`, `README.md`, `tests/` (14/14). Trọng số 5 fold × 3 hạt giống (`weights/cong01_c.npz`, 141 KB), ngưỡng (`weights/nguong.json`), kho phân vị (`weights/kho_that.json`) và OOF H3 đủ 9 010 id natvi / naten (`oof_cong01.pkl`) **đã đưa lên nhánh `lane/p2` ngày 06/12** bằng `git add -f`, vì `.gitignore` chung chặn `weights/`, `*.pkl`, `*.npz`. `.gitignore` không bị sửa. Đây là ngoại lệ so với quy ước của nhóm; nếu P0 muốn giữ quy ước, P2 sẽ gỡ khỏi git và gửi theo gói dữ liệu. `tests/mau.pkl` vẫn chưa ở trên git.
- **Vì sao** (OOF, GPU fp32; số nộp int8 do P0 chạy khi ghép):

| | AUC tự nhiên vi / en | AUC ngoài đời vi / en | Tệp thật bị cổng báo: tự nhiên vi / en · ngoài đời vi / en |
|---|---|---|---|
| Baseline hồi quy logistic | 0,778 / 0,899 | 0,795 / 0,863 | 17,0 / 10,0 · 4,7 / 26,8 % |
| **Cổng 01 bản 1** | **0,848 / 0,936** | **0,861 / 0,909** | 18,6 / 10,3 · 3,9 / 20,4 % |

- **Ghép thử trên tập tự nhiên** (trước → sau khi cắm cổng):

| Ngân sách | vi Req 2 | vi Req 4 | en Req 2 | en Req 4 |
|---|---|---|---|---|
| ns3 | 0,448 → 0,399 | 4,9 → 4,2 % | 0,600 → 0,593 | 3,2 → 2,7 % |
| F | 0,561 → 0,486 | 9,6 → 7,3 % | 0,712 → 0,692 | 7,1 → 4,0 % |

  Tiếng Anh: vu oan giảm, Req 2 tụt ≤ 2 điểm (trong mức 5). Tiếng Việt: Req 2 tụt 4,9 điểm ở ns3 và 7,5 điểm ở F (vượt mức 5). AUC 0,98 chưa đạt ở cả hai.
- **Kiểm tra:** logit torch (GPU) và numpy lệch tối đa 1,75e-6 trên 9 010 tệp; đặc trưng `score.py` trùng tuyệt đối mã học; agent rà mã không thấy rò rỉ fold; phần cổng tốn 1,4 ms cho tệp 300 s.
- **Ảnh hưởng tới lane khác:** K7 (P0) thêm một bước; K9 (P1) có thể dùng `signs.py`. Không sửa tệp của lane nào.
- **Cách quay lại:** bỏ bước cổng ở K7; không gì khác phụ thuộc vào gói.
- **Tái tạo:** `PYTHONPATH="$PWD/.cache/gpu_lib" bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/cong01/dong_goi.py` (GPU), rồi `... dong_goi.py mau`; test: `python experts/P2/cong01_v1/tests/test_cong01.py`.
- **Chưa chạy:** tập đo chung (10 vi + 12 en nhóm giữ riêng). P2 sẽ chạy **một lần** sau khi P0 chọn cấu hình ở các câu dưới.

---

## Câu 1. Bật cổng cho cả hai ngôn ngữ, hay chỉ tiếng Anh?

- **Vì sao hỏi:** ở tiếng Việt, cổng báo 18,6 % tệp thật tự nhiên (đích ≤ 10 %) và làm Req 2 tụt quá 5 điểm ở điểm F. Ở tiếng Anh cổng đạt cả hai điều kiện này.
- **Lựa chọn:**
  - (a) Bật cả hai ngôn ngữ như gói hiện tại.
  - (b) Chỉ bật tiếng Anh ở bản 1; tiếng Việt chờ xử lý fold VSS (câu 3).
  - (c) Chưa bật ngôn ngữ nào.
- **P2 đề nghị:** (b), trừ khi câu 3 chọn chia lại fold.
- **Nếu chưa có trả lời:** P2 giữ gói như hiện tại, không đổi ngưỡng.
- **P0 trả lời:**

## Câu 2. Ngưỡng cổng có được tính thêm từ tệp thật ngoài đời không?

- **Vì sao hỏi:** ngưỡng hiện chỉ lấy phân vị 90 % điểm tệp thật **tự nhiên** cùng ngôn ngữ, fold khác (luật câu 8). Vì vậy cổng báo 20,4 % tệp thật ngoài đời tiếng Anh. Câu này cùng loại với câu 2 của `3011_P2_cau-hoi-tong-hop.md` (ngưỡng các kênh), nhưng cho riêng cổng. Cột «ngưỡng gộp» trong `lanes/P2/cong01/KET_QUA_CONG01.md` có số cho cách gộp.
- **Lựa chọn:**
  - (a) Giữ ngưỡng chỉ trên tệp thật tự nhiên.
  - (b) Gộp tệp thật ngoài đời (fold khác theo nhóm kênh) vào quần thể đặt ngưỡng.
  - (c) Lấy max của hai ngưỡng (tự nhiên, chỉ ngoài đời).
- **P2 đề nghị:** theo cùng lựa chọn P0 chốt cho ngưỡng các kênh, để cả hệ thống dùng một luật.
- **Nếu chưa có trả lời:** giữ (a).
- **P0 trả lời:**

## Câu 3. Có chia lại người nói VSS ra các fold không?

- **Vì sao hỏi:** toàn bộ 311 tệp thật VSS nằm ở fold 0 (`Ctx9.fold`), nên mô hình fold 0 chưa từng thấy tệp thật VSS nào. Tách theo nguồn (tệp thật, OOF):

| Nguồn | Fold | Số tệp | Bị cổng báo |
|---|---|---|---|
| vi `vss` | 0 | 311 | **39,5 %** |
| vi nguồn khác (`celeb`, `vox`, `vsasv`) | 0–4 | 480 | 6,0 % |
| en `edacc` | 0 | 41 | **53,7 %** |
| en `edacc` | 1–4 | 141 | 5–23 % |

  Bỏ VSS ra, tiếng Việt chỉ còn 6,0 %, trong mức 10 %. Như vậy 18,6 % là lỗi tổng quát sang nguồn chưa thấy, không phải lỗi luật cổng. Có thể đây cũng là một phần nguyên nhân vu oan tiếng Việt chung của các kênh (cùng dồn ở fold 0).
- **Bổ sung 06/12: VSS cũng là phần chính của Req 4 natvi, kể cả khi dùng ngưỡng «max».** P2 đo lại Req 4 trên OOF natvi (nhãn đã sửa theo câu 7, cùng thước với `ghep_thu`, không cắm cổng), so ngưỡng tự nhiên với ngưỡng «max» đang chờ P0 chốt (`3011_P2_cau-hoi-tong-hop.md` câu 2). Chi tiết: `lanes/P2/tham_do/KET_QUA_NATVI_MAX.md`.

| Ngân sách | Ngưỡng | Req 4 natvi cả bộ | Req 4 natvi bỏ VSS | Vu oan tệp VSS | Req 2 natvi |
|---|---|---|---|---|---|
| ns3 | tự nhiên | 4,9 % (0,9–7,6) | 1,8 % (0,7–3,2) | 31 / 314 | 44,8 % |
| ns3 | max | 4,2 % (0,4–7,0) | **1,0 %** (0,2–2,1) | 30 / 314 | 37,9 % |
| F | tự nhiên | 9,6 % (3,1–13,9) | 4,5 % (2,7–6,7) | 56 / 314 | 56,1 % |
| F | max | 7,5 % (1,6–11,6) | **2,7 %** (1,4–4,4) | 48 / 314 | 51,4 % |

  - Bỏ VSS ra, natvi đạt Req 4 ≤ 3 % với ngưỡng «max» ở cả hai ngân sách.
  - Ở ns3, 30 / 35 tệp vu oan là VSS, và cả 30 thuộc **một người nói** (`vss:nguyenkhangofficial`). Vì vậy khoảng tin cậy của cả bộ rất rộng.
  - 29 / 30 tệp VSS vu oan có dòng của **kênh ghép** (`03_ghep_giong_that`). Ngưỡng ghép tiếng Việt theo «max» bằng đúng ngưỡng tự nhiên (0,991), vì tệp ngoài đời có điểm ghép thấp hơn. Do đó chỉnh ngưỡng không chạm được phần này. Chỉ có hai cách: cho mô hình ghép thấy nguồn VSS (lựa chọn (a) dưới đây), hoặc P4 học thêm tệp thật VSS.
  - Đây là số thăm dò: ngưỡng «max» dùng ghi âm cào, là tập kiểm thử chung; điểm GPU fp32.
- **Lựa chọn:**
  - (a) Chia lại người nói VSS (và `edacc`) ra 5 fold; mọi lane học lại theo fold mới.
  - (b) Chỉ cổng 01 dùng fold riêng chia lại cho VSS; các lane khác giữ `Ctx9.fold`.
  - (c) Giữ nguyên fold.
- **P2 đề nghị:** (a) nếu P0 thấy đáng học lại; nếu không thì (c) kèm câu 1 chọn (b).
- **Nếu chưa có trả lời:** P2 không đổi fold.
- **Giá nếu chọn (a) / (b):** P2 chạy lại `dong_goi.py` trên GPU; (a) kéo theo mọi lane học lại.
- **P0 trả lời:**
