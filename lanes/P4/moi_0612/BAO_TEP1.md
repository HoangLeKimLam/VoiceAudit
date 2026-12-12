# TEP1 — giải phẫu (không nghe) các tệp THẬT đang đặt ngưỡng ở nền DU

Viết 06/12 ~21:42, **TRƯỚC khi đo**. Luồng phân tích + đề xuất: không học mô hình, không chạy thước cuối, không dùng tập chỉ chấm. Mã: `experts/P4/n1206/tep1/`. Báo cáo: `experts/P4/dem/N1206_TEP1.md`. Cache: `experts/P4/cache/n1206_tep1/`.

**Số đã thấy trước khi đặt luật:** N1206_B1E (danh sách nhóm top 5 DU / MULCQG_DU, K1 / K2, định giá giả định; tệp vi đặt ngưỡng không có K1 / K2; 0126 có nhảy mẫu r 73,8 @ 6,055 s), danh sách nghe 24/11 (`N1124_DANH_SACH_NGHE.md`, ghi chú ảnh phổ), BAO_LS (0412 / 0247 / 0064 không phải lặng số), N1205_TEP_0130. Chưa thấy số đo nào của TEP1.

## 1. Nhóm xét (đặt trước)
- Nền DU: bound `gt_p4_w6b2m3_<s>_ns005`, s ∈ {vft4v, vft4vs1, vft4vs2}, đọc trong cây `VA_i8du`. Tập tệp thật = `ctx.real` của Ctx9 (natvi gốc không VSS, naten gốc) lấy từ `cache/n1206_b1e/gia_du.json` (không tính lại).
- Điểm tệp = max khung của cột (0 = ghép, 1 = xoá). Mỗi (nền, cột, ngôn ngữ): top 10 tệp thật theo điểm tệp. Nhóm (cột, ngôn ngữ) = hợp qua 3 nền.
- Bảng riêng: cột xoá MULCQG_DU (`gt_p4_w6b2m3mulcqg_<s>_ns005`), cùng cách.
- Mỗi tệp ghi: nguồn, độ dài, hạng toàn tập theo từng nền, thời điểm đỉnh theo từng nền, điểm − ngưỡng fold (ngưỡng = phân vị 0,995 «higher» của tệp thật cùng ngôn ngữ ở 4 fold khác — đúng `Ctx9.th`, ngưỡng gốc b0 / b1, chưa tính chia 0,4 % / 0,1 % của A2X), và «số ô ghim» = số ô (nền × fold, 15 ô) mà tệp nằm hạng 1–3 trong pool đặt ngưỡng của ô đó.
- Thời điểm đo: đỉnh từng nền; các đỉnh cách nhau ≤ 0,2 s gộp làm một (lấy trung vị). Tệp có nhiều đỉnh khác nhau ⇒ đo từng đỉnh, lớp của tệp = hợp các đỉnh.

## 2. Phép đo (không nghe, không nhìn ảnh)
Sóng int16 16 kHz. L = [t − 1, t), R = (t, t + 1] (cắt theo biên tệp; cần ≥ 0,3 s mỗi phía, không đủ ⇒ phép đo hai phía = trống). N = [t − 0,1, t + 0,1].

| nhóm (lớp) | mã | phép đo |
|---|---|---|
| A đường bao | a1 | max \|Δ\| mức dB giữa hai khung 5 ms liền nhau trong N (mức kẹp dưới ở p5 của tệp) |
| | a2 | độ sâu khe: min(mức TB 50–150 ms trước, 50–150 ms sau) − min mức khung 10 ms trong [t − 0,05, t + 0,05] |
| | a3 | \|mức công suất TB của L − của R\| (dB) |
| B nền | b1 | \|p10 mức khung 20 ms của L − của R\| (đổi mức nhiễu nền) |
| | b2 | khoảng cách phổ nền: RMS (dB) hiệu log-mel 40 dải TB của 25 % khung năng lượng thấp nhất L vs R, sau khi trừ mức TB (chỉ đổi hình dạng phổ) |
| | b3 | \|Δ dB\| năng lượng dải 20–150 Hz L vs R (ù / nhạc trầm bật tắt) |
| C lời | c1 | nhảy F0: \|trung vị F0 hữu thanh [t − 0,25, t) − (t, t + 0,25]\| (bán cung; F0 tự tương quan 40 ms, 60–400 Hz; cần ≥ 3 khung hữu thanh mỗi phía) |
| | c3 | chồng tiếng (proxy hai cao độ): tỉ lệ khung có năng lượng trong [t − 0,25, t + 0,25] mà hàm tự tương quan có hai đỉnh ≥ 0,3 với tỉ số trễ không gần (±6 %) 1/3, 1/2, 2/3, 3/2, 2, 3 |
| | c2 | (mô tả, KHÔNG xếp lớp) tỉ lệ khung hữu thanh 0,1 s trước / sau ⇒ lời–lời / lời–lặng / … |
| D đổi người / kênh | d1 | khoảng cách cos của MFCC 1–19 trung bình (khung có mức ≥ p50 của tệp) L vs R; cần ≥ 10 khung mỗi phía. (Không có cache khung XLS-R trong kho ⇒ dùng MFCC như giao việc cho phép.) |
| E lưới codec | e1 | max z lưới trong N, max qua giả thuyết (vi `n1206_luoimuk` hoặc `n1205_luoimu`, en `n1206_luoimuke`) |
| F tiếng bật / cắt biên | f1 | max trong N của (mức khối 2 ms − trung vị mức khối 2 ms trong ±25 ms quanh nó) |
| | f2 | số mẫu \|x\| ≥ 32 000 trong N |
| G biên tệp | g | t ≤ 0,3 s hoặc dài − t ≤ 0,3 s (luật trực tiếp, không phân vị) |

**Nền ngẫu nhiên:** cùng phép đo tại 2 vị trí ngẫu nhiên đều trong [0,3; dài − 0,3] của MỌI tệp thật cùng ngôn ngữ (natvi gốc không VSS ≈ 521, naten gốc ≈ 639), hạt giống cố định. Mỗi phép đo báo giá trị + phân vị so nền.

**Luật xếp lớp (đặt trước):** lớp X được gán cho một đỉnh khi có ít nhất một phép đo của nhóm X > phân vị 99 của nền ngẫu nhiên cùng ngôn ngữ (f2: cần > p99 VÀ > 0). Nhiều lớp ⇒ ghi hết. Không lớp nào (kể cả G) ⇒ «chưa rõ». Báo kèm tỉ lệ «≥ 1 lớp» trên chính nền ngẫu nhiên (mức báo động giả của luật, ~10 phép đo × 1 %) để đọc đúng.

**Báo kèm (không dùng xếp lớp):** tỉ lệ bắn từng lớp tại mối THẬT (mối xoá và mối ghép của tệp sửa natvi không VSS / naten, mẫu ≤ 200 mỗi loại × ngôn ngữ) — đó là rủi ro «âm khó lớp X dạy mô hình bỏ qua cả mối thật».

## 3. Tổng hợp
Bảng lớp × (cột, ngôn ngữ): số tệp, số ô ghim (hạng 1–3). So với `cache/n1206_b1e/kb.json` (K1, K2): tệp có K1 / K2 = «vết cắt thật từ nguồn» (việc của P0); tệp không K1 / K2 = «báo nhầm của mô hình» (việc của lane).

## 4. Đề xuất (không chạy)
Lớp «báo nhầm của mô hình» có ≥ 3 tệp ⇒ công thức âm khó (nguồn ngoài bộ đo, tham số, số mẫu), cột học, GPU ước, cổng đề nghị, trần lãi.
**Trần lãi = GIẢ ĐỊNH, lạc quan:** tỉ lệ bắt proxy (mối có đỉnh cột trong ±0,5 s ≥ ngưỡng fold, không qua giải mã A2X) khi bỏ k tệp đầu bảng thuộc lớp đó khỏi tập đặt ngưỡng, TB 3 nền DU; kèm đường «bỏ k tệp đầu bất kể lớp» để so với số 24/11. Tệp được chọn theo điểm ⇒ lạc quan.
Đối chiếu các lớp đã làm âm khó: TR (tiếng bật MUSAN 0,08–0,35 s), B2 (rút lặng lành tính), HN, B4V — không đề xuất trùng.

## Kết quả (06/12 21:54, `experts/P4/dem/N1206_TEP1.md`)

Luật trên giữ nguyên, không đổi sau khi có số. Thêm sau khi có số (chỉ mô tả, không đặt trước): phụ lục m*, phép kiểm trùng đỉnh hai cột, trần riêng từng tệp.

- **Lượt ghim không gọi được tên cơ chế:** 117 / 180 = 65 %. Theo nhóm: xoá vi 20 / 45, xoá en 39 / 45, ghép vi 41 / 45, ghép en 17 / 45.
- **Tệp ghim có cơ chế đo được:**
  - lớp A: vi `0412` (khe 34,8 dB giữa lời), en `nen_toan_cuc_0290` (khe 48 dB), en `0125` (rơi 25,9 dB, sát ngưỡng);
  - lớp E: vi `vsasv_0045` (z 4,4, yếu), en `0268` (K1 của B1E).
- **Bộ phép đo không nghe gần như mù với mối thật nếu bỏ lưới:** bắn ở 13 % mối xoá vi, so với 9 % ở vị trí ngẫu nhiên.
- **Không lớp «báo nhầm của mô hình» nào vừa có ≥ 3 tệp vừa ghim ngưỡng.** Riêng lớp A ở xoá vi có 4 tệp, trần proxy +0,026, nhưng A bắn ở mối thật nhiều gấp 2–5 lần ⇒ không đề nghị chạy GPU. Đề nghị nghe nhóm «chưa rõ» (nhánh B).
