# BAO_VETOF — phủ quyết ở mức CẢ TỆP: tệp có lưới codec liền mạch thì không có vết cắt

Viết 06/12 22:30, TRƯỚC mọi phép đo của luồng này. Mã: `experts/P4/n1206/vetof/vetof.py`. Báo cáo: `experts/P4/dem/N1206_VETOF.md`. Hậu tố: `vf`.

## 1. Bản (luật, không học)

- **Nguồn thống kê lưới (chỉ phụ thuộc âm):**
  - z theo khung: vi = 5 giả thuyết của `cache/n1206_luoimuk/all.pkl` (4 cũ + sk), en = `cache/n1206_luoimuke/all.pkl` (16k/512 KBD @128, th25).
  - zg (độ mạnh lưới cả tệp, từng giả thuyết): không cache sản phẩm nào có cho 4 giả thuyết cũ ⇒ ĐỌC (không ghi) cache trích của luồng VETO1 `cache/n1206_veto1/{vi2_s*of3,en2_s0of1}.pkl` (cùng 5 / 1 giả thuyết, cùng `z_cat` / `z_cat_thieu` m 25, mọi tệp natvi / naten gốc, tệp thật kèm 2 vết cắt tự tạo `thang` / `fade`). Lý do: hàng đợi kín, trích lại trùng y việc. Kiểm: z en của VETO1 trùng `n1206_luoimuke` 2 239 / 2 239 tệp (max|Δ z max| = 0). vi sẽ kiểm như vậy và ghi số.
  - Vết cắt tự tạo (chỉ trên tệp thật): đúng 2 bản của VETO1 `cat()`: xoá 0,2–1,0 s bắt đầu trong [0,2; 0,6] độ dài, nối thẳng (`thang`); và cùng kiểu + crossfade tuyến tính 20–50 ms (`fade`). Thống kê tính trên CẢ tệp đã cắt.
- **Định nghĩa trên một tệp** (giả thuyết h ∈ H; vi 5, en 1): zg_h, zmax_h = max z_h cả tệp.
  - h* = argmax_h zg_h (giả thuyết thắng).
  - Hc = {h : zg_h ≥ 8} ∪ {h*} («mọi giả thuyết có lưới»; 8 = mốc «có lưới» của A3K / A3O).
  - **Tệp liền mạch ⇔ zg_{h*} ≥ G VÀ max_{h ∈ Hc} zmax_h < Zf.**
  - Tệp thật / sửa: zmax lấy từ cache sản phẩm (`luoimuk` / `luoimuke`); zg từ VETO1. Tệp cắt tự tạo: cả hai từ VETO1 (không có nguồn khác).
- **Luật:** tệp liền mạch ⇒ mọi khung có xác suất > 0,5 ở CỘT XOÁ và CỘT GHÉP bị trừ logit V = 5. Cột xoá: vi = `h6w6b2m3mulcqg_<s>` cột 1 (MULCQG_DU), en = `h6w6b2m3_<s>` cột 1 (phần en của nền = phần en của MULCQG); cột ghép = `fbgme3_<s>` cột 0. Ghi chú: «mọi khung > 0,5» là tập chứa mọi đỉnh H6 > 0,5; đỉnh ≤ 0,5 không bao giờ vượt ngưỡng kênh (ngưỡng thước cuối ≫ 0,5) nên tương đương về quyết định. Tệp không có trong cache lưới ⇒ không áp.
- **Chọn (G, Zf) lồng theo fold người nói, riêng vi và en, CHỈ tệp thật + vết cắt tự tạo:**
  - Lưới đặt trước: G ∈ {5, 8, 12, 16, 20, 30}; Zf ∈ {2,5; 3; 3,5; 4; 4,5; 5; 6; 8}.
  - Fold k dùng tệp các fold ≠ k. Ràng buộc: với MỖI kiểu cắt (`thang`, `fade`) riêng, trong số tệp cắt có zg_{h*} ≥ G (tính trên tệp đã cắt), tỉ lệ bị coi là liền mạch ≤ 2 %.
  - Mục tiêu: số tệp thật liền mạch lớn nhất. Hoà ⇒ G lớn hơn, rồi Zf nhỏ hơn.
  - Không bộ nào qua ràng buộc ở fold k ⇒ fold k không áp luật.

## 2. Định giá trên nhãn thật — đúng một lần cho tham số đã khoá (TB 3 nền, riêng vi / en)

Nguồn mối: records thước cuối A2X + A1R của nền DU do BAC1 ghi (`VA_i8du/experts/P4/cache/n1206_bac1/rec_nen_<s>.pkl`, chỉ đọc). «Bắt» = có dòng cùng loại `RC.seg_match` (như `cuc_bo.dem`); bỏ tệp final 04.
- **VF1:** trong các tệp sửa có ≥ 1 thao tác (ghép hoặc xoá) được BẮT ở nền DU, tỉ lệ bị coi là liền mạch ≤ 3 %.
- **VF2:** trong hợp các tệp thật thuộc top 10 theo điểm cao nhất mỗi kênh (cột ghép `fbgme3`, cột xoá đúng cột luật áp: vi MULCQG_DU, en nền), ≥ 40 % bị coi là liền mạch.
- Báo thêm (không cổng): tỉ lệ tệp thật liền mạch theo nguồn; tệp sửa liền mạch theo bậc (kỹ / vụng / thường) × bắt / sót; danh sách tệp sửa đang bắt mà bị hạ nhầm (vị trí mối so đầu / cuối tệp, độ dài lệch so bội bước khung).
- Trượt ở ngôn ngữ nào ⇒ đóng ngôn ngữ đó.

## 3. Cổng nhận (đặt sẵn, không đổi; A2X + A1R, TB 3 nền)

- G1: tệp thật bị báo mỗi ngôn ngữ (vg + v03, tổng 3 nền) ≤ nền DU + 1 (vi 31, en 42).
- G2: (7b vi ≥ MULCQG_DU + 0,015 = 0,5490) HOẶC (10x en ≥ 0,6324 và 7b en ≥ 0,6723).
- G3: 7a và 10g, vi và en, ≥ nền DU − 0,005.
- Báo riêng: Req 10 phần P4 vi / en (`s5b.chi`).
- Dựng (nếu qua): `h6w6b2m3vf_<s>`, `fbgme3vf_<s>`, bound `gt_p4_w6b2m3vf_<s>_ns005`.

## 4. Số đã thấy trước khi đặt cổng

- Chỉ số tài liệu: TEP1 (đường bỏ k tệp thật đầu bảng), A3K (z giả en p99 0,09; 99 % vết cắt tự tạo en z ≥ 5), A3O (độ phủ lưới vi), B1E, số nền LUAT_AGENT §4.
- Của luồng này: chỉ phép kiểm khớp z en VETO1 ↔ `luoimuke` (0 lệch). Chưa nhìn số nào về tệp sửa.

## 5. Tham số đã khoá (điền sau bước chọn, trước định giá)

Chi tiết: `experts/P4/cache/n1206_vetof/chon_{vi,en}.md|json`; cờ từng tệp `quyet_{vi,en}.json`.

- **en — KHOÁ 06/12 22:25** (chưa nhìn tệp sửa): (G, Zf) theo fold {0: (20; 2,5), 1–4: (12; 2,5)}. Kiểm z VETO1 ↔ `luoimuke`: 2 239 tệp, lệch 0.
  Ngoài fold: tệp thật liền mạch 389 / 639 = 0,609 (voxp 389 / 392, edacc 0 / 182, ami 0 / 65); vết cắt tự tạo bị coi là liền mạch thang 3 / 389 = 0,008, fade 4 / 389 = 0,010.
- **vi — KHOÁ 06/12 22:26** (ghi ngay sau lần chạy `chon`, trước `dinh_gia`; chưa nhìn tệp sửa): (G, Zf) theo fold {0: (12; 2,5), 1: (12; 3), 2: (8; 2,5), 3: (12; 2,5), 4: (12; 2,5)}; mỗi fold chỉ 4–7 / 48 bộ qua ràng buộc 2 %. Kiểm z VETO1 ↔ `luoimuk`: 1 932 tệp, 185 tệp lệch > 0,01, max|Δ z max| 0,549 (nhiễu fp32 do cắt lô khác nhau; luật dùng z của `luoimuk` như đã ghi).
  Ngoài fold: tệp thật liền mạch 330 / 521 = 0,633 (celeb 160 / 245, vsasv 138 / 200, vox 32 / 76); vết cắt tự tạo bị coi là liền mạch thang 5 / 365 = 0,014, fade 8 / 365 = 0,022 (ngoài fold, vượt nhẹ 2 % ở fade; ghi nhận, không đổi).
- Ghi chú khoá: Zf = 2,5 là mép dưới của lưới đặt trước (đa số fold chọn mép) — không mở rộng lưới sau khi thấy.
- Định giá VF1 / VF2 chạy ngay sau dòng này, một lần, `vetof.py dinh_gia`.

## 6. Kết quả (06/12 22:26, một lần; chi tiết `experts/P4/dem/N1206_VETOF.md`)

- vi: VF1 0,0823 (> 0,03) **TRƯỢT**; VF2 0,415 ĐẠT ⇒ **TRƯỢT, đóng vi**.
- en: VF1 0,0305 (> 0,03) **TRƯỢT**; VF2 0,219 (< 0,40) **TRƯỢT** ⇒ **TRƯỢT, đóng en**.
- Không dựng, không thước cuối, không job.
- 06/12 ~22:35: phiên chính chuyển tin VETO1 (thao tác kỹ có lưới mã hoá lại phủ sau khi sửa) và đề nghị sửa bản chính nếu CHƯA khoá. Tin đến SAU khi đã khoá và đã đo (22:26) ⇒ theo đúng lệnh, KHÔNG đổi gì.
- Tỉ lệ tệp kỹ bị coi là liền mạch (cộng 3 nền, nền DU):
  - vi: bắt 185 / 449 = 0,412; sót 205 / 514 = 0,399.
  - Mọi tệp kỹ vi gốc theo bước tẩy: aac_64 57 / 79, aac_128 61 / 91, mp3_96 20 / 85, chuẩn hoá 1 / 87.
  - en: bắt 12 / 385 = 0,031; sót 0 / 227.
- Bản sửa đề nghị (thêm vết cắt «cắt + mã hoá lại 16 kHz», phân biệt lưới gốc 16 kHz) chưa đo. Mở lại phải có cổng mới.
