# BAO_VETO1 — lưới codec làm bằng chứng PHỦ ĐỊNH (đặt trước)

Ghi lúc 06/12 ~21:58 (giờ máy), TRƯỚC khi có bất kỳ số nào trên nhãn mối thật cho luật này. Mã: `experts/P4/n1206/veto1/veto1.py`. Báo cáo: `experts/P4/dem/N1206_VETO1.md`.

## 1. Bản (luật chính xác; không học)

Áp cho từng cột điểm: cột GHÉP = `fbgme3_<s>` cột 0; cột XOÁ = `h6w6b2m3mulcqg_<s>` cột 1 (vi; phần en của tệp này = nền `h6w6b2m3_<s>`, đã kiểm 0 / 3 810 tệp en khác).

1. **Vùng ứng viên:** mỗi đoạn khung liền nhau có p ≥ 0,5 (khung 20 ms) = một vùng [a, b] (giây).
2. **Nguồn z:** cache mới `cache/n1206_veto1/` trích lại từ âm thanh (GPU) với ĐÚNG các giả thuyết của cache sản phẩm: vi = 5 giả thuyết của `n1206_luoimuk` (MP3 48k / 44,1k bước 576, AAC 44,1k / 48k bước 1024 cửa sổ sin, AAC 44,1k / 1024 sk = max(sin, KBD)), z_cat `zc25`; en = `n1206_luoimuke` (16k / 512 KBD gấp mod 128, `th25`). Mỗi giả thuyết thêm lưới CỤC BỘ: với u = q chuẩn hoá theo khung (trung vị / MAD qua độ lệch, như z_cat; chỉ khung có tin), cửa sổ W khung = 1 s: zl = max_o Σu[o, cửa sổ] / √(số khung có tin), ol = argmax_o (cửa sổ có < W / 2 khung có tin ⇒ zl = 0). Đã kiểm: z en trích lại trùng cache `n1206_luoimuke` (1 tệp, max 2,4609 = 2,4609).
3. **Giả thuyết thắng** của tệp = giả thuyết có zg (z lưới cả tệp) lớn nhất.
4. **Phủ quyết vùng [a, b]** khi CẢ BỐN điều kiện, đều dưới giả thuyết thắng:
   - (i) tệp có lưới mạnh: zg ≥ G;
   - (ii) có lưới cục bộ hai phía: cửa sổ 1 s kết thúc 2 khung trước a − 0,5 s và cửa sổ 1 s bắt đầu 2 khung sau b + 0,5 s đều có zl ≥ Lc (cửa sổ ra ngoài tệp ⇒ không phủ quyết);
   - (iii) hai phía CÙNG lưới: khoảng cách vòng giữa hai ol ≤ tol mẫu (theo chu kỳ lưới của giả thuyết; en: 128);
   - (iv) không có bước nhảy pha: max z_cat trong [a − 0,5; b + 0,5] < Zv.
5. **Phủ quyết** = logit của MỌI khung trong vùng giảm V = 5.
6. Tham số (G, Lc, Zv, tol) chọn theo fold (mục 2). Fold không có bộ nào thoả ràng buộc ⇒ không phủ quyết ở fold đó.

**Chỗ khác phần giao việc (chỉnh TRƯỚC khi nhìn nhãn mối thật, lý do kỹ thuật):**
- Vùng = đoạn p ≥ 0,5 cho CẢ HAI cột (không dùng bảng H6 cho cột xoá), và hạ CẢ VÙNG chứ không chỉ đỉnh ± 1 khung: ngưỡng kênh = điểm cao nhất của tệp thật; hạ 3 khung trong một vùng rộng hơn thì max tệp chỉ dời sang khung kế. Với cột ghép, vùng phủ cả đoạn ghép nên cửa sổ z [a − 0,5; b + 0,5] chứa cả hai mép.
- Thêm (iii): đây là phép thử vật lý trực tiếp «không có bước nhảy pha» (một vết cắt trong [a − 0,5; b + 0,5] làm lưới hai phía lệch (độ dài xoá mod chu kỳ), trừ khi lệch đúng bội chu kỳ). z_cat là thống kê cả tệp nên (iv) giữ theo phần giao việc nhưng không đủ một mình.
- «Lưới cục bộ» = zl cửa sổ 1 s nằm NGOÀI vùng ±0,5 s (không tính số khung có dấu lưới).

## 2. Chọn tham số (chỉ tệp THẬT + vết cắt TỰ TẠO trên tệp thật; lồng theo fold người nói)

- Lưới đặt trước: G ∈ {5, 8, 12, 20}; Lc ∈ {3, 4, 5, 6, 8}; Zv ∈ {3, 4, 5, 6, 8}; tol ∈ {0, 1} (200 bộ). V = 5, sàn vùng 0,5, lề 0,5 s, cửa sổ 1 s cố định.
- Vết cắt tự tạo: mỗi tệp thật (vi 521 không VSS; en 639) 2 vết, rng cố định theo số thứ tự tệp: «thẳng» (xoá 0,2–1,0 s, bắt đầu trong [0,2; 0,6] độ dài, nối thẳng) và «fade» (như thế + crossfade tuyến tính 20–50 ms). Mỗi vết cắt được thử ở 15 vùng giả [j + δ − h; j + δ + h], δ ∈ {−0,5; −0,25; 0; 0,25; 0,5} s, h ∈ {0; 0,25; 0,75} s; vết cắt tính là «bị phủ quyết» nếu BẤT KỲ vùng giả nào bị phủ quyết (bi quan).
- Fold k: giữ các bộ có tỉ lệ vết cắt tự tạo (tệp thật fold ≠ k) bị phủ quyết ≤ 1 %. Trong đó chọn bộ phủ quyết được nhiều nhất VÙNG CAO NHẤT của tệp thật fold ≠ k (mỗi tệp × kênh × 3 nền, vùng đỉnh ≥ 0,5; vùng cao nhất = vùng quyết định điểm tệp, tức đại lượng đặt ngưỡng). Hoà ⇒ ít vết cắt bị phủ hơn, rồi G lớn hơn, Lc lớn hơn, Zv nhỏ hơn, tol nhỏ hơn.
- Ghi ra `cache/n1206_veto1/chon_<lg>.json` và chép bộ tham số vào mục 5 dưới đây TRƯỚC khi chạy `v12`.

## 3. Định giá trên nhãn thật — đúng một lần cho bộ đã khoá (cổng không đổi; TB 3 nền, riêng vi và en)

Nguồn mối: thước cuối A2X + A1R của nền DU (`gt_p4_w6b2m3_<s>_ns005`, A1R `giai_ma_hoc_w6b2m3_<s>_ns005.pkl`), job `9f_veto1_03_ghi`. Vùng tính trên cột DU tương ứng.
- **V1:** trong các mối xoá và thao tác ghép đang được BẮT (có dòng cùng loại trùng theo `seg_match`), tỉ lệ có vùng bị phủ quyết (vùng của kênh tương ứng giao một dòng trùng, ±1 khung) ≤ 2 %.
- **V2:** top 10 tệp thật theo điểm cao nhất, mỗi kênh × ngôn ngữ (đếm theo cặp tệp × kênh, 20 cặp / ngôn ngữ / nền): ≥ 40 % có khung điểm cao nhất nằm trong vùng bị phủ quyết.
- Báo thêm (không phải cổng): mối đang SÓT bị phủ quyết; số tệp thật có lưới mạnh; phân phối z tại vùng cao nhất của tệp thật top 10 và tại mối đang bắt; bản tính trên nền MULCQG_DU cho vi.
- Trượt V1 hoặc V2 ở một ngôn ngữ ⇒ đóng ngôn ngữ đó (không dựng).

## 4. Cổng nhận (nếu dựng; đặt sẵn, không đổi; A2X + A1R, TB 3 nền)

Bản dựng: `h6w6b2m3vt_<s>` (từ `h6w6b2m3mulcqg_<s>`) + `fbgme3vt_<s>`, bound `gt_p4_w6b2m3vt_<s>_ns005`, A1R học lại trên bound mới (`cache/n1126_gmh/vt/`).
- G1: tệp thật bị báo mỗi ngôn ngữ (vg + v03, tổng 3 nền) ≤ nền DU + 1.
- G2: (7b vi ≥ MULCQG_DU + 0,015 = 0,5490) HOẶC (10x en ≥ nền DU + 0,02 = 0,6324 VÀ 7b en ≥ 0,6723).
- G3: 7a và 10g, vi và en, ≥ nền DU − 0,005.

## 5. Số đã thấy trước khi đặt cổng

- Số nền (LUAT_AGENT §4): W6B2M3_DU + A1R vi 7a 0,8238 / 7b 0,4739 / 10g 0,7311 / 10x 0,3453; en 7a 0,8714 / 7b 0,6773 / 10g 0,8332 / 10x 0,6124. MULCQG_DU 7b vi 0,5340.
- Từ `N1206_B1E.md` (đọc trước): tên và điểm các tệp thật đặt ngưỡng (vi xoá 0126 / vsasv_0045 / 0412; vi ghép 0114 / 0229 / 0141; en xoá 0423 / 0538 / 0549 / 0268), z lưới max của chúng (vi ≤ 4,4 với ba tệp đặt ngưỡng xoá). Không có số nào về mối thật dưới luật này.
- `N1206_A3O.md`: độ phủ lưới tệp thật celeb 0,90 / vsasv 0,84 / vox 0,68 (max 5 giả thuyết); `N1206_A3K.md`: en z giả p99 0,09.

## 6. Bản 2 (sửa 06/12 22:05, TRƯỚC khi có số nào trên nhãn mối thật; chỉ dựa trên tệp thật + vết cắt tự tạo)

- Chạy `chon --lg en` với bản 1 (cửa sổ lưới cục bộ cố định 1 s): cả 200 bộ đều có vết cắt tự tạo bị phủ ≤ 1 % (≈ 0,5 %, đúng sàn «độ dài xoá ≡ 0 mod 128»); bộ chọn (20, 8, 3, 0) ở mọi fold; vùng cao nhất tệp thật en bị phủ ngoài fold 14 / 116.
- Soi các vùng cao nhất tệp thật en (chỉ tệp thật): nhiều đỉnh cao nhất nằm SÁT MÉP tệp (0538 xoá: 0,68 s / 11,8 s; 0334: 1,04 s; 0599: 1,14 s; 0341: 11,92 / 13,56 s), nên cửa sổ 1 s + lề 0,5 s không vừa ⇒ zl = −1, không phủ quyết được. edacc / ami không có lưới (zg 2–6) — đúng như dự kiến, luật không áp.
- **Sửa (kỹ thuật, không đổi cổng):** lưới cục bộ mỗi phía dùng cửa sổ LỚN NHẤT trong {1 s; 0,5 s; 0,25 s} còn nằm trọn trong tệp (vẫn ngoài lề ±0,5 s, cách 2 khung). Trích lại cả hai ngôn ngữ (job `9f_veto1_04_trich2_vi_s*`, `9f_veto1_05_trich2_en`; cache `cache/n1206_veto1/{vi,en}2_*.pkl`); job bản 1 `9f_veto1_01_*` đã dừng tay (cache en bản 1 `en_s0of1.pkl` để nguyên). Lưới tham số, ràng buộc ≤ 1 %, mục tiêu, cổng V1 / V2 / G1–G3 giữ nguyên.

### Tham số đã khoá (điền 06/12 22:27 sau `chon`, TRƯỚC `v12`; không đổi sau đó)

- **vi** (G, Lc, Zv, tol) theo fold: fold 0: (8.0, 3.0, 3.0, 0); fold 1: (8.0, 3.0, 3.0, 0); fold 2: (8.0, 4.0, 3.0, 0); fold 3: (8.0, 3.0, 3.0, 0); fold 4: (12.0, 3.0, 3.0, 0)
  - vết cắt tự tạo (fold khác) bị phủ khi chọn: fold 0 0.0052 (776 vết); fold 1 0.0064 (938 vết); fold 2 0.0064 (784 vết); fold 3 0.0045 (894 vết); fold 4 0.0064 (776 vết); áp ngoài fold: thẳng 3/521, fade 3/521
  - vùng cao nhất tệp thật bị phủ (áp ngoài fold, 3 nền × 2 kênh): 96/202; tệp thật có zg ≥ G: 5.0: 0.93, 8.0: 0.84, 12.0: 0.78, 20.0: 0.66
- **en** (G, Lc, Zv, tol) theo fold: fold 0: (20.0, 8.0, 3.0, 0); fold 1: (20.0, 8.0, 3.0, 0); fold 2: (20.0, 8.0, 3.0, 0); fold 3: (20.0, 8.0, 3.0, 0); fold 4: (20.0, 8.0, 3.0, 0)
  - vết cắt tự tạo (fold khác) bị phủ khi chọn: fold 0 0.0050 (1002 vết); fold 1 0.0048 (1050 vết); fold 2 0.0058 (1030 vết); fold 3 0.0051 (986 vết); fold 4 0.0067 (1044 vết); áp ngoài fold: thẳng 3/639, fade 4/639
  - vùng cao nhất tệp thật bị phủ (áp ngoài fold, 3 nền × 2 kênh): 26/116; tệp thật có zg ≥ G: 5.0: 0.64, 8.0: 0.61, 12.0: 0.61, 20.0: 0.61

## 7. Kết quả (06/12 22:26, `v12` chạy đúng một lần; chi tiết `experts/P4/dem/N1206_VETO1.md`, `cache/n1206_veto1/v12.md`)

- vi / nền DU: V1 = 0,0782 (> 0,02) TRƯỢT; V2 = 0,317 (< 0,40) TRƯỢT ⇒ **đóng vi**.
- en / nền DU: V1 = 0,0233 (> 0,02) TRƯỢT; V2 = 0,150 (< 0,40) TRƯỢT ⇒ **đóng en**.
- Không dựng, G1–G3 không đo.
