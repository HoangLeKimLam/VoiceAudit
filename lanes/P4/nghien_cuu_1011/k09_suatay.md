# k09_suatay — T4.7 sửa tay ≥ 60 % + bậc «cắt giữa lặng» (catlang): bộ dò dấu công cụ cắt (10/11/2026)

Mã: `experts/P4/n1011/k09_suatay/dau_cat.py` (+ `chuoi_cong.sh`, `chuoi_bao.sh`). Cache: `experts/P4/cache/n1011_k09_suatay/`. OOF: `experts/P4/oof/k09_suatay_*.pkl`. Bảng do job ghi: `experts/P4/dem/N1011_K09_SUATAY.md`.
Luật: `p4_suatay_claude` chỉ báo (cấu hình khoá ở cổng, trước khi chấm). `p4_catlang_B` chỉ báo. Chọn tham số chỉ trên `p4_catlang_A`, `p4_suatay_mophong` + natvi / naten.

## 1. Chẩn đoán (số có sẵn, không đo mới)

| quan sát | số | nguồn |
|---|---|---|
| T4.7 sửa tay (verify_v1) vi / en | 0,16 / 0,43 (đích 0,60) | BRIEF |
| vft4v trên `p4_suatay_mophong` (dev): thay / chèn / xoá | vi 8 / 13 / 8 %, en 20 / 22 / 3 % | `MOPHONG_vft4v_p4_suatay_mophong.md` |
| vft4v trên catlang B: xoá | vi 3 %, en 2 % (fuse1 9 / 5 %) | `MOPHONG_vft4v_p4_catlang_B.md` |
| verify_v1 mối xoá **trong lặng** vs trong lời | 7 / 17 % vs 30 / 30 % | h09 §1 |
| người sửa thật đặt mối trong lặng | 84–97 % | h01 / h16 |
| bộ sinh natvi / naten đặt mối xoá trong lặng | 1–16 % | `0711_P4_bac-noi-khop.md` |

**Lỗ:** detector học trên mối nằm trong lời; người sửa cắt trong lặng, nơi chỉ còn **dấu công cụ** (h09 §2: lỗ V của fade AUC 0,95 khi biết vị trí; bước mẫu cắt cứng 0,83). Ở ngân sách cấp tệp, mỗi tệp 9 s có N ≈ 6–7 chỗ ngừng độc lập → cần AUC mỗi chỗ ngừng ≈ 0,99 (h09 §3).
**C1 (h09 §8) đã thử** luật V + gộp max chia đôi 0,2 % / 0,2 %: suatay_mophong xoá vi 0 → 38 %, en 3 → 19 % nhưng 7b proxy −5…−6 điểm (nửa ngân sách phí cho mốc natvi trong lời), vu oan kênh en tăng. T4.7 không nhích (chỉ báo).

## 2. Ý tưởng, xếp hạng

| # | ý | trạng thái |
|---|---|---|
| **A** | **Kênh dấu công cụ có HỌC + ngân sách nhỏ chọn trên dev**: GLR fade «nhân» (3 dạng × 5 bề rộng), gai dư LPC, bước DC, tách sàn nhiễu / phổ giữa hai nửa lặng, chuỗi số 0 → HGB theo fold người nói, dương = cắt **sinh từ tệp thật** (không dùng bộ chấm), âm = mọi chỗ ngừng tệp thật; gộp max với xoá vft4v, s ∈ {0,05; 0,1; 0,2} % | **đã viết mã, smoke, xếp cổng** |
| B | Đặc trưng dấu công cụ vào HGB verify, **một ngân sách**: 8 cột (dc OOF max ±3 khung; ứng viên dấu cắt gần nhất: llr, độ sâu, gai LPC, tách sàn, chuỗi 0, kiểu) + ≤ 4 ứng viên xoá tại đỉnh dc ≥ 0,05; `--them-hoc p4_catlang_A` (OOF theo fold) để verify thấy cả `rut_lang` (01) | **đã viết mã, xếp ngay** (Long, 10/11 23:10): `cham_dc.py` (lớp bọc `cham_bo_moi`), `ft_catA.py` (FT ft2 / ft4v / ft4vs1 trên catlang_A, tên `k09_suatay_*`, ≈ 0,2 GPU-h) |
| C | Hạ ngưỡng / tách ngưỡng lặng–lời | đóng (h09 p5: đổi chác, 7b en 26,8 → 23,9 %) |
| D | Nền phòng (mức, DC tần thấp, hum, độ dài lặng) đứng riêng | đóng (h09 §2: 0–3 % khi quét) — ở đây chỉ dùng làm đặc trưng phụ cho A |

## 3. Cơ chế và bằng chứng

**Fade là phép nhân xác định**: x(t) = g(t)·w(t), g → 0 tại mối. Nhiễu tự nhiên không có bao đi về 0 tuyến tính. Thống kê tối ưu (Neyman–Pearson, w Gauss, σ² từ nền trong lặng ngoài ±L): LLR(t₀, L, dạng) = Σ[−log g − x²(1/g² − 1)/(2σ²)] — là một tích chập của x² với nhân 1/g² − 1, nên quét toàn chỗ ngừng rẻ (FFT). σ² lấy **chỉ trong lặng** (min nền trái / phải, ≥ 80 mẫu mỗi bên), để vùng lời quanh chỗ ngừng ngắn không tạo «V tự nhiên» giả (lần thử đầu có lỗi này: tệp thật LLR 1 300 ở L = 50 ms; đã sửa).
**Cắt cứng**: bước dạng sóng trong nền màu tần thấp → xung đơn mẫu trong dư LPC bậc 12 (đo: độ cô lập so ±5 ms).
**Ghép khác bản ghi** (thay / chèn): sàn nhiễu hai nửa lặng khác nhau → Hotelling trên 8 dải log-năng lượng khung 10 ms.
**Đã kiểm (thử ≤ 20 tệp, CPU, ngoài hàng đợi):** selftest tổng hợp: fade 10 ms LLR 51 → 172, cắt cứng gai 11 → 18 dB, định vị ±40 mẫu. Trên 4 tệp catlang_A mỗi kiểu: S2 / S3 LLR 51–138 tại đúng mối (±5 mẫu), độ sâu 18–26 dB; tệp thật trung vị LLR −12, p90 30, max 408 (đuôi: lặng số 0 → có đặc trưng chuỗi 0 để HGB tách). S1: gai 8–10 dB, không nổi trên tệp thật → kỳ vọng S1 thấp (như h09). RTF 0,020–0,022 (một luồng, ≤ 0,06).
**Chưa có bằng chứng** cho số cuối: mọi ước lượng dưới đây là suy đoán tới khi job 10_ ghi `N1011_K09_SUATAY.md`.

## 4. Khác gì các hướng đã đóng
- C1 `lo_chu_v`: luật corr(bao, |t−t₀|) ≥ 0,8 + độ sâu, không học, chia đôi ngân sách cố định. Ở đây: GLR có mô hình (3 dạng fade gồm sin / bình phương cho Reaper / Audition), thêm 3 họ dấu, **học** phân biệt với đuôi chỗ ngừng tự nhiên, và **ngân sách nhỏ chọn trên dev** với ràng buộc natvi 2 seed.
- S3 / `p4_hoc_vangsau`, kcombo, v2k: học verify trên dữ liệu khác — không đụng tín hiệu trong lặng.
- E3 / B (h09): biểu diễn SSL; ở đây thuần DSP + HGB nhỏ, 0 GPU.
- Âm học: dương sinh trên tệp thật natvi / naten (2 bản / tệp; xoá 60 %, ghép cùng người nói 40 %; điểm cắt tâm / im nhất / ngẫu nhiên, 50 % bám qua 0; cứng / fade lin / sin / sq 2–50 ms, hai mép độc lập; lượng tử 16 bit như wav thật). Không dùng catlang / suatay để học.

## 5. Kế hoạch job (đã xếp, chỉ CPU, 0 GPU-giờ)

| job | việc | ETA | cổng |
|---|---|---|---|
| `00_k09_suatay_smoke` | selftest + RTF 20 tệp + chuỗi thu 40 tệp / nhóm (tinh → hoc → cong) | 5 ph | **xanh** 22:26 (RTF 0,0197; số proxy của chuỗi thu vô nghĩa, chỉ kiểm mã) |
| `00_k09_suatay_smoke2` | lặp cong + bao trên chuỗi thu sau khi đổi ngưỡng proxy sang tệp thật không VSS | 3 ph | xanh 22:30 |
| `10_k09_suatay_cong` (DEP smoke2 xong; phát 22:54, đặc trưng 500 tệp / 101 s → dự kiến xong ≈ 00:00) | đặc trưng 9 010 tệp goc + 3 236 bản sinh + dev → HGB 5 fold → **cổng proxy** → `ghep_thu` 2 seed (vft4v, vft4vs1) → **cổng chính thức** | ≈ 90 ph | xem dưới |
| `30_k09_suatay_bao` (tự tạo nếu ĐẠT) | đặc trưng + chấm catlang B, T4.7, xoakhop, vangtruoc, dieukien, dieukien_kenh, ICSI, YODAS2 trên 2 seed | ≈ 70 ph | chỉ báo |

**Hướng B (xếp 23:10, dùng lại đặc trưng của 10_, không tính lại):**

| job | việc | ETA | GPU |
|---|---|---|---|
| `00_k09_suatay_b_smoke` | FT 3 tệp catlang_A (ft4v, ft2) + fu + `cham_dc` selftest + feats_dc 3 tệp | 5 ph | 2 600 MiB |
| `10_k09_suatay_b_ftA` | FT ft2 / ft4v / ft4vs1 × 5 fold trên catlang_A → `k09_suatay_fu_<tag>_p4_catlang_A.pkl` | 20 ph | 2 600 MiB |
| `10_k09_suatay_b_cong` (DEP ftA xong + 10_k09_suatay_cong xong + 30_ A không chờ / chạy) | `cham_dc` 2 seed (`k09_suatay_vdc` / `vdcs1`) → cổng proxy B → `ghep_thu` 2 seed → `chinh --ra _B` | 120 ph | 0 |
| `30_k09_suatay_b_bao` (tự tạo nếu ĐẠT) | bộ báo 2 seed, ngưỡng mọi tệp thật (quy ước T4.7) → `BAO_B.md` | 150 ph | 0 |

Cổng proxy B (khoá trước, `cham_dc so`): mọi seed TB Δ xoá dev ≥ +5 điểm (catlang_A so fcombo; suatay_mophong so vft4v / vft4vs1), nat ghép / xoá Δ ≥ −0,5, rut_lang ≤ +10. Cổng chính thức B = cùng luật `chinh`.

**Cổng proxy (khoá trước, `dau_cat.cong`)**, ngưỡng DK (p99,6 max-cả-tệp tệp thật fold khác, mỗi cột): (1) TB Δ xoá dev (catlang_A trừ rut_lang trên nền fcombo; suatay_mophong trên vft4v) ≥ +5 điểm; (2) natvi / naten không VSS, mỗi ngôn ngữ, ghép và xoá Δ ≥ −0,5 điểm ở **cả hai** seed; (3) vu oan tệp thật Δ ≤ +0,2 điểm; (4) vu oan `rut_lang` catlang_A Δ ≤ +10 điểm. Chọn s đạt có lãi dev lớn nhất.
**Cổng chính thức (`dau_cat.chinh`)**: `ghep_thu --f03 0.004`, dòng (b) vi / (b1) en: 7a, 7b Δ TB 2 seed ≥ −0,005 và mỗi seed ≥ −0,010; vu oan vi (b) ≤ base + 1, en thô ≤ base, en đã xử lý ≤ base + 1. Đạt → tự xếp 30_ + ghi CONTEXT; trượt → ghi lý do vào `N1011_K09_SUATAY.md` + CONTEXT, dừng.

## 6. Ước lượng và rủi ro
- **Suy đoán:** catlang xoá S2 / S3 +20…+35 điểm, toàn bậc xoá +8…+15 (h09 p6 có OR thô đã cho +8 / +7 ở 0,25 %); suatay_mophong xoá +15…+30 (C1 cho +38 / +16 với nửa ngân sách). Ghép +0…+3. T4.7: không dự đoán được (chỉ báo; C1 không nhích → nhiều khả năng sửa tay của quy trình Claude không để fade đo được trong lặng). Đích 60 % **không** tới được bằng riêng hướng này.
- Rủi ro: (i) ngân sách 0,05–0,2 % vẫn làm 7b tụt (C1: −5 điểm ở 0,2 %) → cổng (2) chặn; (ii) `rut_lang` (01, cắt S3 trong một chỗ ngừng) mang đúng dấu → vu oan bộ catlang tăng, thuần DSP không tách được; (iii) DTX / comfort noise / noise gate có ramp ở kênh ứng dụng → vu oan `dieukien_kenh` (C1: en 0,2 → 1,8 %) — chỉ thấy ở 30_; (iv) S1 cắt cứng và S4 crossfade gần như không để dấu → trần.
- B chạy song song với A (không chờ A): verify tự cân dấu công cụ với ngữ cảnh lời trong một ngân sách — cách duy nhất có thể tách `rut_lang`. Rủi ro riêng: natvi gần như không có dương trong lặng; chỉ 328 mối catlang_A dạy cột mới → HGB có thể bỏ qua cột (B ≈ vft4v).

## 7. Ghi chú quy ước đo
- Cổng proxy dùng ngưỡng từ tệp thật **không VSS** (như dòng (b)); với mọi tệp thật, VSS vi đẩy ngưỡng lên và xoá vi DK của vft4v chỉ còn 6 % (smoke). Ánh xạ dc luôn theo tệp thật không VSS (khoá).
- Bảng báo 30_ dùng ngưỡng mọi tệp thật (quy ước `MOPHONG_*` / T4.7 0,16 / 0,43), để số base khớp số đã báo.
- Ngân sách s rất thô: vi không VSS ≈ 570 tệp thật → 0,05 / 0,1 / 0,2 % ≈ 0,3 / 0,6 / 1,1 tệp; thực chất là «dc vượt tệp thật lớn nhất / nhì».
