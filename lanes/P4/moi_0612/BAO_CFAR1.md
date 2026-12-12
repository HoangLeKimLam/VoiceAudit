# BAO CFAR1 — chuẩn hoá cột xoá theo mức nền của chính tệp (khoá 06/12 ≈ 21:50, TRƯỚC mọi phép đo của CFAR1)

Mã: `experts/P4/n1206/cfar1/cfar1.py`. Báo cáo: `experts/P4/dem/N1206_CFAR1.md`. Job `9f_cfar1_NN_…`.

**Số đã thấy trước khi khoá:** không có số nào của CFAR1 (chưa chạy gì). Chỉ có số nền trong `LUAT_AGENT.md` mục 4, `NGHIEN_CUU_2011.md`, `BAO_LS.md`, `N1206_D1S.md`, `N1206_D2E.md`.

## Bản (không học, không quét)

Áp cho cột xoá (cột 1) của chồng H6 (`h6ft8.py --vi a2z,x1x,x1g,ft --en --enm ft`, `FT_TAG=_w6b2m3`), cả vi lẫn en, từng nền s.

- Đỉnh ứng viên của tệp = đúng các đỉnh mà `cot1` của H6 viết lại: t ∈ `X0.dinh(c0)` (cực đại địa phương ≥ 0,02 của cột vào), khớp bảng ứng viên H6 theo thứ tự lệch 0, +1, −1, +2, −2 khung, `ok[k]` đúng.
- ℓ_t = `X0.lg(c0[t]) + add[k]` (float64) = logit H6 tại đỉnh, trước khi lưu.
- Nền tệp b = trung vị ℓ_t sau khi bỏ đỉnh cao nhất và mọi đỉnh có |t − t_max| ≤ 50 khung (1 s). Còn < 3 đỉnh ⇒ b không xác định ⇒ không trừ.
- c(ngôn ngữ, fold f) = trung vị b trên tệp THẬT (`tab.real`, bỏ `tab.vss`) cùng ngôn ngữ (`tab.vi`) có b xác định, ở các fold ≠ f (fold người nói của bảng H6). Tính lại cho từng nền.
- Độ trừ d = max(0, b − c). Mọi đỉnh của tệp: `add[k] ← add[k] − d` rồi đi qua `cot1` như cũ (hai khung kề nhân tỉ lệ như cũ, lưu fp16 như cũ). d = 0 ⇒ trùng khít `h6w6b2m3_<s>`.
- OOF `h6w6b2m3cf_<s>`; bound `gt_p4_w6b2m3cf_<s>_ns005` (cột ghép `fbgme3_<s>:0`).

## Bước 1 — định giá (CPU, không thước)

Ngưỡng = `Ctx9.th` (higher, 0,5 %, bỏ VSS) trên max cột 1 (fp16) của tệp thật = tệp thật hạng 3 các fold khác. Mốc xoá = `joint` của thao tác xoá (như `d2e/diag.py`), đỉnh = max cột 1 trong ±25 khung (±0,5 s); bắt = đỉnh ≥ ngưỡng. vi = natvi bỏ VSS, en = naten.

**Cổng định giá (đặt sẵn):** Δ mối xoá vi bắt (sau − trước) TB 3 nền ≥ +15 **VÀ** Δ mối xoá en TB 3 nền ≥ −5. (Báo thêm Δ en từng nền.) Trượt ⇒ đóng, không chạy thước cuối; ghi số tệp thật đầu bảng (top 10 mỗi ngôn ngữ) có b − c > 1.

## Bước 2 — cổng nhận (đặt sẵn; A2X + A1R học lại trên bound mới, TB 3 nền, vi = natvi (b) không VSS)

- G1: tệp thật bị báo (vg + v03, tổng 3 nền) mỗi ngôn ngữ ≤ DU + 1.
- G2: 7b vi ≥ DU + 0,015.
- G3: 7b en ≥ DU − 0,005 và 10x en ≥ DU − 0,005.
- G4: 7a, 10g (vi và en) ≥ DU − 0,005.

DU = `cache/n1126_gmh/cuoi_A1R_<s>.json` (cây `VA_i8du`). Qua cả 4 ⇒ đề nghị gộp với MULCQG (phiên chính quyết). Không chạy bộ ghi âm thật.

## Kết quả bước 1 của bản khoá ở trên (job `9f_cfar1_01_dinh_gia`, 21:46): **TRƯỢT vì suy biến cấu trúc**

- Tái lập h6w6b2m3_<s> với d = 0: max |Δ| = 0 cả 3 nền; ngưỡng tính lại từ cột dựng lại trùng ngưỡng bound DU ở cả 30 ô.
- Cột xoá H6 chỉ có 1–2 đỉnh ứng viên / tệp (vft4v: 2 809 đỉnh vi + 1 475 đỉnh en trên 4 319 tệp); cột vào (`q06i8d*` cột 1) bằng đúng 0 ở ~99 % khung. ⇒ b xác định ở ≤ 1 tệp thật vi, 0 tệp thật en; c = nan ở đa số (ngôn ngữ, fold).
- Δ mối xoá bắt: vi +0 / +0 / +0, en +0 / +0 / +0 ⇒ cổng định giá TRƯỢT. Top 10 tệp thật: b không xác định ở cả 10 (vi và en), không phân loại được «nền cao» trên cột H6.

## Sửa bản (ghi 06/12 ≈ 21:55, TRƯỚC mọi số của bản sửa và trước mọi số thước cuối): **CFAR1D — nền ước từ điểm chấm dày**

Lý do: cột H6 không có «ô lân cận» để ước nền (mục trên). Nguồn dày gần nhất với thành viên `ft` của H6: logit chấm dày FT w2v-BERT LoRA, OOF theo fold, mọi khung, mọi 9 010 tệp.

- Lg_i(t) = TB 3 lần học `_w6b2`, `_w6b2_s1`, `_w6b2_s2` (`cache/n1118_vong/ft8/day_ft<tag>[_con|_tatca].pkl`, đúng cách `dm.py cot` gộp; cắt về độ dài ngắn nhất), float64.
- ℓ = Lg tại mọi cực đại địa phương của Lg (không ngưỡng). b = trung vị ℓ sau khi bỏ cực đại cao nhất và mọi cực đại trong ±50 khung (1 s) quanh nó; < 3 cực đại còn lại ⇒ không trừ.
- c(ngôn ngữ, fold f) = trung vị b trên tệp thật (như `dm.py`: `real`, bỏ nguồn VSS ở vi; ngôn ngữ = `meta.lang`) các fold ≠ f.
- d = max(0, b − c) (đơn vị logit). Trừ d vào `add` của MỌI đỉnh ứng viên H6 của tệp rồi `cot1` như cũ (giữ nguyên phần còn lại của bản khoá).
- Tên: OOF `h6w6b2m3cfd_<s>`, bound `gt_p4_w6b2m3cfd_<s>_ns005`, A1R `cache/n1126_gmh/cfar1d/`.
- Cổng định giá và cổng G1–G4: GIỮ NGUYÊN như trên.

**Số đã thấy trước khi viết bản sửa:** chỉ số của bản khoá (mục trên, toàn 0 / không xác định) và số cấu trúc (độ dài Lg ≈ độ dài cột H6, 9 010 / 9 010 tệp có Lg). Chưa thấy phân phối b − c của Lg, chưa thấy số đo nào của CFAR1D.

## Kết quả bước 1 của CFAR1D (job `9f_cfar1_11_d_dinh_gia`, 21:50): **TRƯỢT ⇒ đóng, không chạy thước cuối**

- Δ mối xoá vi bắt: +0 / −1 / −5 (TB −2,0; cần ≥ +15). Δ en: −26 / −34 / −36 (TB −32,0; cần ≥ −5). Trượt cả hai vế.
- Tệp thật top 10 «nền cao» (b − c > 1): vi 3 / 10 ở cả 3 nền; en 5 / 4 / 3 trên 10. Hai tệp thật đứng đầu mỗi ngôn ngữ KHÔNG nền cao (vi 0126 −0,53, 0412 −0,20; en 0538 −1,09, 0549 −0,02).
- Nền cao hay gặp ở tệp có xoá hơn tệp thật: vi 25,2 % (133 / 527) so 13,6 % (71 / 521); en 38,6 % so 26,6 %.
- Chi tiết: `experts/P4/cache/n1206_cfar1d_dinh_gia.md`, báo cáo `experts/P4/dem/N1206_CFAR1.md`.
