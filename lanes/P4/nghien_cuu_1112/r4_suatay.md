# r4_suatay — tập sửa tay ≥ 60 % (báo riêng) · 12/11/2026

**Nguồn chỉ tiêu:** «tập sửa tay ≥ 60 % (báo riêng)» — `lanes/P4/CLAUDE.md` §2 (P0). Cổng dưới đây do P4 tự đặt.
**Luật:** `p4_suatay_claude` CHỈ BÁO SỐ: không học, không chọn tham số / phương pháp / ngưỡng trên bộ này. Chọn trên dev natvi / naten (ghep_thu @ 0,5 %) và bộ proxy `p4_suatay_mophong` (được phép chọn, q08 §3 đề xuất 2).
**Mã:** `experts/P4/n1112/r4_suatay/` (nen.py — dựng NỀN trên bộ chấm mới; mo_ta.py — thống kê mô tả; sinh.py — tập học «giống sửa tay»). Cache `experts/P4/cache/n1112_r4_suatay/`.

## Cổng (ghi 12/11 17:20, TRƯỚC mọi số của bước 1 và bước 3)

### Bước 1 — đo NỀN ZW+X0+W+X trên `p4_suatay_claude` (chỉ báo)
- Dựng lại đúng chồng: hằng số gộp lấy NGUYÊN từ bảng ứng viên dev (a2z.gop zipwh cho vi cột 0, wx.gop W cho en cột 0, q03 x0.gop cột 1), mô hình fold k = person_fold.
- **Kiểm tái lập:** áp hàm gộp của tôi lên 300 tệp dev (dự đoán dev sẵn có) phải trùng `q02_zwx_<s>` (cột 0) và `q03x0_<s>` (cột 1), max|Δ| ≤ 1e-3 (float16). Dòng vft4v của thước q08 phải ra lại 25/18/17 (vi) và 36/40/37 (en) ở v1.
- Thước = q08: ngưỡng (b) 0,5 %/kênh từ nat của CHÍNH bản (cột 0 `q02_zwx`, cột 1 `q03x0`), giải mã v1 + A2 (≤ 20 s) + X (cặp trên max(c0, c1) chỉ en) — tức «A2X» như bound `gt_p4_q02_zwxx0`. Bỏ giải mã A1 (chỉ dời mép, ghép tính đúng khi IoU > 0; q08 §1.1).

### Bước 3 — đòn bẩy L1 «A1-r4»: học lại thành viên whisper A1 (m01) trên dev + tập học giống sửa tay tự sinh
- **Cơ chế:** thành viên A1 (whisper 6 tầng, chấm ứng viên ±0,6 s) chỉ từng thấy mối ghép máy sinh (cắt bất kỳ / giữa lặng, đoạn 1–11 từ, fade 0–50 ms). Sửa tay cắt ở **thung năng lượng giữa lời liền**, đoạn **1–3 từ**, fade 10 ms hoặc cắt cứng, không khớp âm lượng. Thêm ~3 000 tệp như vậy (tệp chủ natvi / naten nguyen_ban thật, không VSS, LOẠI mọi tệp chủ / nguồn của bộ Claude và mophong; fold = fold tệp chủ) vào bảng học A1. Mọi thứ khác giữ nguyên (siêu tham số A1, Zipformer, FT-4v, hằng số gộp tính lại theo đúng công thức).
- **RTF thêm: 0** (cùng kiến trúc, cùng bảng ứng viên khi suy luận).
- **Bước 0** (sau khi học đủ 5 fold, ≈ 30 phút GPU; chưa chạy ghep_thu):
  - (a) AUC ứng viên OOF trên bảng dev gốc (nhãn y): vi ≥ AUC_A1 − 0,005 **và** en ≥ AUC_A1 − 0,005.
  - (b) proxy `p4_suatay_mophong` (428 tệp, thước bước 1, v1+A2X), chồng ZW+X0+W+X với A1-r4 so NỀN cùng seed: % bắt đúng gộp vi+en, TB 3 seed **Δ ≥ +2,5 điểm %** (≈ 2 SE cặp: tỉ lệ bất đồng ước 5–10 % ⇒ SE ≈ 1,1–1,5 điểm) **và không seed nào Δ ≤ 0**.
  - Cả (a) và (b) ĐẠT ⇒ chạy cổng nhận; không ⇒ dừng, không chạy ghep_thu.
- **Cổng nhận** (3 seed nền @ 0,5 %, so `gt_p4_q02_zwxx0_<s>_ns005` cùng seed, giải mã A2X như wx.bao):
  1. Bước 0 (b) giữ nguyên (đó là chỉ tiêu đích trên proxy được phép chọn).
  2. 7a vi TB ≥ nền − 0,005; 7a en TB ≥ nền − 0,005; 7b vi TB ≥ nền − 0,01; Req 10 ghép vi / en TB ≥ nền − 0,005; Req 10 xoá vi / en TB ≥ nền − 0,005.
  3. Vu oan 03 (b) ghép + xoá tổng 3 seed ≤ nền + 1.
  4. RTF tổng ≤ 0,060 (cấu trúc không đổi ⇒ = 0,048 S-b).
  - ĐẠT ⇒ báo số `p4_suatay_claude` của A1-r4 MỘT lần (không đổi gì sau khi xem). BẠI ⇒ vẫn báo số NỀN; số sửa tay của A1-r4 không được tính.

## 1. Số sửa tay của NỀN ZW+X0+W+X (chỉ báo; đo 12/11 17:22)

**Kiểm tái lập:** hàm gộp của r4 áp lên TOÀN BỘ 9 010 tệp dev trùng `q02_zwx_<s>` / `q03x0_<s>` max|Δ| = 0 (3 seed; `nen.py gopdev`). Dòng vft4v ra lại đúng q08: v1 25/18/17 · 36/40/37, A2 26/20/18 · 37/39/40.

| `p4_suatay_claude`, (b) @ 0,5 %, v1+A2X | vi thay | vi chèn | vi xoá | **vi** | en thay | en chèn | en xoá | **en** |
|---|---|---|---|---|---|---|---|---|
| vft4v (cũ, q08) s0/s1/s2 | 9/8/6 | 8/8/8 | 9/4/4 | 26/20/18 (29 %) | 13/12/12 | 17/16/17 | 7/11/11 | 37/39/40 (48 %) |
| **NỀN ZW+X0+W+X** s0/s1/s2 | 12/13/11 /26 | 9/10/8 /21 | 9/4/6 /26 | **30/27/25 /73** | 16/16/13 /26 | 18/16/17 /27 | 8/12/11 /27 | **42/44/41 /80** |

- **vi = 37,4 %** (TB 27,3/73; Wilson 95 % [27 %, 49 %]); **en = 52,9 %** (42,3/80; [42 %, 64 %]); chung 45,5 % (69,7/153; [38 %, 53 %]).
- Lãi so vft4v (q08): vi +8,7 điểm (gần hết ở **ghép thay** vi +4/seed nhờ zipwh), en +4,6 (W).
- Cần để đạt 60 %: vi 44/73 (thiếu ≈ 17 ca/seed), en 48/80 (thiếu ≈ 6 ca/seed).
- **Cỡ mẫu:** cận trên CI vi 49 % < 60 % ⇒ trên bộ này đã đủ kết luận vi CHƯA đạt. en: CI chứa 60 %; muốn khẳng định < 60 % với p ≈ 0,53 cần ≈ 140 ca en. Muốn chứng minh ĐẠT (cận dưới 95 % một phía ≥ 60 %) cần, theo tỉ lệ thật p: 0,65 → ≈ 250 ca / ngôn ngữ; 0,70 → ≈ 60; 0,75 → ≈ 25. Bộ 150 ca người (75 / ngôn ngữ) chỉ đủ nếu tỉ lệ thật ≳ 0,69.

**Proxy `p4_suatay_mophong`** (được chọn; NỀN): vi 37/33/31 /119 (28,3 %), en 74/69/68 /309 (22,8 %), gộp **24,3 %** (vft4v 20,7 %). Xoá gần như 0 (vi 1–2/13, en 3–6/36) vì mophong cắt ở mép VAD = trong lặng (§2).

## 2. Khác biệt dev ↔ sửa tay (chỉ MÔ TẢ; `mo_ta.py`, `bang_mota.py`, 150 tệp/kind dev không VSS)

Trung vị theo thao tác (vi / en):

| đặc trưng | dev thường | dev kỹ | dev vụng | **Claude** | mophong |
|---|---|---|---|---|---|
| dB tại mối (so p95 tệp) — ghép | −8 / −9 | −10 / −12…−16 | −6 / −7…−8 | **−13…−14 / −18…−20** | −29…−31 / −41…−42 |
| dB tại mối — xoá | −10 / −14 | −14 / −21 | −8 / −10 | **−16 / −26** (en 33 % ≤ −30 dB) | −33 / −47 |
| hố năng lượng ±15 ms (dB) — ghép | −11 / −17…−20 | −9…−10 / −13…−19 | −10…−11 / −19 | **−18…−19 / −30…−31** | −27…−29 / −29…−32 |
| fade 0 / 10 / >10 ms | 34/33/33 (5 & 20 ms) | 0/0/100 (20–50) | 100/0/0 | **≈ 50/50/0** | 0/0/100 (10–50) |
| donor cùng bản ghi | **83–100 %** | 98–100 % | 83–100 % | **22–35 %** | 0 % |
| lệch âm lượng hai bên mối (dB) | 4–10 | 6–27 | 8–14 | 6–12 | 15–30 |
| dài đoạn dán (s) | 0,4–0,8 | 0,3–0,7 | 0,4–1,2 | 0,4–0,9 | 1,3–1,6 |
| nhảy phổ, sàn nhiễu, dài tệp | ≈ như nhau | | | | |

**Khác biệt chính:**
1. **Vị trí cắt:** Claude cắt ở *thung năng lượng giữa hai từ trong lời liền* (−13…−26 dB), dev cắt giữa lời (−6…−14 dB) hoặc (mophong) trong lặng (−30…−47 dB). Đây là vùng chưa có trong dữ liệu học: mối nằm ở chỗ tín hiệu vốn đã thấp, nên ít gián đoạn.
2. **Hố fade sâu hơn** (−18…−31 dB) vì vừa cắt ở thung vừa fade 10 ms về 0 / cắt cứng; dev fade 5–50 ms trên lời to.
3. **Donor khác bản ghi** 65–78 % (dev ≈ 0–17 %), không khớp âm lượng.
4. Độ dài đoạn, số từ, nhảy phổ, sàn nhiễu: không khác đáng kể ⇒ không phải nguồn khoảng cách.
5. en: 15–33 % mối Claude ≤ −30 dB (rút lặng, q08 §2.2 đã chứng minh gần như không bắt được).

## 3. Đòn bẩy L1 «A1-r4» — DỪNG ở bước 0 (12/11 18:35)

**Tập học** (`sinh.py`, CPU 10 phút): 1 184 tệp từ 296 tệp chủ (natvi / naten nguyen_ban thật, không VSS; đã loại 609 tệp chủ / nguồn của bộ Claude + mophong), thay / chèn / xoá đều nhau; cắt ở thung năng lượng ≥ 4 dB (ranh giới từ trong lời liền), 1–3 đơn vị, fade 10 ms p 0,5, donor khác tệp cùng người p 0,7, khớp âm lượng p 0,2. 6 708 ứng viên (y 1 580). Không ghi vào data_labels (cache học nội bộ, cả thư mục cache r4 ≈ 1,3 GB).
**Học:** A1 whisper 5 fold, siêu tham số y hệt a1.hoc, 3 phút / fold GPU (VRAM ≤ 2,6 GB). Hằng số gộp tính lại đúng công thức; mọi thứ khác giữ nguyên.

| bước 0 | NỀN | A1-r4 | cổng | |
|---|---|---|---|---|
| (a) AUC ứng viên dev gốc vi | 0,8522 | 0,8573 (+0,005) | ≥ −0,005 | ✅ |
| (a) AUC ứng viên dev gốc en | 0,8601 | 0,8577 (−0,002) | ≥ −0,005 | ✅ |
| (b) mophong gộp s0 / s1 / s2 | 111 / 102 / 99 /428 | 117 / 110 / 106 | mỗi seed Δ > 0 | ✅ (+6 / +8 / +7) |
| (b) mophong TB | 24,3 % | 25,9 % | **Δ ≥ +2,5 điểm** | ❌ **+1,6 điểm** |

(vi 37/33/31 → 39/38/32 /119; en 74/69/68 → 78/72/74 /309; xoá không đổi — A1 không học xoá, đúng quy ước bảng A1.)

⇒ **BẠI bước 0 (b)**: hiệu ứng đúng chiều ở cả 3 seed nhưng chỉ +1,6 điểm (≈ +7 ca / 428). Theo cổng: KHÔNG chạy ghep_thu, KHÔNG báo số sửa tay của A1-r4. Mã cổng nhận đã soạn sẵn nhưng không xếp: `experts/P4/n1112/r4_suatay/run_nhan.sh`, `bao.py`.

## 4. Kết luận và hướng

- **Số báo (NỀN, 1 seed thành viên G1):** sửa tay **vi 37,4 % [27, 49]**, **en 52,9 % [42, 64]** trên 73 / 80 ca. vi chắc chắn dưới 60 % trên bộ này; en chưa phân giải.
- **Vì sao thành viên không đủ:** A1-r4 chỉ thêm ≈ +1,6 điểm ở proxy. Phù hợp q08: 63 % ca ghép vi còn trượt có biên < −3 logit tại mốc — thành viên gộp muộn chỉ chấm lại ĐỈNH của FT-4v, không nâng được mốc mà nền gần như không thấy. Khoảng cách nằm ở **mô hình khung nền** (FT-4v): nó chưa từng học mối cắt ở thung giữa hai từ.
- **Hướng còn lại (chưa xếp, cần P0):** L2 — tinh chỉnh FT-4v trên dev + tập «giống sửa tay» (sinh.py đã có; cần trích khung cho 1 184 tệp + học FT-4v ≈ 4,65 GB × 5 fold). Lý do chưa xếp: FT natvi / naten đang chờ P0 (#207), và một lần học FT-4v đầy đủ tốn hàng giờ GPU. **Bước 0 đề xuất:** chỉ fold 0; nhận nếu mophong fold 0 (gộp) Δ ≥ +5 điểm và 7a vi fold 0 không tụt quá 0,01. **Cổng nhận:** như §Cổng bước 3 (mophong Δ ≥ +2,5 điểm TB, không seed nào ≤ 0, dev không tụt).
- **Đo đúng:** để kết luận ≥ 60 % cần bộ người thật đủ lớn: ≈ 250 ca / ngôn ngữ nếu tỉ lệ thật 0,65; ≈ 60 nếu 0,70. Bộ 150 ca (q08 §4) chỉ đủ khi tỉ lệ thật ≳ 0,69.
- **Job còn trong hàng:** không. Mọi job r4 đã xong (nen, nenmp, mota, sinh, smoke, a1r4).
