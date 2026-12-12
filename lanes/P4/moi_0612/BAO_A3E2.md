# BAO A3E2 — lưới codec tiếng Anh, làm lại bước cộng với Z0 cố định (cổng đặt trước, 06/12 21:56)

Mã: `experts/P4/n1206/a3e2/du.py` (chép từ `a3k/du.py`, chạy trong cây VA_i8du). Báo cáo: `experts/P4/dem/N1206_A3E2.md`. Job: `experts/P4/dem/hang/*/9f_a3e2_*`. Hậu tố: `mulcqe2` (chính), `mulcqe2n` (phụ).

## Số đã thấy trước khi đặt cổng (toàn bộ số en của A3K)

- Bước 1 (tệp thật voxp + vết cắt tự tạo): bản chốt 16k/512 KBD @128 th25: có lưới 1,00; z đổi pha giả p99 0,09, max 79; ngưỡng 0,5 % 65,8; bắt vết cắt tự tạo ở ngưỡng 0,589; **bắt ở z ≥ 5: 0,992**. Giả thuyết khác: 48k/1024 sin p99 6,88 (bắt 0,166; ở z ≥ 5 0,61); Vorbis p99 143; Vorbis @128 p99 0,12 (bắt 0,403).
- Bước 2 (mối thật, bound cũ `0412nm`): P2 QUA. 270 mối en, hệ thống bắt 197, lưới ±0,5 s 93; lưới bắt 23 / 73 mối đang sót (xoa_loi 19 / 42, xoa_loi_vung 3 / 7, da_hai_cho 1 / 7, mọi loại «kỹ» 0).
- Tệp thật en có z ≥ 5: chỉ 2 / 639: `v6naten_nguyen_ban_0056` (voxp, fold 4, z 79,2 tại 2,75 s) và `v6naten_nguyen_ban_0268` (voxp, fold 2, z 65,8 tại 1,02 s). 637 tệp còn lại z max ≤ 4,1.
- MULCQKE (Z0 theo fold {0: 53,2; 1: 53,2; 2: 3,0; 3: 53,2; 4: 53,2}; cộng 239 / 240 / 233 ứng viên, bỏ ghép 690–736), thước cuối A2X + A1R, TB 3 nền: en 7a 0,8714 → 0,8699; **7b 0,6773 → 0,6389** (−0,030 / −0,039 / −0,046); 10g 0,8332 → 0,8328; **10x 0,6124 → 0,5551**; 11g 0,8683 → 0,8690; tệp thật en bị báo 42 → 41. A2X: 7a 0,8704 → 0,8693, 7b 0,6773 → 0,6389, 10g 0,8302 → 0,8299, 10x 0,6124 → 0,5551.
- Req 10 phần P4 en: nền DU 0,7559 (0,7568 / 0,7620 / 0,7490) → MULCQKE 0,7357. Req 10 hệ thống en nền DU 0,7122 (`build.py so`).
- Cơ chế MULCQKE (seed vft4v): ngưỡng xoá en nền {0: 0,99951; 1: 0,99951; 2: 0,99365; 3: 0,99805; 4: 0,99805} → {1,0; 1,0; 0,99365; 0,99951; 1,0}; tệp 0268 (fold 2, Z0 3,0) được +62 logit lên 1,0.
- D2E (nén σ(ℓ/3) cột xoá, A2X): en 7b 0,6773 → 0,6727, 10x 0,6124 → 0,6020; ngưỡng en sau nén 0,83–0,93.
- Smoke (21:55, chỉ 2 tệp thật trên, nền vft4v, không phải thước): với Z0 = 5, 0056 có 1 ứng viên (z 79,25, cộng +74), 0268 có 3 ứng viên cùng đỉnh (z 53,2, cộng +48); cả hai lên 1,0 (smoke CHƯA tính bỏ ghép).

Đọc trước (không phải dự báo đo): với Z0 = 5, hai tệp thật trên nhiều khả năng lên 1,0 ở MỌI fold. Ngưỡng 0,5 % higher = tệp thật hạng 3 của các fold khác. Nếu fp16 đã có sẵn tệp thật khác ở 1,0 thì ngưỡng en có thể bị ghim ở 1,0 ở nhiều fold hơn MULCQKE. Không đổi bản vì điều này.

## Bản chính MULCQE2 (đặt trước)

Giữ nguyên mọi thứ của MULCQKE, chỉ đổi Z0:
- nguồn z: `experts/P4/cache/n1206_luoimuke/all.pkl` (16k/512 KBD @128 th25, mọi tệp naten gốc);
- đỉnh ứng viên: bảng H6 `cache/n1113_h6i8/ung.pkl`, d = argmax cột 1 `h6w6b2m3_<s>` trong t ± 2 khung;
- z cục bộ = max z trong d ± 0,5 s; logit mới = logit cũ + λ · max(0, z − Z0), λ = 1, 2 khung kề nhân tỉ lệ (`cuc_bo.cong`);
- `bo_ghep`: bỏ nếu cột ghép nền DU trong d ± 0,5 s ≥ ngưỡng kênh ghép en (thước cuối, fold của tệp) (`luoi_du.nguong_ghep`);
- **Z0 = 5,0 cố định cho mọi fold.** Căn cứ không dùng nhãn mối sửa: z đổi pha giả p99 0,09 trên tệp thật voxp và 99 % vết cắt tự tạo có z ≥ 5 (đo ở A3K bước 1, chỉ tệp thật + vết cắt tự tạo).
- Chỉ áp cho en (cache chỉ có tệp naten gốc); phần vi của cột giữ nguyên `h6w6b2m3_<s>` (nền DU). Lưu fp16 như MULCQKE.
- OOF `h6w6b2m3mulcqe2_<s>`; bound `gt_p4_w6b2m3mulcqe2_<s>_ns005` (cột ghép `fbgme3_<s>:0`).
- Thực thi: `cuc_bo.dung(lam=1, z0q=0, bo_ghep)` với `cuc_bo.Z0 = 5.0`.

## Bản phụ MULCQE2N (KHÔNG dùng để chọn)

Cùng luật trên cột xoá float64 của D2E (`cache/n1206_d2e/l_<s>.pkl`, cột 1 H6 trước khi lưu) cho tệp en (`set` ∈ {v6naten, v6amilong}): đỉnh ứng viên lấy argmax trên float64; cộng như trên, `cong` với logit float64 (kẹp 1e-15); sau đó mọi khung p > 0,5 của tệp en nén p' = σ(ℓ / 3) như D2E; lưu fp16. vi giữ nền DU. OOF `h6w6b2m3mulcqe2n_<s>`, bound `gt_p4_w6b2m3mulcqe2n_<s>_ns005`. Mục đích duy nhất: biết phần nào của kết quả do hoà fp16. Chỉ báo, không có cổng.

## Cổng nhận (đặt sẵn, không đổi; A2X + A1R, TB 3 nền `vft4v / vft4vs1 / vft4vs2`)

- **G1:** tệp thật en bị báo (vg + v03, tổng 3 nền) ≤ nền DU + 1 (nền 42 ⇒ ≤ 43).
- **G2:** 10x en ≥ nền DU + 0,02 (≥ 0,6324) VÀ 7b en ≥ nền DU − 0,005 (≥ 0,6723).
- **G3:** 7a en ≥ 0,8664 VÀ 10g en ≥ 0,8282.
- **vi không đổi:** cột vi = nền DU (kiểm: mọi chỉ số vi giải mã A2X trùng nền DU). A1R học lại chung trên bound mới nên vi A2X + A1R có thể lắc vài phần nghìn (MULCQKE: 10g vi +0,0011) — báo, không tính là trượt.
- Báo riêng (không phải cổng): Req 10 phần P4 en (≥ 0,78?) và Req 10 hệ thống en cạnh nền 0,7559 / 0,7122; 7b en theo từng nền; tệp 0056 / 0268 có bị báo không, ở nền / fold nào. KHÔNG loại tệp nào khỏi thước.

## Thứ tự chạy

`9f_a3e2_00_tho_<s>` (đếm thô, CPU, không phải thước) và `10_dung` (dựng OOF) chạy ngay. `11_gt` (bound) chỉ phát khi tệp này có dòng khoá (sau khi ghi đếm thô). Rồi `12_tc` (A2X) ∥ `13_a1r_<s>` (A1R + tóm tắt giải phẫu) → `14_bao`. Bản phụ `2x` xếp sau.

## Đếm thô (CPU, KHÔNG phải thước; job `9f_a3e2_00_tho_<s>`, 22:06) — ghi trước khi chạy bound / thước cuối

Bảng ứng viên H6 en: 2 342 đỉnh (tệp sửa 2 009, tệp thật 333). Với Z0 = 5:

| nền | đỉnh tệp thật z > 5 | … được cộng sau bỏ ghép | tệp thật được cộng | đỉnh tệp sửa z > 5 | … được cộng | bỏ ghép (mọi đỉnh) |
|---|---|---|---|---|---|---|
| vft4v | 4 (0056 ×1, 0268 ×3) | **3 — chỉ 0268** (fold 2, z 53,2 tại đỉnh) | 1 | 773 | 418 | 690 |

- **0056 bị `bo_ghep` chặn** (nền DU đã có dòng GHÉP 2,52–2,72 s ở tệp này, final 03). 0268 đã bị báo ở nền DU (dòng xoá 2,58–3,08 s, final 03; điểm 0,998 > ngưỡng fold 2 0,99365).
- Mối xoá en (nền DU, thước cuối A2X + A1R, `seg_match` ≤ 0,5 s): 594 mối, đang bắt 330, đang sót 264.
  - đang sót: 65 có đỉnh z > 5 trong ±0,5 s; **40 được cộng**; 25 bị bỏ ghép chặn;
  - đang bắt: 175 có đỉnh z > 5; 149 được cộng; 26 bị bỏ ghép chặn.
- Nền DU vft4v (tóm `tom_nen_vft4v.json`): Req 10 phần P4 en 0,7568; Req 10 hệ thống en 0,7128; ngưỡng xoá en {0: 0,99951; 1: 0,99951; 2: 0,99365; 3: 0,99805; 4: 0,99805}. Tệp thật en ở 1,0 (fp16) sẵn ở nền: `0423` (fold 2), `0538` (fold 3); kế: 0549 (fold 4) 0,9995, 0268 (fold 2) 0,998.
- Dòng xoá sai en ở nền DU vft4v: mép đoạn ghép 99 / chỗ khác 2 / tệp thật 4.

**Đọc trước từ đếm thô (suy luận, không phải đo; KHÔNG đổi bản):** 0268 lên 1,0 ⇒ cùng 0423 + 0538 có 3 tệp thật en ở 1,0. Ngưỡng 0,5 % higher = tệp thật hạng 3 của các fold khác ⇒ ngưỡng xoá en fold 0 / 1 / 4 nhiều khả năng = **1,0** (như MULCQKE), fold 3 0,998 → 0,9995, fold 2 giữ 0,99365. Tức là cơ chế ghim ngưỡng của MULCQKE gần như chắc lặp lại: Z0 = 5 không chạm được nó, vì thủ phạm là 0268 (z 53 ≫ mọi Z0 hợp lý từ tệp thật) cộng với hoà fp16. Khác MULCQKE: ở fold 2 / 3 có thêm nhiều mối được cộng. Dự đoán G2 nhiều khả năng TRƯỢT; vẫn chạy đúng bản đặt trước. Bản phụ MULCQE2N (nén như D2E) là chỗ xem phần do fp16.

Hai nền còn lại (vft4vs1 / vft4vs2) ghi thêm khi job xong; đếm thô không phụ thuộc thước nên không chờ.

KHOA_TRUOC_THUOC — khoá 22:06 06/12. Từ dòng này trở đi không đổi bản / cổng.

### Bổ sung đếm thô nền vft4vs1 (job xong 22:18, trước khi `12_tc` / `13_a1r` phát; không đổi bản / cổng)

- Tệp thật: 4 đỉnh z > 5, **cả 4 được cộng** (0056 ×1 — ở nền này 0056 KHÔNG bị bỏ ghép chặn: nền DU s1 không báo 0056, final 01, điểm xoá 0,922; 0268 ×3). Tệp sửa: 773 đỉnh z > 5, 407 được cộng; bỏ ghép 724.
- Mối xoá en (nền DU s1, A2X + A1R): 594 mối, bắt 341, sót 253. Sót: 61 có đỉnh z > 5, **42 được cộng**, 19 bị bỏ ghép chặn. Bắt: 179 / 129 / 50.
- Nền DU s1: Req 10 phần P4 en 0,7620, hệ thống en 0,7162; ngưỡng xoá en {0,99902; 0,99902; 0,99219; 0,99805; 0,99805}; tệp thật ở 1,0 sẵn: 0423 (fold 2), 0538 (fold 3). Dòng xoá sai en: mép ghép 110 / chỗ khác 3 / tệp thật 4.
- Đọc trước (suy luận): ở s1 có 4 tệp thật en ở 1,0 (0423, 0538, 0268, 0056) ⇒ ngưỡng xoá en có thể = 1,0 ở fold 0 / 1 / 3 / 4, fold 2 0,992 → 0,999; 0056 thành tệp thật bị báo mới (G1 +1 ở nền này).

## Kết quả (23:20, `experts/P4/n1206/a3e2/out/BAO_TU_SINH.md`; báo cáo `experts/P4/dem/N1206_A3E2.md`)

- Đếm thô nền vft4vs2 (xong 22:58, sau khi bound / thước đã phát; chỉ ghi lại): tệp thật 4 → 4 đỉnh được cộng (0056, 0268); sửa 773 → 403; mối sót 271: 66 có z > 5, 44 được cộng.
- **MULCQE2 en: TRƯỢT G2.** A2X + A1R, TB 3 nền: 10x en 0,5896 (cần ≥ 0,6324), 7b en 0,6413 (cần ≥ 0,6723). G1 41 ≤ 43 ĐẠT; G3 7a 0,8698 / 10g 0,8299 ĐẠT; vi không đổi ĐẠT.
- Req 10 phần P4 en 0,7559 → 0,7458; hệ thống en 0,7122 → 0,7056.
- Ngưỡng xoá en bị ghim 1,0 ở 3 fold (vft4v) / 4 fold (s1, s2), đúng như đọc trước.
- Bản phụ MULCQE2N chưa chạy: phiên chính giữ job ở `hang/hoan_0612uu`.
