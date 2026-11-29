# B2 — W6 + mẫu âm khó (rút lặng lành tính + hội thoại en)

Long, 20/11 17:00: chọn B2 (`lanes/P4/NGHIEN_CUU_2011.md` §4). Viết 20/11 17:40, **TRƯỚC khi có số**.

## Vì sao

W6 (cột xoá LoRA w2v-BERT đoạn 6 s) tăng 7b en 0,617 → 0,680 nhưng trượt bộ thực tế ở 2 ô vu oan en:
- `p4_catlang_B` en 2 → 4 / 23. Tệp thật ở bộ này là bản **«rút_lặng» lành tính** (`e2_sua_thuoc.py rut`: rút 40–60 % một khoảng lặng ≥ 0,25 s, cắt S3, nhãn 01). W6 coi vết cắt trong lặng là xoá lời.
- `p4_that_ngoai_icsi` en 4 → 6 / 100: họp nhiều người, micro xa.
Mẫu âm học hiện tại (`tam_hn.pkl`, nhóm c) chỉ lấy từ đỉnh trên natvi / naten, không có loại nào ở trên.

## Cách làm

Bảng học mới `tam_b2.pkl` = `tam_hn.pkl` + nhóm **d** (y = 0):
- **N1 rút lặng:** với mỗi tệp thật natvi (không VSS) / naten `cfg = goc`, sinh 1 bản rút lặng đúng công thức `e2_sua_thuoc.rut` (khoảng lặng tìm bằng năng lượng `nguong_lang`, không cần ASR); hàng d tâm tại điểm nối, fold = fold của tệp nguồn. Ghi wav vào `experts/P4/cache/n1120_b2/rl/`.
- **N2 hội thoại en:** `p4_hoc_am_mien` (EdAcc 515 + VoxPopuli 700 tệp validation, người không trùng naten, nhãn «chỉ học làm âm»): chấm dày W6 (seed 0), lấy ≤ 3 đỉnh cao nhất / tệp (cách ≥ 0,3 s); fold = băm theo người (5 fold).
- **Loại trừ:** mọi tệp nguồn / host xuất hiện trong bất kỳ tập CHỈ CHẤM nào (`p4_catlang_*`, `p4_xoakhop_mophong`, `p4_suatay_*`, `p4_that_ngoai_*`, `p4_tepdai_dev_*`, `p4_dieukien*`, `p4_vangtruoc`, `amilong`) và `meta.giu_kin`.
- Học W6B2 = cấu hình W6 y nguyên (`FT8_K=6 FT8_DOAN=6 FT8_TAM=0.75`, LoRA seed 0, 5 fold), chỉ đổi bảng học. Sau đó: chấm dày → `h6ft8` → `ghep_thu` 3 nền → thước cuối → bộ thực tế, như chuỗi `9z_*`.

## Cổng đặt trước (so ứng viên FBGME3_FTBE3 trừ khi ghi khác)

Natvi (thước cuối, 3 nền):
1. 7b en TB ≥ +0,02 so ứng viên **và** ≥ W6 − 0,01.
2. 7a vi ≥ −0,005; 7a en ≥ −0,005.
3. Vu oan vi (vg + v03, tổng 3 nền) ≤ +1; vu oan en ≤ +1.
4. Ổn định: so cặp bootstrap gộp 3 nền (`w6_gop.py`), cột xoá en: P(Δ > 0) ≥ 0,90.

Bộ thực tế (`bao_kv`, nền vft4v, so FBGE_FTBE ứng viên):
5. `p4_catlang_B` en vu oan ≤ 3 / 23; `p4_that_ngoai_icsi` en vu oan ≤ 5 / 100.
6. Gộp mọi bộ: xoá en tăng (kiểm dấu theo ô p ≤ 0,05); vu oan gộp mỗi ngôn ngữ không tăng quá 1 điểm % và ≤ 3 %.
7. Không ô xoá / ghép nào tụt > 2 điểm % và > 1 tệp (luật cũ, chỉ áp cho ô bắt, không áp cho ô vu oan đã có mục 5–6).

Qua cả 7 mục ⇒ đề nghị Long nhận W6B2. Trượt ⇒ ghi lại, không chỉnh cổng.

## Ghi chú luật
- Không học trên tập chỉ chấm: N1 sinh từ tệp nguồn của natvi / naten (cùng nguồn với catlang nhưng loại host đã dùng trong catlang); N2 từ tập «học làm âm».
- 1 seed, 5 fold (luật 18/11). Không chạy seed xác nhận.
