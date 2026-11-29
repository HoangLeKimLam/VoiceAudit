# BAO dd_hoc — LoRA w2v-BERT cột XOÁ học thêm DỮ LIỆU CÀO (p4_dd_*) để bền ngoài thực tế — 17/11

Agent `dd_hoc` (P4). Mã: `experts/P4/n1116/dd_hoc/` (`dd_hoc.py`; bản sao `h6dd.py` ← `ft_ben/h6fb.py`, `ft_dd.py` ← `thuc_te/ft.py`, `bao_dd.py` ← `thuc_te/bao.py`, chỉ đổi đường dẫn; `cong.py` = cổng tự động). Cache: `experts/P4/cache/n1116_dd_hoc/` (trần 30 GB). Job: `9h_*`.
Backbone `facebook/w2v-bert-2.0` (MIT, 580 M). Công thức LoRA = `ssl_ft` / FTBE, KHÔNG đổi (r 16, α 32, tầng 13–18, đầu `ssl_lon.dau` {12, 14, 16, 18}, 2 epoch, bs 32, lr 3e-4, đoạn 3,015 s, tâm lệch [1, 2] s). Không tăng cường (đó là việc của `ft_ben`); chỉ thêm DỮ LIỆU.

## 0. Thiết kế (chốt trước khi chạy, 17/11 ~19:45)

**Bảng mới `moi.pkl`** (cột xoá) từ các bộ cào ĐẠT kiem_bo lúc chạy: `p4_dd_tepdai_vi` (53+ kênh YouTube vi), `p4_dd_tepdai_en` (79 kênh en), `p4_dd_tepdai_en_earn` (Earnings-21, 15 cuộc gọi), `p4_dd_dk_vi`, `p4_dd_dk_en_earn` (+ `p4_dd_dk_en` nếu đạt kiem_bo khi `9h_01` chạy) (sửa rồi qua vang thật / kênh / nén), `p4_dd_voices` (VOiCES, phòng thật):
- **dương** = mốc xoá `C.joints2(meta)[1]` của mọi tệp có sửa (xoá); **mốc ghép KHÔNG dùng** (không làm dương, không làm âm — ft_ben lấy mốc ghép làm âm của cột xoá; tôi bỏ vì một mối ghép không phải vu oan ở mức tệp);
- **âm ngẫu nhiên (r)** = k điểm đều U(0,5, dur − 0,5) / tệp THẬT (không sửa), k = min(1 + dur/30 s, 12);
- **âm cứng (c)** = k đỉnh cao nhất (cách nhau ≥ 0,5 s) của LoRA `ssl_ft` seed 0 (`m_f{fold}.pt` = thành viên FTBE, mô hình đúng fold của tệp) chấm DÀY tệp thật đó. Tệp thật không có sửa nên điều kiện «cách mốc sửa ≥ 1 s» tự thoả.
- Âm thanh tệp thật của bộ dk = tệp gốc qua đúng kênh / vang (`nguyen_ban` của dk), nên âm cứng phủ cả điều kiện kênh.

**Fold**: `C.D.person_fold(meta)` = `assign_fold([person])` (băm `person`: `yt:<kênh>`, `earnings21:<id>`, `libri:<người>`). Mọi bản ghi của cùng kênh / người (cả bản dk dẫn xuất) cùng fold. Kiểm 17/11: 0 người trùng natvi / naten (456 người). Hệ quả của luật tập khoá cào (`crc32 % 5 == 0` bị loại): **người cào chỉ rơi vào fold 1–4, fold 0 không có hàng mới** ⇒ đầu fold 0 học trên toàn bộ hàng mới, natvi fold 0 vẫn là OOF sạch.

**Học**: tam_hn cũ (58 328 hàng, đặc trưng hs[12] của `ssl_ft` dùng chung, chỉ đọc) ∪ bảng mới (hs[12] cache riêng `f12_moi.npy`), mỗi hàng 1 lần (không lặp), số bước = 2 epoch trên hợp. 1 seed sàng lọc (seed 0) → qua cổng thì seed 1, 2 (`FT_SEED`), ghép seed nền ↔ seed LoRA như `9s_30_tc.job`.

**Dev (để CHỌN)**: chỉ phần cào, OOF fold khác (hàng mới fold f chấm bằng đầu học không có fold f): AUC dương vs âm ngẫu nhiên / âm cứng, so LoRA `ssl_ft`. Không có siêu tham số nào được chọn (một cấu hình cố định) ⇒ dev chỉ để báo. Bộ thực tế cũ (`p4_tepdai_dev_*`, `p4_dieukien*`, `p4_that_ngoai_*`, `p4_suatay_*`, `p4_vangtruoc`, `p4_catlang_B`, `p4_xoakhop_mophong`, `p4_tachkenh`) CHỈ CHẤM.

## 1. Cổng — đặt TRƯỚC khi xem số (17/11 ~19:45, trước job đầu tiên; tự chấm bằng `cong.py` trong job)

Bản **DD** = công thức FTBE (vi: z-TB của a2z, x1x, x1g, ft; en: z(ft) trên đỉnh cột 1 q06i8d), ft = LoRA dd.

**(i) natvi / naten, thước cuối** (`tc.py --thuoc cuoi`, 3 seed nền):
- sàng lọc (LoRA seed 0 ghép cả 3 seed nền, so **FTBE** cùng kiểu 1 seed LoRA: 7b vi 0,4541, 7b en 0,6267, 7a vi 0,8031, vg 10);
- xác nhận (LoRA seed 0/1/2 ↔ nền vft4v/s1/s2, so **FTBE3**: 7b vi 0,4619, 7b en 0,6171, 7a vi 0,8031, vg 10);
- điều kiện: 7b vi và 7b en giảm ≤ 0,01; 7a vi giảm ≤ 0,005; vu oan ghép vi ≤ +1.

**(ii) bộ thực tế** (harness `thuc_te`, bản sao chỉ đổi thư mục ra; ngưỡng = phân vị 1 − 0,5 % max tệp thật natvi / naten fold khác trên OOF natvi CỦA CHÍNH BẢN `h6ddbe_vft4v`; chỉ seed nền vft4v như `thuc_te`), so hàng **FTBE** của `experts/P4/dem/N1116_THUC_TE.md`:
- (a) `p4_tepdai_dev_vi` vi xoá ≥ +10 điểm % (FTBE 0/50 ⇒ cần ≥ 5/50);
- (b) không ô nào (bộ × ngôn ngữ × thay / chèn / xoá, gồm từng điều kiện của `p4_dieukien_kenh`) tụt > 2 điểm %, và không ô vu oan nào tăng > 2 điểm %; NGOẠI LỆ ghi trước: ô n < 50 lệch đúng 1 tệp thì ghi lại, không trượt (1 tệp ở n 12–48 đã là 2–8 điểm);
- (c) tổng vu oan trên `p4_that_ngoai_*` (9 bộ) không tăng (FTBE: 4, đều icsi).
- Mục tiêu báo riêng (không phải cổng): zalo / vang / xoá khớp mô phỏng (×), chỉ tiêu P0 ≥ 0,60 × mức gốc.

**Luật dừng (trong job)**: `9h_07` ghi `experts/P4/dem/N1116_DD_CONG1.txt`; `9h_11`/`9h_12` (seed 1, 2) và `9h_20` (xác nhận 3 seed) chỉ chạy nếu dòng cuối là `KET QUA: QUA`, ngược lại thoát 0 không làm gì. Nhận bản = `N1116_DD_CONG3.txt` QUA.

Ghi chú trung thực đặt trước: bộ thực tế chỉ seed nền 0; các ô n nhỏ (12–50) ⇒ (b) nhạy nhiễu; harness FTBE lấy điểm ft dày tại khung đỉnh, OOF natvi lấy điểm cửa sổ bảng (lệch định nghĩa có sẵn của `thuc_te`).

## 2. Chuỗi job (hàng đợi; GPU nặng ở `cho1/` = cuda1)

| job | hàng | GPU khai | DEP | việc | ra |
|---|---|---|---|---|---|
| `9h_01_day` | cho1 | 2 300 | `9d_21_sinh_vi_d3`, `9d_12b_dk_en` xong / lỗi | chấm dày `ssl_ft` seed 0 trên tệp thật p4_dd_* (~64 h âm + đợt 3) | `cache/n1116_dd_hoc/day_ssl_ft_<bo>.pkl` |
| `9h_02_dao` | cho (CPU) | 0 | 9h_01 | bảng mới | `moi.pkl` (+ bảng fold trong log) |
| `9h_03_cache` | cho1 | 2 400 | 9h_02 | hs[12] hàng mới; `oof --mo ssl_ft` (đối chứng dev); smoke `hoc` 20 bước | `f12_moi.npy`, `oof_ssl_ft_moi.npy` |
| `9h_04_hoc` | cho1 | 2 400 | 9h_03 | LoRA dd seed 0, 5 fold; `bao` | `m_dd_f*.pt`, `oof_ft_dd.npy`, `dem/N1116_DD_HOC_AUC.md` |
| `9h_05_tc` | cho (CPU) | 0 | 9h_04 | `h6dd.py` → `ghep_thu` 3 seed nền → `tc.py` (TR3 / FTBE / DD) | `oof/h6ddbe_*.pkl`, `dem/N1116_DD_TC.md` |
| `9h_06_tt_day` | cho1 | 2 300 | 9h_04 | `ft_dd.py hs` + chấm dày dd trên 18 bộ thực tế + `p4_dieukien_kenh__goc` | `cache/n1116_dd_hoc/tt/` |
| `9h_07_cong1` | cho (CPU) | 0 | 9h_05, 9h_06 | `bao_dd.py --ban DD` + `cong.py` sàng lọc | `dem/N1116_DD_THUC_TE.md`, `dem/N1116_DD_CONG1.txt` |
| `9h_11_hoc_s1`, `9h_12_hoc_s2` | cho1 | 2 400 | 9h_07 (+ 9h_11) | chỉ nếu CONG1 QUA: LoRA seed 1 / 2 | `m_dd_s{1,2}_f*.pt`, `oof_ft_dd_s{1,2}.npy` |
| `9h_20_tc3` | cho (CPU) | 0 | 9h_12 | chỉ nếu CONG1 QUA: `h6ddbe3` 3 seed → ghep_thu → tc (TR3 / FTBE3 / DD / DD3) → `cong.py` | `dem/N1116_DD3_TC.md`, `dem/N1116_DD_CONG3.txt` |

Lệnh tay tương đương (từ KHO, env như job; `PY=".venv/bin/python -X utf8 -B -W ignore"`, `M=experts/P4/n1116/dd_hoc`):
```
$PY $M/dd_hoc.py day --mo ssl_ft                 # GPU
$PY $M/dd_hoc.py dao
$PY $M/dd_hoc.py cache && $PY $M/dd_hoc.py oof --mo ssl_ft     # GPU
[FT_SEED=s] $PY $M/dd_hoc.py hoc --tag dd[_s<s>]  # GPU, bỏ qua fold đã có oof_<tag>_f*.npz
$PY $M/dd_hoc.py bao --tag dd [--goc _s<s>]
DD_TAG=dd $PY $M/h6dd.py --vi a2z,x1x,x1g,ft --en --enm ft --ra h6ddbe
FT_CD=$PWD/experts/P4/cache/n1116_dd_hoc FT_TAG=_dd $PY $M/ft_dd.py hs; ... ft_dd.py day --bo <bộ...>          # GPU
FT_CD=... FT_TAG=_dd FT_NAT=h6ddbe_vft4v $PY $M/bao_dd.py --ban DD --bo <bộ...> --md experts/P4/dem/N1116_DD_THUC_TE.md
$PY $M/cong.py --tc <md tc> --moi DD --ref FTBE --tt <md DD> --tt_moi DD --tt_ref_md experts/P4/dem/N1116_THUC_TE.md --tt_ref FTBE --ra <txt>
```
Nếu một job vào `loi/`: đọc log `experts/P4/dem/hang/log/9h_*.log`, sửa, chép job về `cho/` hoặc `cho1/` (các bước bỏ qua phần đã có).

## 3. Nhật ký / trạng thái

(cập nhật dưới đây sau mỗi bước)

### 3.1 17/11 ~20:00 — mã + smoke CPU, chuỗi đã nộp
- Kiểm dữ liệu: tệp THẬT (không sửa) cần chấm dày: tepdai_vi 214 tệp 17,96 h; tepdai_en 165 / 16,11 h; earn 42 / 5,49 h; dk_vi 88 / 6,73 h; dk_en_earn 42 / 5,49 h; voices 2 833 / 12,39 h (≈ 64 h, chưa tính đợt 3 vi đang nối thêm và dk_en). 0 người trùng natvi / naten.
- Smoke `dao` (CPU, điểm giả, 2 bộ Earnings): 168 tệp / bộ, 15 người, mỗi bộ 126 dương + 462 âm (r) + 462 âm (c); fold 0 = 0 hàng (đúng như dự kiến), fold 1–4 = 438 / 648 / 244 / 770 hàng. `selftest` đạt. `cong.py` thử trên bảng cũ (TR3 vs FTBE) cho đúng các ô tụt đã biết.
- Đã nộp: `cho1/` 9h_01, 9h_03, 9h_04, 9h_06, 9h_11, 9h_12; `cho/` 9h_02, 9h_05, 9h_07, 9h_20. 9h_01 chờ `9d_21_sinh_vi_d3` + `9d_12b_dk_en` (agent cao_da_dang) xong.
- 19:38 `9h_01_day` phát trên cuda1 (gồm cả `p4_dd_dk_en` vì đã ĐẠT kiem_bo lúc chạy). Đo: tepdai_vi 214 tệp / 17,96 h trong 1 541 s, **RTF 0,024**, VRAM allocated / reserved 1 107 / 1 304 MiB (khai 2 300 đúng).
