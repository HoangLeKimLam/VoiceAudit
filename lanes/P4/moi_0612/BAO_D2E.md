# BAO D2E — bỏ bão hoà fp16 ở cột xoá (đặt trước, 06/12 ≈ 19:22, TRƯỚC mọi phép đo thước cuối)

Luồng D2E của đợt 06/12 tối (luật: `LUAT_AGENT.md`; ý tưởng: `HUONG_FABLE_0612.md` mục D2). Nền so sánh = **W6B2M3_DU** (`gt_p4_w6b2m3_<s>_ns005`, cây `VA_i8du`).

## 1. Số đã thấy trước khi đặt cổng (chẩn đoán, chỉ CPU, chỉ đọc; `experts/P4/n1206/d2e/diag.py`)

Ngưỡng tính đúng như thước cuối (`Ctx9.th("b1")`, phân vị higher, bỏ VSS, 0,5 %). Mốc xoá = `joint` của thao tác xoá; đỉnh mốc = max cột 1 trong ±0,5 s.

| nền | lg | n mốc | ngưỡng 5 fold | mốc == 1,0 (= max) | mốc hoà ngưỡng | giá trị phân biệt ≥ ngưỡng min | tệp thật max == 1,0 |
|---|---|---|---|---|---|---|---|
| vft4v | en | 594 | 0,99951 / 0,99951 / 0,99365 / 0,99805 / 0,99805 | 49,8 % | 3,0 % | 14 | 0,3 % |
| vft4vs1 | en | 594 | 0,99902 / 0,99902 / 0,99219 / 0,99805 / 0,99805 | 50,5 % | 0,8 % | 14 | 0,3 % |
| vft4vs2 | en | 594 | 0,99854 / 0,99854 / 0,99609 / 0,99805 / 0,99805 | 47,3 % | 1,0 % | 9 | 0,3 % |
| vft4v / s1 / s2 | vi | 537 | 0,957–0,990 | 4,8 / 5,4 / 5,2 % | 0,0 / 0,6 / 0,0 % | 44–56 | 0,0 % |

- Kiểu lưu: OOF `h6w6b2m3_<s>` float16; bound ghép float16 (`ghep_thu.merge_frames` ép `astype(np.float16)` — hợp đồng H3 của P0).
- Nguồn gốc: 100 % mốc en có đỉnh == 1,0 nằm ở **khung ứng viên H6** (được `cot1` tính lại); giá trị nền vào (`q06i8d_<s>` cột 1) ở đó == 1,0 chỉ 0–0,7 %. ⇒ **bão hoà sinh ở khâu chồng H6 → lưu fp16** (`h6ft8.py` ép float32 rồi `C.save_oof` ép float16: mọi logit > 8,32 thành 1,0), KHÔNG ở đầu vào, và KHÔNG do mã P0 tạo ra (P0 chỉ giữ fp16 — nên phép nén phải làm TRƯỚC khi giao cột).
- **`--nen k` có sẵn của `h6ft8.py` KHÔNG khử được bão hoà:** nó tính logit qua `X0.lg` (kẹp p ở 1 − 1e-4 ⇒ logit ≤ 9,21) nên mọi p > 0,9999 hoà ở σ(9,21 / k). Đo trên bản 20/11 `oof/h6w6ben3_vft4v` (W6, `--nen 3`): **46,6 % mốc en == max mới 0,95557** (bản không nén: 52,9 % == 1,0). Tức là phép đo A3 ngày 20/11 (#371, «đóng») chưa từng thật sự bỏ bão hoà — chỉ dời nó xuống 0,9556.

## 2. Bản (cố định, không quét)

`oof/h6w6b2m3n_<s>.pkl` (cây DU), mã `experts/P4/n1206/d2e/h6n.py`:

1. Dựng lại cột 1 **đúng như** `h6ft8.py --vi a2z,x1x,x1g,ft --en --enm ft` (`FT_CD=cache/n1118_vong/ft8 FT_TAG=_w6b2m3`, `--g 0`, λ = 1; dùng lại chính `nguon` / `cot1` của `h6ft8`), nhưng toàn bộ cột 1 giữ **float64** (không ép float32 giữa chừng).
2. Phép biến đổi đơn điệu, áp cho **mọi khung cột 1, cả vi lẫn en**: với p > 0,5: **p' = σ(ℓ / 3)**, ℓ = ln(p / (1 − p)) tính float64, chỉ kẹp an toàn p ∈ [1e-15; 1 − 1e-15]; p ≤ 0,5 giữ nguyên. Liên tục tại 0,5, tăng ngặt ⇒ không đổi thứ hạng trong một tệp / giữa các tệp.
3. Lưu bằng `C.save_oof` (float16) như mọi OOF. Cột ghép KHÔNG đổi (`fbgme3_<s>:0`).
- **k = 3** = giá trị mà `--nen` được viết ra để dùng (job `9q_10_a3_nen` 20/11, `de_cu_ft` #342 «nén σ(logit/3)»). Không chọn k theo số nào của bộ đo.
- Khác `--nen 3` gốc đúng hai chỗ, cả hai là sửa cho đúng ý định ghi trong chú thích mã («tránh bão hoà 1,0 ở fp16 (hoà ngưỡng), không đổi thứ hạng»): bỏ kẹp 1e-4 của `X0.lg` trong phép nén, và bỏ ép float32.
- Kiểm tái lập: fp16(cột 1 float64, chưa nén) phải trùng `oof/h6w6b2m3_<s>.pkl` của cây (đếm khung lệch, in trong log).
- Bound: `gt_p4_w6b2m3n_<s>_ns005` = `ghep_thu --col ghep=fbgme3_<s>:0 --col xoa=h6w6b2m3n_<s>:1 --f03 0.005 --freg 0.005 --fh 0.0025` (hàm `gt` của `mt.sh`).

## 3. Thước

Thước cuối (`tc.py --thuoc cuoi`, A2X) + A2X + A1R (A1R học lại trên bound mới: `giai_ma_hoc.hoc` + `gmh.do`, như `9c_lc_11`), TB 3 nền vft4v / vft4vs1 / vft4vs2, vi = natvi (b) không VSS, en = naten. Bảng chỉ tiêu P0 bằng `s5b.chi` + bootstrap tệp 500 lần (rng 0, thật / sửa lấy riêng, ngưỡng giữ) — chạy NỀN và D2E trên CÙNG mẫu bootstrap (so cặp). Cổng (i) đo bằng `diag.py` trên bound mới.

## 4. Cổng (đặt sẵn bởi phiên chính, chép nguyên, không đổi)

- **(i)** % mốc xoá en hoà đúng ngưỡng kênh < 0,5 % (đang 2–6 %) VÀ % mốc == giá trị lớn nhất < 5 % (đang 42–52 %). Tính **từng nền, cả 3 nền phải đạt**.
- **(ii)** Cả 10 chỉ số (vi và en: 7a, 7b, 10g, 10x, 11g; A2X + A1R, TB 3 nền) ≥ nền DU − 0,005; tệp thật bị báo mỗi ngôn ngữ (`v03` = tệp thật có dòng ghép hoặc xoá, tổng 3 nền) ≤ nền + 1 (nền: vi 19, en 27).
- **(iii)** Cận dưới KTC 90 % bootstrap của 7b en ≥ 0,647. Báo thêm P(đạt) 7b en (nền 0,97) và độ rộng KTC (nền [0,6517; 0,7009] = 0,049).
- Qua cả ba ⇒ đề nghị nhận làm cách lưu cột xoá mặc định. Trượt ⇒ ghi lại, không chỉnh.

## 5. Rủi ro đã biết (ghi trước)

- A2X của en lấy đỉnh kênh cặp trên max(cột 0, cột 1) và `decode_file` giữ 2 dòng / 16 s theo biên độ vượt ngưỡng của CẢ hai cột ⇒ nén riêng cột 1 làm cột ghép thắng thế nhiều hơn khi so biên độ; 7a / 10g en có thể xê dịch. Cổng (ii) phủ việc này. Không nén cột ghép (ngoài phạm vi giao).
- Bỏ phần hoà đang được tính là «bắt» ⇒ 7b en có thể GIẢM (20/11 ứng viên −0,009 dù khi đó hoà chưa hề được bỏ).

## 6. Job

`9f_d2e_01_dung` (dựng + bound + chẩn đoán + `tc.py`) → `9f_d2e_02_a1r_<s>` ×3 → `9f_d2e_03_so_vi` / `_en` → `9f_d2e_04_bao`. Mã `experts/P4/n1206/d2e/`; báo cáo `experts/P4/dem/N1206_D2E.md`.
