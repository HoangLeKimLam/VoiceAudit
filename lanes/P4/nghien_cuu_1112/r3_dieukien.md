# r3_dieukien — «không nhóm điều kiện nào < 60 % mức gốc» trên NỀN ZW+X0+W+X (n1112, 12/11 tối)

> Nguồn chỉ tiêu: `lanes/P4/CLAUDE.md` §2. Nén < 24 kbps (amrwb_12) báo riêng, không tính. Không học / chọn trên `p4_dieukien` / `p4_dieukien_kenh` / `m08_dieukien2` — các bộ này chỉ để ĐO.
> Mã: `experts/P4/n1112/r3_dieukien/` · bảng: `experts/P4/dem/N1112_R3_DIEUKIEN.md` · cache: `experts/P4/cache/n1112_r3_dieukien/`.

## Cổng (ĐẶT TRƯỚC — 12/11 17:16, trước khi có bất kỳ số nào của ZB và của bảng nền)

### Việc 1 — đo lại T4.5 trên NỀN (chỉ đo, không cổng)
- Ma trận điểm của tệp điều kiện dựng **đúng như** bản nộp: cột ghép vi = zipwh (a2z.gop), cột ghép en = W (wx.gop), cột xoá = X0 (q03 x0.gop), λ / hằng số z lấy y nguyên từ bảng ứng viên tệp tự nhiên (fold khác); thành viên chấm lại tệp điều kiện bằng mô hình fold = person_fold (OOF).
- Kiểm trước khi tin: áp đúng hàm này lên tệp tự nhiên phải tái lập `q02_zwx_<s>.pkl` cột 0 và `q03x0_<s>.pkl` cột 1 (sai lệch ≤ 1e-3 do float16); chấm lại thành viên trên ứng viên tệp tự nhiên phải khớp `pred_f*.npy` (|Δ logit| ≤ 1e-2).
- Chấm: `do_dieu_kien.nguong` / `cham_tep` @ 0,5 %/kênh, ngưỡng từ tệp thật natvi / naten gốc fold khác **của chính bản nền**; × gộp 3 seed nền, KTC 95 % bootstrap ghép đôi theo nguồn (như m08 `tong.py`).
- Không có giải mã học A1 / A2X trong T4.5 (như mọi bảng T4.5 trước) — ghi rõ là giới hạn.
- Đo thêm hai trần (số mới, cho ô vang): (T1) **ngưỡng theo điều kiện, in-sample** = q 0,5 % trên tệp thật CỦA điều kiện đó (trần mọi cách hiệu chuẩn / ước RT60 mù); (T2) **phủ ứng viên**: tỉ lệ thao tác có đỉnh ứng viên (cột ghép > 2e-4, cột xoá ≥ 0,02) trong ±100 ms ở dk / ở gốc = trần mọi thành viên chấm lại trên ứng viên của nền.

### Việc 2 — ứng viên ZB: Zipformer = TB logit (Zipformer sạch m01 s0, Zipformer tăng cường q07 Ý 1), whisper giữ sạch
- **Cơ chế:** q07 Ý 1 THAY thành viên bằng bản tăng cường ⇒ điều kiện +0,05 nhưng 7a vi −0,012. Bagging seed sạch cho 7a vi +0,004 (#214). TB một bản sạch + một bản tăng cường giữ phần dấu sạch, thêm phần bền kênh, và giảm phương sai như bag. Không học gì mới (mô hình `hocz/mq07_f*.pt` đã có, OOF đúng fold).
- **Khác hướng đã đóng:** không thay thành viên (q07 Ý 1), không bag 2 seed sạch cả A1 + Zip (bag2, vượt RTF 0,061), không bag lệch kiến trúc. Chỉ thêm **một** forward Zipformer.
- **Cấu hình duy nhất** (không thêm sau khi có số): ZB = zipwh với thành viên Zip = TB(zip, zipaug); A1 sạch; λ 0,5, hằng số như a2z.gop; X0 / W / X không đổi.
- **Bước 0 (CPU, điểm q07 có sẵn trên 8 ô vi, nền vft như q07 `t45`):** ghép vi × (thay + chèn, gộp 3 seed) TB trên m08 on10b / on10c / zalo / gọi + p4dk_kenh zalo / gọi: ZB − zipwh ≥ **+0,02**; vang03 không tụt > 0,02. Không đạt ⇒ dừng.
- **Cổng nhận (3 seed nền @ 0,5 %, so REF = `gt_p4_q02_zwxx0_<s>_ns005` cùng seed, giải mã A2X như bag):**
  1. Đích: trên bảng T4.5 nền đầy đủ (Việc 1), ghép vi × (thay + chèn) TB các ô kênh gọi / ồn {m08 zalo, gọi, volte, on10, on10b, on10c; p4dk_kenh zalo, gọi, volte, whatsapp} ZB − REF ≥ **+0,02**, cận dưới KTC 95 % bootstrap ghép đôi theo nguồn > 0, và TB theo từng seed nền ≥ 0.
  2. Số ô ghép vi < 0,60 (mọi điều kiện trừ amrwb_12) không tăng; vang03 ghép vi không tụt > 0,02.
  3. 7a vi TB ≥ REF − 0,005; 7b vi TB ≥ REF − 0,01; Req 10 ghép vi / en và xoá vi / en TB ≥ REF − 0,005; vu oan (b) ghép / xoá tổng 3 seed ≤ REF + 1.
  4. RTF S-b mọi tệp vi ≤ 0,060 (phương pháp q12: thêm 1 Zipformer forward trên ứng viên qua cổng G1).
  - SE căn cứ: × một ô n ≈ 200–500 lượt bắt ⇒ SE ≈ 0,03; TB 10–12 ô cùng nguồn, ghép đôi ⇒ SE hiệu ≈ 0,01 ⇒ +0,02 ≈ 2 SE.

## Kết quả (bàn giao giữa chừng 12/11 17:25 — CHƯA có số bảng / ZB)
- ✅ Kiểm tái lập: `ap()` trên 9 010 tệp tự nhiên × 3 seed tái lập `q02_zwx` cột 0 + `q03x0` cột 1, max|Δ| 2,4e-4 (float16), 0 tệp lệch; cột 1 `m01_nen_vi` ≡ vft.
- ✅ Bảng ứng viên tệp điều kiện: 28 533 tệp, 146 163 ứng viên (p4dk + kênh 56 343; m08 89 820).
- Đang chạy / trong hàng (`experts/P4/dem/hang/`): `00_0uutien_r3_dieukien_a_kiem_ung` (bước `buoc0` ZB → `cache/n1112_r3_dieukien/buoc0.md`), `00_0uutien_r3_dieukien_b_smoke` (GPU: chấm lại thành viên trên ứng viên tự nhiên, phải |Δ| ≤ 1e-2), `30_..._c_suy_p4dk` (GPU ≈ 45–120 phút), `30_..._d_suy_m08` (GPU ≈ 70–150 phút), `20_..._e_zb_nhan` (CPU, chỉ chạy nếu bước 0 ZB ĐẠT: ghep_thu 3 seed + bao + RTF), `40_..._f_tong` (CPU, bảng cuối → `experts/P4/dem/N1112_R3_DIEUKIEN.md`).
- Cần người đọc lại: `buoc0.md`, `kiem_suy.log`, `N1112_R3_DIEUKIEN_ZB.md` + `rtf.log` (mục 3–4 cổng nhận), `N1112_R3_DIEUKIEN.md` (mục 1–2 cổng nhận tự in cuối bảng).
