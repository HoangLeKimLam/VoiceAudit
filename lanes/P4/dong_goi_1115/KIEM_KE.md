# Kiểm kê chuỗi H6I8_DAYDU (seed 0) — 15/11/2026

Đọc từ mã thật (không đoán). KHO = `VoiceAudit_longvnm`, HT = `VoiceAudit_dl/he_thong_p1` (mã P0 mà mọi bước OOF `sys.path.insert(0, HT)`; `v6/` của KHO **không có** `product/fthead.py`, `boundary/tcn.py`).
Mọi tệp `.tmp_v6/cache/ft_*.pt` của KHO trùng byte với HT (đã `cmp` ft_ft2_f0 / f-1 / f3, tcn_tcn_reg_f0).
Kiểm fold: mỗi id natvi / naten gốc nằm đúng MỘT `boundary_oof_{ft2,ft4vh,ft4vq}_f{k}` và k = `person_fold` (9 010 / 9 010).

## 1. Cột GHÉP = `oof/h32f3b_vft4v.pkl[:, 0]` (= `oof/h6i8f_vft4v.pkl[:, 0]`, h6i8.py chép cột 0 sang)

| # | tầng | mã OOF (hàm) | đầu ra OOF | mô hình fold k | mô hình toàn bộ (fold 5) | hằng số cần cho fold 5 |
|---|---|---|---|---|---|---|
| G1 | hs[0] int8 | `n1111/q06_rtf/int8_ft4v.nap` (XLS-R `Gustking/...deepfake...`, giữ 1 tầng, `quantize_dynamic` Linear qint8) + `fx` từng khúc 32 s chồng 2 s | — | — (thân chung, ctx) | ctx `hidden_states[0]` | — |
| G2 | đầu FT-4v **fp32** (H32) | `n1112/h2_int8/h32.trich` → `q06_i8_day/day.diem_n` → `FTHead(int8=False)` (HT `v6/product/fthead.py`, 12 tầng LoRA 0–11 gộp) → `smooth_cols` | `.tmp_v6/cache/boundary_oof_ft4vh_f{k}.pkl` (float16) | `.tmp_v6/cache/ft_ft4v_f{k}.pt` | `ft_ft4v_f5.pt` **có** (41_cuoi_ft4v_full) | — |
| G3 | FT-2 (để tách TCN) | OOF: `boundary_oof_ft2_f{k}.pkl` (đầu FT hệ thống, chấm khúc 16 s, fp32 lúc học) | — | `ft_ft2_f{k}.pt` | `ft_ft2_f-1.pt` (bản cuối P0) **có** | — |
| G4 | fuse1' | `ft3_ghep.ghep(fuse1, ft2, ft4vh)`: σ(0,5 lg FT4v + 0,5 (2 lg fuse1 − lg FT2)), EPS 1e-4, ra float16 | `oof/fu_ft4vh.pkl` | — | — | — |
| G5 | verify_v1 | `cham_bo_moi --ban vft4vh --p6-tron ft4vh --cham-nat` (`hoc_fold` 3 HGB ghép + 1 HGB xoá cân lớp; `arm_verify.file_feats`, p6 = fuse1 cột 0/1 thay bằng fuse1'; z = `xlsr_frames/<id>.npy`; độ bất ngờ = Ridge fold k) | `oof/vft4vh.pkl` | **KHÔNG lưu** (học trong bộ nhớ) → phải học lại để kiểm khớp | `cuoi/verify_vft4vh.pkl` **có** (mg, mx, ridge) | — |
| G6 | gộp muộn vi (zipwh bag3) | `q06_i8_day/day.day` với `M01_CD=cache/n1113_f3_h32_bag3` → `q06_rtf/thanh_vien.gop(nen=vft4vh, [wh, zf], g 0,1)`, `he_so` (LAM 0,5) | `oof/q06i8d_zw_vft4vh.pkl` → `h32f3b_vft4v` | whisper A1 `cache/n1111_m01_nen_vi/m{,_s1,_s2}_f{k}.pt`, Zipformer `.../a2z/m{,_s1,_s2}_f{k}.pt`; bảng ứng viên + dự đoán bag3: `cache/n1113_f3_h32_bag3/{ung.pkl, pred_f*.npy, a2z/pred_f*.npy}` (f3.py, cửa sổ ±0,6 s / ±1 s, mel / fbank ép float16) | `m{,_s1,_s2}_f5.pt` cả A1 và a2z **có** (45_cuoi_*) | **(b)** trung vị / p99 của logit nền và của mỗi thành viên trên ứng viên tệp thật vi không VSS (`ok`: p nền > 2e-4, đủ thành viên), gộp MỌI fold |
| G7 | W (en cột 0) | `day.day` → `wx.them` (LAM 0,5) + `day.ap` khớp ±1 / ±2 khung, cổng g 0,1; bảng **cũ** `cache/n1111_m01_nen_vi/ung.pkl` (đỉnh nền fp, `wx.CD` cứng, không theo M01_CD), dự đoán `pred_f*.npy` (A1 seed 0) | `h32f3b_vft4v[:, 0]` en | A1 `m_f{k}.pt` | `m_f5.pt` **có** | **(b)** trung vị / p99 logit nền + A1 trên ứng viên tệp thật en, mọi fold |

## 2. Cột XOÁ = `oof/h6i8f_vft4v.pkl[:, 1]`

| # | tầng | mã OOF | đầu ra OOF | mô hình fold k | mô hình fold 5 | hằng số |
|---|---|---|---|---|---|---|
| X1 | đầu FT-4v **int8** | `q06_i8_day/day.trich` → `diem_n` → `FTHead(int8=True)` | `boundary_oof_ft4vq_f{k}.pkl` | `ft_ft4v_f{k}.pt` | `ft_ft4v_f5.pt` **có** | — |
| X2 | fuse1' int8 | `ft3_ghep --tag ft4vq` | `oof/fu_ft4vq.pkl` | — | — | — |
| X3 | verify_v1 int8 | `cham_bo_moi --ban vft4vq --p6-tron ft4vq --cham-nat` (job 30_q06_c3_vft4vq) | `oof/vft4vq.pkl` (= cột 1 `q06i8d_zw_vft4vq`) | không lưu → học lại | **THIẾU (a)** → `verify_cuoi.py --p6-tron ft4vq --ra vft4vq` | — |
| X4 | en: X0 int8 | `day.day(nen vft4vq, ra q06i8d_vft4v, g 0,1)`: Z = 0,5 (z(A1) + z(A2Z)), `X0.z_theo_fold`, LAM 0,5, khớp ±1/±2, bảng **cũ** `cache/n1111_q03_xoa_tvien/{ung.pkl, pred.npz}` (đỉnh cột 1 ≥ 0,02 của nền fp STACK) | `oof/q06i8d_vft4v.pkl[:, 1]` | A1 `m_f{k}.pt`, a2z `m_f{k}.pt` (seed 0; mel / fbank KHÔNG ép float16) | `m_f5.pt` cả hai **có** | **(b)** mỗi thành viên: (p99 − tv)(lv) trên ref ∩ thành viên có, tv / p99 thành viên; ref = tệp thật en, p nền ≥ 0,02 |
| X5 | vi: H6 | `n1113/h6_i8/h6i8.py --g 0 --ra h6i8f` với `Q03_CD=cache/n1113_h6i8` (bảng dựng lại trên đỉnh 3 nền int8, `day_du.py`): Z = nanmean(z(a2z), z(x1x), z(x1g)), LAM 1,0, không cổng | `oof/h6i8f_vft4v.pkl[:, 1]` vi | a2z `m_f{k}.pt` (X0.suy), X1 `cache/n1111_q03_xoa_tvien/x1/m_f{k}.pt` (đầu xoá = x1x, đầu ghép = x1g; fbank ép float16) | a2z `m_f5.pt`, X1 `x1/m_f5.pt` **có** (34 360 ứng viên = 17 388 hàng học fold 0 + 16 972 hàng fold 0 — khớp, không lỗi) | **(b)** như X4, ref = tệp thật vi không VSS |

## 3. Đầu vào / phụ trợ

| thứ | nguồn | ghi chú |
|---|---|---|
| fuse1 (T × 6) | ctx (P0); OOF: `.tmp_v6/cache/boundary_oof_fuse1.pkl` | cột 2–4 là đặc trưng verify |
| z (T × 64) | OOF: `data_labels/realistic_v4/xlsr_frames/<id>.npy`; sản phẩm: (hs[12] − trung vị) @ `_pca64.npz` (trùng byte KHO / HT) | **ctx không có** → score.py tự chạy tầng 0–11 int8 đông lạnh từ hs[0] |
| FT-2 | **ctx không có** | **(c)** xem §4 |
| Ridge bất ngờ | `cham_bo_moi.surprise_folds` (fold k) / `verify_cuoi.ridge_toan_bo` (fold 5, có trong `verify_vft4vh.pkl`) | |
| whisper-small cấu hình | HF hub `openai/whisper-small` | trọng số A1 đã chứa 6 tầng đầu + embed cắt 60 → chỉ cần config + feature extractor |
| Zipformer | mã `n1111/m01_nen_vi/zf/` (VietASR, Apache-2.0) | `mo_hinh(nap=False)` + state dict |

## 4. Phần THIẾU và cách tạo

- **(a)** verify int8 toàn bộ: `verify_cuoi.py --p6-tron ft4vq --ra vft4vq` → `cuoi/verify_vft4vq.pkl` (tên mới). Kèm học lại 5 mô hình fold (vft4vh, vft4vq) để kiểm khớp, chép mã sang `n1115/dong_goi/verify_folds.py`, kiểm: dự đoán lại OOF `vft4vh.pkl` / `vft4vq.pkl` từ mô hình học lại.
- **(b)** hằng số z: `n1115/dong_goi/hang_so.py` tính từ đúng bảng / dự đoán OOF / nền seed 0 như mã gốc; fold k (ref fold ≠ k) và fold 5 (ref mọi fold). Kiểm: phát lại G6 / G7 / X4 / X5 bằng hằng số + hàm gộp của gói trên dự đoán OOF trong bảng → phải TRÙNG `h32f3b_vft4v[:, 0]` / `h6i8f_vft4v[:, 1]`.
- **(c)** TCN / FT-2: ctx chỉ có fuse1. Phương án: (1) tự tính FT-2 trong score.py từ hs[0] (tầng 0–5 XLS-R int8 đông lạnh → hs[6] → `FTHead(ft_ft2, int8=True)`, đúng như `Product.encode` chạy int8) rồi lg TCN = 2 lg fuse1 − lg FT2 — giữ đúng công thức OOF, khớp chính xác với fuse1 sản phẩm; (2) chạy thẳng TCN-reg trên z (bỏ qua fuse1 ctx); (3) xin P0 thêm FT-2 vào ctx (cấm liên hệ P0). **Chọn (1)**, cho phép ctx["ft2"] ghi đè (để kiểm khớp với OOF FT-2 và nếu P0 sau này đưa sẵn).
- Lệch định nghĩa cố hữu của OOF (không phải lỗi mã): W (G7) và X0 (X4) dùng bảng ứng viên trên đỉnh nền **fp**, khớp đỉnh int8 / H32 ±1/±2 khung, điểm thành viên tính ở khung của bảng; đỉnh không khớp giữ nguyên nền. Sản phẩm không có bảng → score.py chấm thành viên ở chính đỉnh. Kiểm khớp báo cả hai chế độ (mô phỏng bảng / sản phẩm).
