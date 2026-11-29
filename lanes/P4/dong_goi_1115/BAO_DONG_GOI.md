# Báo cáo đóng gói H6I8_DAYDU — TẠM DỪNG (15/11/2026)

**Trạng thái:** dừng theo lệnh của chủ lane (mô hình còn đổi: thử nghiệm hard-negative đang chạy, có thể thay tầng verify). Đã dừng ở một điểm sạch. Không xếp thêm job. Job `50_dg_verify` đang chạy, cứ để nó chạy xong. Chưa commit, chưa sửa CONTEXT.md, chưa ghi đè tệp OOF / cache / mô hình cũ nào. Mọi đầu ra đều mang tên mới.

## 1. Đã làm

### 1.1 Kiểm kê (`lanes/P4/dong_goi_1115/KIEM_KE.md`)
Bảng đầy đủ: từng tầng → mã OOF → mô hình fold k / fold 5 → hằng số cần tính. Các điểm chính, kiểm bằng mã và dữ liệu thật:
- Mã P0 mà mọi bước OOF nạp là `VoiceAudit_dl/he_thong_p1`. `v6/` của KHO **không có** `product/fthead.py` và `boundary/tcn.py`.
- Các checkpoint `ft_ft2_*`, `tcn_tcn_reg_*` của KHO trùng byte với HT.
- Mỗi id natvi / naten gốc nằm đúng MỘT tệp `boundary_oof_{ft2,ft4vh,ft4vq}_f{k}`, và k bằng `person_fold` (9 010 / 9 010). Giả thuyết "fold cuối thắng" của chan2 không xảy ra.
- Mô hình fold 5 đã có sẵn: FT-4v `ft_ft4v_f5.pt`, FT-2 `ft_ft2_f-1.pt`, whisper A1 và Zipformer × 3 seed `m{,_s1,_s2}_f5.pt`, X1 `x1/m_f5.pt`, verify vft4vh `cuoi/verify_vft4vh.pkl`.
- X1 `m_f5.pt` học 34 360 ứng viên, còn fold 0 chỉ học 17 388. Số này **khớp**: fold 0 lớn, có 16 972 hàng, và 17 388 + 16 972 = 34 360. Không có lỗi.
- Mô hình verify theo fold **không được lưu** lúc chấm OOF, vì `cham_bo_moi.hoc_fold` học trong bộ nhớ. Muốn chạy `--fold k` thì phải học lại.
- Lệch định nghĩa có sẵn trong OOF, không phải lỗi mã:
  - Bước W (cột ghép en) và X0 (cột xoá en) dùng bảng ứng viên dựng trên đỉnh nền **fp**.
  - Đỉnh của nền H32 / int8 được khớp vào bảng trong ±1 / ±2 khung, và điểm thành viên tính ở khung của bảng. Đỉnh không khớp được thì giữ nguyên nền.
  - Sản phẩm không có bảng, nên score.py chấm thành viên ở chính đỉnh. Cổng kiểm khớp sẽ báo cả hai chế độ.

### 1.2 Câu hỏi FT-2 / TCN (c) — đã có lời giải
ctx chỉ có `fuse1`, không có FT-2. Trong sản phẩm (`Product.encode`, chạy int8), FT-2 = `FTHead(ft_ft2, tầng 6–11, int8)` chạy trên **hs[6]** của thân XLS-R int8. Các phương án:
1. **Tự tính FT-2 trong score.py** từ hs[0] (tầng 0–5 XLS-R int8 đông lạnh → hs[6] → FTHead FT-2 int8), rồi lấy lg TCN = 2 lg fuse1 − lg FT2.
   - Giữ đúng công thức OOF (`ft3_ghep.ghep`).
   - Khôi phục đúng TCN khi fuse1 đến từ chính sản phẩm int8.
   - Tầng 0–11 đông lạnh dù sao cũng phải chạy để có z (khung L12 PCA 64), vì ctx cũng không có z. Nên FT-2 chỉ tốn thêm 6 tầng.
2. Chạy thẳng TCN-reg trên z. Cách này bỏ qua fuse1 của ctx.
3. Xin P0 đưa FT-2 vào ctx. Không được liên hệ P0.

**Chọn (1).** Kèm theo, `ctx["ft2"]` / `ctx["z"]` có thể ghi đè, để kiểm khớp với FT-2 / z của OOF. Lệch so với OOF: FT-2 trong OOF chấm ở fp32, khúc 16 s; z trong OOF là `xlsr_frames`. Mức lệch thật sẽ đo trong chế độ «sanpham» của cổng kiểm khớp (**chưa đo**).

### 1.3 (a) verify int8 bản toàn bộ dữ liệu — XONG
- `experts/P4/cuoi/verify_vft4vq.pkl` (tệp mới, sinh bởi `verify_cuoi.py --p6-tron ft4vq --ra vft4vq`, chạy trong job `50_dg_verify`).
- Đã chép vào `h6i8_v1/weights/`.

### 1.4 (b) hằng số z bản toàn bộ dữ liệu — XONG, phát lại TRÙNG BIT
- Mã: `experts/P4/n1115/dong_goi/hang_so.py`. Đầu ra: `h6i8_v1/weights/hang_so.json`.
- Bốn bước gộp muộn được tính: zipwh bag3, W, X0 en, H6 vi. Mỗi bước có hằng số fold 0–4 (ref = fold khác, như OOF) và fold 5 (ref = mọi fold).
- Kiểm: phát lại gộp muộn bằng hàm của gói (`score.gop` / `score.zs`), hằng số vừa tính và dự đoán OOF trong bảng. So với `h32f3b_vft4v[:, 0]` và `h6i8f_vft4v[:, 1]`:

| cột | ngôn ngữ | tệp | max\|Δ\| | tệp lệch > 1e-3 |
|---|---|---|---|---|
| ghép | en | 3 810 | 0 | 0 |
| ghép | vi | 5 200 | 0 | 0 |
| xoá | en | 3 810 | 0 | 0 |
| xoá | vi | 5 200 | 0 | 0 |

Như vậy tầng gộp muộn của gói và hằng số đã đúng, trên toàn bộ 9 010 tệp.

### 1.5 Mã đã viết (đã chạy selftest)
- `experts/P4/h6i8_v1/score.py`:
  - `score_file(wav, ctx, fold=5, trung_gian=None)`.
  - Mỗi tầng là một hàm riêng: `khuc`, `hs0_khuc`, `dau_khung`, `fuse1p`, `verify`, `tv_a1` / `tv_zf` / `tv_x1`, `gop`, `zs`, `khop_bang`, `cot_ghep`, `cot_xoa`.
  - Cờ `--fold k` nạp mô hình fold k từ cache của kho (chỉ để kiểm khớp). Fold 5 nạp từ `weights/`.
  - Đầu vào hs[0] nhận được ba dạng: theo khúc (chính xác), cả tệp (cắt lại theo khúc), hoặc tự tính từ wav.
  - Hook `_bang` để mô phỏng bảng ứng viên OOF.
  - `python score.py selftest` → ĐẠT.
- `h6i8_v1/_he_thong.py`: bản sao nguyên văn của FTHead / merge_lora / TCN / smooth từ HT, chỉ đổi dòng import, có ghi sha256 nguồn.
- `h6i8_v1/_p4.py`: bản sao nguyên văn các hàm P4 dùng trong OOF:
  - từ `arm_verify`: peak_feats; từ `arm_surprise`: surprise; từ `cham_bo_moi`: cham;
  - từ `a1` / `a2z`: định nghĩa mô hình, cửa sổ, mel / fbank; từ `x0`: dinh / lg.
  - Chỗ đổi duy nhất: A1 dựng `WhisperEncoder` từ config whisper-small, 6 tầng, thay cho tải từ hub. Trọng số vẫn nạp từ `m*_f*.pt`.
- `h6i8_v1/zf/`: bản sao mã Zipformer VietASR (Apache-2.0).
- `h6i8_v1/weights/` (2,2 GB): XLS-R 12 tầng fp32 (`xlsr12/`), `pca64.npz`, `ft_ft4v_f5.pt`, `ft_ft2_cuoi.pt` (= `ft_ft2_f-1.pt`), `verify_vft4v{h,q}.pkl`, `a1_m{,_s1,_s2}_f5.pt`, `a2z_m{,_s1,_s2}_f5.pt`, `x1_m_f5.pt`, `whisper_small/` (chỉ config), `hang_so.json`.
- `experts/P4/n1115/dong_goi/verify_folds.py`:
  - học lại verify fold 0–5 cho ft4vh / ft4vq;
  - tự kiểm: chấm lại OOF từ mô hình học lại phải trùng `oof/v<tag>.pkl`; fold 5 phải trùng `cuoi/verify_v<tag>.pkl`.
  - Đầu ra: `cache/n1115_dong_goi/`. Đang chạy trong `50_dg_verify`.
- `experts/P4/n1115/dong_goi/kiem_khop.py`: cổng kiểm khớp, **chưa chạy**.
  - `chon`: 8 tệp / fold / ngôn ngữ, nửa thật, nửa sửa, tổng 80.
  - `chay`: hs[0] lấy bằng `int8_ft4v.nap` đúng như lúc chấm OOF, theo khúc; chạy hai chế độ «oof» (ctx thêm FT-2 / z / bảng của OOF) và «sanpham».
  - `bao`: max|Δp|, đỉnh OOF > 0,1, khớp vị trí ±2, |Δp| tại đỉnh, đỉnh thừa; có cả tầng giữa (ft4, fuse1', verify) và FT-2 / z tự tính.

## 2. Còn dở / chưa làm
- `50_dg_verify` đang chạy: (a) đã xong; `verify_folds` ft4vh / ft4vq đang chạy. Kết quả tự kiểm (Δ so OOF) sẽ nằm ở `experts/P4/cache/n1115_dong_goi/verify_folds_{ft4vh,ft4vq}.log`. **Chưa đọc được.**
- Chạy thử fold 5 trên 1 tệp (`v6nat_ghep_thay_0000`): đang chạy lúc viết báo cáo (xem §4).
- Chưa làm:
  - cổng kiểm khớp (≥ 40 natvi + ≥ 40 naten): **chưa có số khớp nào**;
  - chạy thử bản toàn bộ dữ liệu trên 5 tệp;
  - đo RTF / bộ nhớ đỉnh (tệp 300 s + tệp 10 s);
  - `card.json`, `signs.py` (dự định chép từ `experts/P4/signs.py` dùng `_p4.peak_feats` + `refbank_p4.json`), `tests/`, `oof_h6i8_v1.pkl` (= chép `oof/h6i8f_vft4v.pkl`, cột 0 đã bằng `h32f3b_vft4v[:, 0]`).
- Chưa kiểm: XLS-R dựng lại từ `xlsr12/model.pt` có cho đúng hs / đầu ra như mô hình HF gốc hay không. Cổng kiểm khớp chế độ «oof» sẽ lộ ra nếu sai.

## 3. Phần nào không phụ thuộc mô hình, phần nào phải làm lại khi mô hình đổi

| phần | không phụ thuộc mô hình | phải làm lại nếu tầng verify (hoặc tầng khác) đổi |
|---|---|---|
| KIEM_KE.md | khung, chuỗi tầng, kết luận FT-2 / TCN, lệch bảng W / X0 | các dòng verify (G5, X3) nếu đổi công thức / đặc trưng |
| `_he_thong.py`, `zf/`, XLS-R 12 tầng, FT-2, PCA | có | không |
| `score.py`: hs[0] / khúc / đầu FT / FT-2 / z / fuse1' / thành viên / `gop` / `khop_bang` | có | `verify()` nếu verify đổi đặc trưng / mô hình / cách ra khung |
| `_p4.py` | phần thành viên + gộp | `peak_feats` / `cham` nếu đặc trưng verify đổi |
| `weights/verify_vft4v{h,q}.pkl`, `cache/n1115_dong_goi/verify_*_folds.pkl` | không | **làm lại**: học lại fold 0–5 + bản toàn bộ |
| `weights/hang_so.json` (`hang_so.py`) | mã giữ nguyên | **tính lại**: hằng số z phụ thuộc logit nền (đầu ra verify) và bảng ứng viên |
| bảng ứng viên + dự đoán thành viên OOF (F3 bag3, H6 dựng lại) | không | **dựng lại** nếu đỉnh nền đổi (như F3 / day_du) |
| A1 / Zipformer / X1 / FT-4v fold 5 | có (nếu chỉ verify đổi) | chỉ khi các thành viên đổi |
| `kiem_khop.py`, `verify_folds.py`, `hang_so.py` (phát lại) | có: dùng lại nguyên, chỉ đổi tên tag / OOF đích | đổi tên OOF đích (`vft4vh`, `h32f3b_*`, `h6i8f_*`) |

Khi có định nghĩa mô hình cuối, các bước làm tiếp:
1. Học verify mới: fold 0–5 qua `verify_folds.py`, cộng bản toàn bộ dữ liệu.
2. Dựng lại bảng và điểm thành viên nếu đỉnh đổi, rồi chạy `hang_so.py`. Phát lại phải trùng.
3. Chạy `kiem_khop.py` (chon → chay → bao).
4. Chạy thử 5 tệp với fold 5, đo RTF / bộ nhớ.
5. Viết card / signs / tests, chép OOF vào gói.

## 4. Chạy thử fold 5 (1 tệp) — CHẠY ĐƯỢC TRỌN CHUỖI
Tệp `v6nat_ghep_thay_0000` (vi, 6,3 s, fold 3). Mốc ghép thật: 2,342 s / 4,898 s, tức khung ≈ 117 / 245. ctx = fuse1 OOF + lang; hs[0] tự tính từ wav; CPU 4 luồng.
- Ra đúng hình dạng T = 316 cho cả hai cột, không NaN.
  - ghép: đỉnh (118, 1,000), (243, 1,000);
  - xoá: (245, 0,96).
- OOF fold 3 để tham khảo: ghép (93, 0,999), (116, 1,0), (243, 1,0); xoá (244, 0,74).
- **Đây KHÔNG phải số kiểm khớp**: bản fold 5 dùng mô hình khác (học toàn bộ dữ liệu, có cả tệp này), nên số không so được với OOF.
- Thời gian 3 phút 33 giây, phần lớn là nạp mô hình (2,2 GB từ NAS) và nạp OOF fuse1 / manifest. Bộ nhớ đỉnh 5,3 GB (RSS, tính cả nạp kho). **Chưa phải** số RTF / bộ nhớ chính thức để ghi vào card.

## 5. Kết quả tự kiểm của `verify_folds` (đến lúc dừng)
Mô hình verify fold k học lại, chấm lại OOF, cho kết quả **trùng bit** với `oof/vft4vh.pkl`:
- fold 0: 3 725 tệp, max|Δ| 0 / 0;
- fold 1: 1 192 tệp, max|Δ| 0 / 0.

Các fold còn lại và vft4vq vẫn đang chạy. Kết quả sẽ ghi ở `experts/P4/cache/n1115_dong_goi/verify_folds_{ft4vh,ft4vq}.log`.
