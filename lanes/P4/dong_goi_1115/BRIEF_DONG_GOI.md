# Brief đóng gói bản nộp P4 «H6I8_DAYDU» (15/11/2026)

Repo: `/GuestShare_NAS/WorkingSpace/Personal/longvnm/VoiceAudit_longvnm`, gọi tắt là KHO.

Việc: dựng gói chuyên gia `experts/P4/h6i8_v1/`. Gói gồm:
- `score.py`: (wav, ctx) → `{"ghep": (T,), "xoa": (T,)}` float32 ở khung 20 ms, T = (len − 400) // 320 + 1;
- `card.json`;
- `signs.py`, gồm ≥ 2 dấu hiệu có số, chép hoặc chỉnh từ `experts/P4/verify_v1/signs.py`;
- `weights/`;
- `tests/`;
- `oof_h6i8_v1.pkl`, chép từ OOF đã chấm.

Hợp đồng nằm ở `lanes/CHUNG.md` §3–4 và luật P0 ngày 13/11 (`P4_tra_loi_1311.md` §0, tìm bằng `find KHO -name 'P4_tra_loi_1311*'`):
- ctx có `hidden_states[0]` (int8 dequant, từ thân XLS-R chung), `fuse1` (T×6), `lang`, `duration`;
- chạy CPU offline, int8 hoặc fp32;
- Python 3.13 / torch 2.14 (`KHO/.venv`);
- không có trần RTF cho lane; RTF và bộ nhớ chỉ ghi vào card;
- mô hình cuối phải là bản học trên TOÀN BỘ dữ liệu (fold 5 = không giữ fold).

## 1. Bản nộp là gì

Định nghĩa OOF của bản nộp nằm ở `CONTEXT.md` dòng #255–#266 và `experts/P4/dem/N1113_H6I8_DAYDU.md`. Gói chỉ cần **một seed: seed 0**. OOF báo 3 seed là 3 hệ độc lập; nộp seed 0.

**Cột GHÉP** = cột 0 của `experts/P4/oof/h32f3b_vft4v.pkl`. Chuỗi tạo ra nó:
1. **H32:** thân XLS-R int8 chạy từ hs[0], cộng ĐẦU FT-4v fp32 (LoRA r16 trên tầng 0–11 + TCN). Mã: `experts/P4/n1112/h2_int8/h32.py` (trich / gop), `FTHead(int8=False)`. Cách int8 gốc nằm ở `experts/P4/n1111/q06_i8_day/day.py` (trich, gop, day) và `experts/P4/int8_ft4v.py` nếu có. FTHead của P0 ở `KHO/he_thong_p1` hoặc `experts/P4/_sao_luu_truoc_P0_1211/he_thong_p1/v6/product/fthead.py`; bản dùng thật lấy theo import trong h32.py.
2. **fuse1':** `experts/P4/ft3_ghep.py`. Công thức: fuse1' = σ(0,5·logit(FT-4v) + 0,5·logit(TCN)), với logit(TCN) = 2·logit(fuse1) − logit(FT-2). **Cần FT-2 của P0** (đầu FT hệ thống) để tách ra TCN. Tìm cách tính FT-2 trong sản phẩm P0, rồi xem có cần chạy nó trong score.py không, hay ctx đã cho sẵn.
3. **verify_v1** trên p6 = fuse1'. Mô hình toàn bộ dữ liệu: `experts/P4/cuoi/verify_vft4vh.pkl`, sinh bởi `experts/P4/n1113/cuoi/verify_cuoi.py`. Mã chấm: `experts/P4/cham_bo_moi.py`, `experts/P4/arm_verify.py`, `experts/P4/arm_surprise.py`.
4. **day.day** (`experts/P4/n1111/q06_i8_day/day.py`), cổng g = 0,1:
   - cột 0 tiếng Việt = whisper A1 + Zipformer (`experts/P4/n1111/q06_rtf/thanh_vien.py`, gop);
   - cột 0 tiếng Anh = W (whisper, `experts/P4/n1111/q02_req10_en/wx.py`);
   - với H32F3B, bảng ứng viên và điểm thành viên tính lại trên ĐỈNH của nền H32, trung bình 3 seed thành viên (bag3). Mã: `experts/P4/n1113/f3_h32/f3.py`;
   - mô hình thành viên toàn bộ dữ liệu: `experts/P4/cache/n1111_m01_nen_vi/m{,_s1,_s2}_f5.pt` (A1) và `.../a2z/m{,_s1,_s2}_f5.pt` (Zipformer); W xem trong wx.py.

**Cột XOÁ** = cột 1 của `experts/P4/oof/h6i8f_vft4v.pkl`. Chuỗi tạo ra nó:
1. **Nền int8:** thân int8 + ĐẦU FT-4v int8 (`vft4vq`), cùng chuỗi q06_i8_day: trich → gop → fuse1' → verify (học trên int8) → cột 1 qua day (X0).
2. **Tiếng Việt: H6** (`experts/P4/n1113/h6_i8/h6i8.py` + `day_du.py`): z trung bình của a2z (thành viên X0 muộn), X1 đầu xoá và X1 đầu ghép, λ = 1,0, áp tại đỉnh cột 1 của nền int8. Các z chuẩn hoá theo fold bằng `X0.z_theo_fold`, dùng ứng viên tệp thật vi không VSS của fold khác.
3. **Tiếng Anh:** X0 int8 (`day.day`, cột 1).
4. Mô hình X1 toàn bộ dữ liệu: `experts/P4/cache/n1111_q03_xoa_tvien/x1/m_f5.pt`.

**CHƯA CÓ, phải tạo:**
- (a) verify học toàn bộ dữ liệu cho nền int8 (`vft4vq`): chạy `verify_cuoi.py --p6-tron <tag int8> --ra vft4vq`. Tìm đúng tên p6 int8, tức `fu_ft4vq` hoặc tương tự;
- (b) mọi hằng số chuẩn hoá z (trung vị, p99) của các bước gộp muộn, tính trên TOÀN BỘ dữ liệu, thay cho cách tính theo fold khác. Áp cho A1 / Zipformer / W cột ghép, X0 / X1 cột xoá, H6;
- (c) cách tính TCN / FT-2 trong score.py, nếu ctx không có sẵn.

## 2. Các bước và cổng

1. **Kiểm kê.** Viết `lanes/P4/dong_goi_1115/KIEM_KE.md`: bảng từng tầng → mã OOF → tệp trọng số toàn bộ dữ liệu (có / thiếu) → hằng số cần tính. Đọc mã thật, không đoán.
2. **Tạo phần thiếu** (a)–(c). Việc nặng chạy qua hàng đợi `experts/P4/dem/hang/cho/*.job`; xem mẫu ở `hang/xong/40_cuoi_verify.job`, đầu tệp có `# ETA`, `# GPU: MiB`, `# DEP`. GPU ưu tiên cuda0, không đủ mới dùng cuda1. Hàng đợi v4l đang chạy.
3. **Viết `score.py` có cờ `--fold k`:** nạp mô hình fold k thay vì fold 5, để kiểm khớp với OOF. Tách từng tầng thành hàm có thể kiểm riêng.
4. **Kiểm khớp (cổng bắt buộc):**
   - chạy `score.py --fold k` trên ≥ 40 tệp natvi + ≥ 40 tệp naten (rải 5 fold, có tệp sửa và tệp thật; lấy id từ `C.items_nat()`, `experts/P4/common.py`), ctx dựng từ kho: hs[0] int8 và fuse1 như lúc chấm OOF;
   - so từng cột với `oof/h32f3b_vft4v.pkl[:, 0]` và `oof/h6i8f_vft4v.pkl[:, 1]`;
   - báo: max |Δp| trên khung, |Δ| tại các đỉnh > 0,1, và vị trí đỉnh có khớp không. Mục tiêu: đỉnh khớp, |Δp| tại đỉnh ≤ 0,02 (sai số int8 / fp nhỏ chấp nhận được, nhưng phải giải thích). Không khớp thì dò từng tầng;
   - kiểm thêm một tầng giữa: đầu ra fuse1' và verify so với `oof/fu_*.pkl` / `oof/vft4vh.pkl`.
5. **Bản toàn bộ dữ liệu:** `score.py` mặc định dùng fold 5 và hằng số toàn bộ dữ liệu. Chạy thử 5 tệp, kiểm hình dạng và giá trị hợp lý.
6. **Đo RTF và bộ nhớ đỉnh** trên CPU: 1 tệp 300 s (lấy từ `data/scrape/cao_vi_dai` hoặc ghép tệp natvi) và 1 tệp 10 s; ghi vào card.
7. **`card.json`:**
   - kênh, ngôn ngữ, dữ liệu học, fold, seed;
   - số đo ở ngân sách theo thước cuối (lấy từ `N1113_H6I8_DAYDU.md`: 7a / 7b / 10g / 10x / vu oan vi + en, 3 seed);
   - RTF, bộ nhớ, giấy phép mô hình nền (XLS-R, whisper-small, Zipformer-vi);
   - danh sách tệp trọng số kèm sha256.
8. **`tests/`:** selftest ngắn (hình dạng, NaN, khớp 1 tệp fold).
9. **Báo cáo** `lanes/P4/dong_goi_1115/BAO_DONG_GOI.md`, bằng tiếng Việt: các bước, số kiểm khớp, RTF, việc còn thiếu.

## 3. Luật cứng

- **Không sửa** mã cũ trong `experts/P4/**` đang được OOF dùng, không sửa `v6/`, mã P0 hay lane khác. Cần thay đổi thì chép sang `experts/P4/h6i8_v1/` hoặc `experts/P4/n1115/dong_goi/`.
- **Không sửa / xoá / ghi đè** tệp OOF, cache, mô hình cũ. Mọi đầu ra mới đặt tên mới.
- **Cấm mở hoặc đọc:**
  - `experts/P4/nghe_vss*`, `experts/P4/bo_nghe_vss.py`;
  - `experts/P4/_quarantine/`, `data_labels/v6/_quarantine/`;
  - `VoiceAudit_dl/gui_nghe_vss/`, `VoiceAudit_dl/p0_mo_sau_khi_nghe/`.
- **Không dùng** bản ghi có `meta.lockbox`. Không chọn gì trên tập chấm / tập khoá.
- **Không** git commit, **không** sửa `CONTEXT.md` (agent chính ghi), **không** spawn agent con, **không** gửi gì cho P0.
- **Tài nguyên:** ≤ 3 tiến trình CPU nặng, mỗi tiến trình `OMP_NUM_THREADS ≤ 4`, `taskset -c 33-39`. GPU chỉ qua hàng đợi, hoặc chạy tay ngắn (< 5 phút) trên cuda0.
- **`pgrep -f` / `pkill -f` khớp nhầm cả shell của chính mình.** Kiểm tiến trình bằng `ps -eo pid,args | grep "[t]en"`.
- **Trung thực:** chỗ nào không khớp OOF thì báo đúng số, không làm tròn thành «khớp».
