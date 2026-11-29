# `p4_ghep_xoa_v1` — kênh GHÉP lời thật và XOÁ lời của lane P4 (29/11/2026)

Gói này nộp **điểm OOF** của hai kênh P4 (hợp đồng H3, `lanes/CHUNG.md` §4) để P0 ghép thử bằng `ghep_thu`, cùng **bộ chọn mép A1R** dùng khi giải mã. **Chưa có `score.py` chạy trên wav mới** — xem §4.

## 1. Tệp

| Tệp | Trong git? | Nội dung |
|---|---|---|
| `build.py` | có | dựng / kiểm OOF từ OOF thành phần; chép A1R; bảng chỉ tiêu |
| `tests/test_build.py` | có | test hàm thuần (không cần mô hình) |
| `card.json` | có | thẻ gói |
| `ghep_thu_p4_ghep_xoa_v1.md` | có | kết quả `v6.product.ghep_thu` trên OOF của gói (điểm vận hành mặc định §3.1) |
| `so_chi_tieu.md` | có | chỉ tiêu theo `req_check` ở thước cuối, kèm bootstrap |
| `oof_p4_ghep_xoa_v1.pkl` | KHÔNG (gói dữ liệu) | OOF nền `vft4v` (nộp chính): `{id: (T, 2) float16}`, cột 0 = ghép, cột 1 = xoá; 9 010 id = mọi tệp natvi / naten gốc |
| `oof_p4_ghep_xoa_v1_vft4vs{1,2}.pkl` | KHÔNG | cùng công thức trên 2 nền còn lại (đo độ ổn định) |
| `weights/a1r_<nen>.pkl` | KHÔNG | bộ chọn mép A1R (HGB): `models["khong_ft"]["oof"][k]` cho OOF, `["full"]` cho bản nộp |

Cột của lane được cắm vào nền P0 bằng:
```
python -m v6.product.ghep_thu --name p4_ghep_xoa_v1 --col ghep=experts/P4/p4_ghep_xoa_v1/oof_p4_ghep_xoa_v1.pkl:0 \
       --col xoa=experts/P4/p4_ghep_xoa_v1/oof_p4_ghep_xoa_v1.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025
```

## 2. Thành phần

**Cột 0 — ghép lời thật** = cột 0 của `experts/P4/oof/fbge3_<nen>.pkl`:
1. nền P0 `vft4v` (fuse1 với đầu FT-4v, LoRA r16 trên XLS-R) + verify_v1 (HGB 44 đặc trưng hai phía);
2. gộp muộn tại đỉnh (cổng p ≥ 0,1): tiếng Việt = Zipformer TR (3 seed, có mẫu âm «tiếng đột ngột» TR) + whisper A1; tiếng Anh = W (whisper);
3. LoRA w2v-BERT 2.0 `bg` (r16 tầng 13–18, học có tăng cường vang / ồn / codec) cộng vào tại đỉnh, cả vi và en.

**Cột 1 — xoá lời** = cột 1 của `experts/P4/oof/h6w6b2m3_<nen>.pkl`:
1. H6 = z-trung bình a2z (XLS-R a1 + Zipformer), x1x, x1g (đầu xoá theo tầng);
2. cộng TB logit 3 seed LoRA w2v-BERT 2.0 đoạn 6 s `_w6b2` (âm khó B2: bản «rút lặng» lành tính + hội thoại en ngoài miền).

**Giải mã** (thước cuối của P0: phân vị `higher`, tách dòng xoá): A2X = `decode_file` + A1 (chọn mép dòng ghép trong ~24 đề cử bằng HGB dự đoán IoU) + kênh cặp đỉnh dài (`experts/P4/n1111/q02_req10_en/wx.py giai_ma("A2X")`). **A1R** = A1 học lại trên chính bound của gói (thay mô hình A1 học 10/11 trên cột cũ). Đặt `experts.P4.n1111.m05_req10.kenh_cap_dai.ZA1_PKL` = `weights/a1r_<nen>.pkl` trước `giai_ma`.

Mã dựng từng thành phần: xem `experts/P4/dem/UNG_VIEN_2211.md` §2 (cột 0 / cột 1) và `experts/P4/dem/UNG_VIEN_2711.md` (A1R). Các bản này đã kiểm dựng lại khớp bit (`experts/P4/dem/N1120_KIEM_TAI_LAP.md`).

## 3. Kiểm đã chạy (29/11)

- `tests/test_build.py`: đạt.
- `build.py kiem`: 3 nền, mỗi nền đủ 9 010 / 9 010 id natvi / naten gốc, mảng (T, 2) float16 trong [0, 1] — đạt.
- OOF gói khớp tuyệt đối cột nguồn (max |Δ| = 0); bound `ghep_thu` dựng từ OOF gói trùng bit với bound đã đo (`gt_p4_w6b2m3_nomep_vft4v_ns005`).

## 4. Chưa có / giới hạn

- **`score.py` (wav → điểm) chưa viết**: hai thành viên LoRA (`_w6b2` × 3 seed, `bg`) chỉ có bản theo fold; bản học toàn bộ dữ liệu cần GPU, đang hoãn (cả hai GPU bận). TR3, H6, FT-4v, verify, FT-2 và A1R đã có bản toàn bộ dữ liệu.
- **Không có MEPD** (đầu dò «mép kia» của ứng viên trước): mô hình chưa từng lưu trọng số. Bỏ MEPD làm Req 11 hệ thống vi từ 0,815 xuống 0,789 (người dùng chấp nhận 29/11).
- RTF / bộ nhớ: chưa đo (cần `score.py`).
- Số đo trên clip ngắn natvi / naten; tệp dài, kênh ứng dụng, hội thoại kém hơn (báo cáo `lanes/P4/BAO_CAO_2911.md` §4).
