# BAO thuc_te — chạy lại bộ thử thực tế (MOPHONG / TEP_DAI) cho TR3, FTBE (+ FBBE) — 16/11

Agent `thuc_te`. Mã: `experts/P4/n1116/thuc_te/{tt.py, ft.py, bao.py}`. Cache: `experts/P4/cache/n1116_thuc_te/`. Job: `9t_*`.

**TRẠNG THÁI (cập nhật 16/11 ~21:00): ĐANG CHẠY, chưa có số TR3 / FTBE trên bộ ngoài.** Chuỗi job xích bằng `# DEP` tự chạy hết và tự ghi bảng; người tiếp chỉ cần đọc các tệp bảng ở §4.

## 1. Cách đo (cùng thước MOPHONG cũ)

- Ngưỡng (lang, fold) = phân vị 1 − 0,5 % của max điểm tệp THẬT natvi / naten gốc cùng ngôn ngữ, fold khác, tính trên **OOF natvi của chính bản** (`do_dieu_kien.nguong`, giống `cham_bo_moi.bang_mophong`). Chấm tệp = `decode_file` + `edit_detected` (`do_dieu_kien.cham_tep`); vu oan = tệp thật có dòng 03.
- Kiểm thước: `bao.py --ban vft4v` tái lập ĐÚNG từng ô của các bảng cũ (`MOPHONG_vft4v_p4_tepdai_dev_{vi,en}`, `_vangtruoc`, `_that_ngoai_icsi`, `DIEU_KIEN_vft4v_p4_dieukien_kenh`).
- Hệ số ×: tỉ lệ bắt / tỉ lệ bắt trên natvi / naten gốc OOF cùng bản, cùng ngôn ngữ, cùng thao tác (chỉ tệp có thao tác 03). Với `p4_dieukien_kenh`: / mức gốc cùng tệp nguồn (như T4.5).
- OOF natvi dùng làm ngưỡng: TR3 = (`h32tr3_vft4v`[:,0], `h6i8f_vft4v`[:,1]); FTBE = (`h32tr3_vft4v`[:,0], `h6ftbe_vft4v`[:,1]); FBBE = (`h32tr3_vft4v`[:,0], `h6fbbe_vft4v`[:,1]).

## 2. Chấm tệp ngoài natvi (chế độ sản phẩm, mô hình fold k = person_fold của tệp)

Tệp ngoài không có bảng ứng viên OOF nên chấm từ wav bằng hàm của gói `experts/P4/h6i8_v1/score.py` (chỉ import, không sửa):
hs[0] int8 → FT-4v fp32 (ghép) / int8 (xoá) → fuse1' (FT-2 **fp** lấy từ `oof/ft_ft2_f{k}_<bo>.pkl`) → verify fold k (`cache/n1115_dong_goi/verify_vft4v{h,q}_folds.pkl`) → gộp muộn tại đỉnh: ghép vi = zipwh với **Zipformer TR** `n1115_tr_zip/zc/m_s{0,1,2}_f{k}.pt` + hằng số TR3 (tính lại, `cache/n1116_thuc_te/hs_tr3.json`); ghép en = W; xoá vi = H6; xoá en = X0. z = `xlsr_frames` như OOF verify. **Chỉ seed 0 (vft4v).**

Kiểm khớp (đặt trước khi chạy bộ ngoài):
- Hằng số G6 TR3 phát lại từ bảng OOF: trùng `h32tr3_vft4v[:,0]` trên 5 200 tệp vi, max|Δ| = 0.
- `tt.py kiem --fold 1 --n 8` (8 tệp natvi fold 1, nửa thật nửa sửa, vi + en): nền ghép / nền xoá max|Δ| = 0,000 với `vft4vh` / `vft4vq`, max cột cuối TR3 trùng OOF ở cả 8 tệp.
- **Hai lỗi tìm ra trong lúc kiểm (quan trọng cho đóng gói):**
  1. **Int8 động (fbgemm) đổi kết quả theo số luồng torch.** Đầu FT-4v int8 chấm 4 luồng lệch OOF (chấm 1 luồng) tới 0,61 ở cột ghép, 0,27 ở cột xoá (`v6nat_ghep_chen_0254`); 1 luồng lệch 2e-4. `h6i8_v1/score.py` mặc định `--threads 4` → gói hiện tại KHÔNG tái lập OOF int8. `tt.py` ép 1 luồng (assert).
  2. **FT-2 int8 tự tính ≠ FT-2 fp của OOF** (lệch tới 0,58 ở `v6nat_nguyen_ban_0473`), làm fuse1' lệch 0,06–0,08. Ghép fuse1 fp (OOF P0) với FT-2 int8 là sai cặp; dùng FT-2 fp `ft_ft2_f{k}_<bo>` có sẵn cho mọi bộ ngoài, TRỪ `p4_dieukien_kenh` (không có) → bộ này dùng FT-2 int8, và tệp gốc natvi của nó được chấm lại cùng chế độ (`--goc`) để hệ số × so cùng điều kiện.
- FTBE: thành viên ft = chấm DÀY w2v-BERT LoRA (`ssl_ft.day`, đầu fold k) lấy tại khung đỉnh; hằng số z (`cache/n1116_thuc_te/hs_ft.json`) tính trên bảng `n1113_h6i8` như `h6ft.py`, kiểm `zs` trùng `X0.z_theo_fold` (max|Δz| 1,8e-15). Lệch định nghĩa còn lại: OOF natvi lấy điểm ft trên cửa sổ tâm ngẫu nhiên 1–2 s của bảng, sản phẩm lấy điểm dày tại khung đỉnh.

Chi phí: CPU 1 luồng, RTF ≈ 1,5 ổn định (tệp 110 s: hs[0] 36 s, FT-4v fp 65 s, FT-4v int8 32 s, verify 7 s, thành viên ghép vi 24 s, H6 1 s) + nạp mô hình ≈ 50 s / fold; RAM ≈ 5–6 GB / tiến trình. Tổng ≈ 30 h âm (dieukien_kenh 13 h) → 5 tiến trình ≈ 9–13 h. Chấm dày ft: GPU, VRAM đỉnh 1 116 MiB (reserved 1 520), RTF 0,02–0,03.

## 3. Job (hàng đợi `experts/P4/dem/hang/`)

| job | việc | DEP | ra |
|---|---|---|---|
| `9t_01_ft_day` (GPU 2 300) | chấm dày ft mọi bộ | — | `cache/n1116_thuc_te/ft/day_ft_<bo>.pkl` |
| `9t_10..14_tr3_cham_w{0..4}` (CPU) | TR3 chế độ sản phẩm, phần w/5 mỗi fold; thứ tự: (a) tệp dài → (b)(c)(d) vang / thật ngoài / sửa tay → dieukien_kenh (+ gốc) → (e) catlang / xoakhop / tachkenh | — | `cache/n1116_thuc_te/tr3/<bo>[__goc]_f{k}_s{w}of5.pkl` |
| `9t_15_bao_a` | bảng (a) | 5 worker qua tepdai_en fold 4 + 9t_01 | `experts/P4/dem/N1116_THUC_TE_a.md` |
| `9t_16_bao_bcd` | bảng (b)(c)(d) | 5 worker qua suatay_mophong fold 4 + 9t_01 | `experts/P4/dem/N1116_THUC_TE_bcd.md` |
| `9t_20_bao` | bảng CUỐI mọi bộ × vft4v / TR3 / FTBE | 5 worker xong tachkenh + 9t_01 | `experts/P4/dem/N1116_THUC_TE.md` |
| `9t_02_fb_day` (GPU 2 300) | FBBE: chấm dày LoRA bền `ba` + hằng số | `n1116_ft_ben/m_ba_f{0..4}.pt`, `oof_ft_ba.npy`, 9t_01 | `ft/day_ft_ba_<bo>.pkl`, `hs_ft_ba.json` |
| `9t_21_bao_fbbe` | bảng FBBE | 9t_20, 9t_02, `oof/h6fbbe_vft4v.pkl` | `experts/P4/dem/N1116_THUC_TE_FBBE.md` |

Lệnh tay tương đương (từ KHO, env như job):
```
python experts/P4/n1116/thuc_te/tt.py hs                                  # hằng số G6 TR3 + phát lại
python experts/P4/n1116/thuc_te/tt.py kiem --fold 1 --n 8                 # kiểm khớp natvi (1 luồng)
python experts/P4/n1116/thuc_te/tt.py cham --bo B1,B2,p4_dieukien_kenh:goc --fold k --shard w --nshard 5
python experts/P4/n1116/thuc_te/ft.py day --bo <bo...>                    # GPU
python experts/P4/n1116/thuc_te/ft.py hs
python experts/P4/n1116/thuc_te/bao.py --bo <bo...> [--ban vft4v TR3 FTBE] --md <md>
# bản ft khác (FBBE = ft_ben 'ba'):
FT_CD=$PWD/experts/P4/cache/n1116_ft_ben FT_TAG=_ba python experts/P4/n1116/thuc_te/ft.py hs
FT_CD=$PWD/experts/P4/cache/n1116_ft_ben FT_TAG=_ba python experts/P4/n1116/thuc_te/ft.py day --bo <bo...>
FT_CD=$PWD/experts/P4/cache/n1116_ft_ben FT_TAG=_ba FT_NAT=h6fbbe_vft4v python experts/P4/n1116/thuc_te/bao.py --ban FBBE --bo <bo...> --md <md>
```

## 4. Kết quả

(chưa có — xem các tệp bảng ở §3 khi job xong)

## 5. Không chạy / hạn chế

- **Seed vft4vs1 / vft4vs2: không chạy.** Mô hình verify fold k của vft4vs1h / q, vft4vs2h / q không được lưu (`cham_bo_moi` học trong RAM); phải học lại như `n1115/dong_goi/verify_folds.py` + hằng số theo seed. Chỉ seed 0.
- **W2BE: không chạy.** Đầu probe `w2vbert` (thành viên của W2BE natvi, `oof_w2vbert.npy`) không lưu trọng số (chỉ có `m_w2vbert_m_f*` / `_hn`), và `ssl_lon.day` đưa cả tệp vào w2v-BERT một lần (tệp dài 10 phút → attention toàn tệp). Theo điều phối: FTBE thay W2BE.
- **Vu oan TR3 trên 7 bộ `p4_that_ngoai_*` tiếng Việt KHÔNG ngoài mẫu:** Zipformer TR học 2 500 cửa sổ âm cắt từ `p4_hn_vi` = đúng 1 002 tệp của vlsp / vlsp2 / fosd / fosd2 / yodas2 / cvvi / datahive (kiểm id: 150 / 150 / 150 / 150 / 135 / 150 / 117 trùng). Số vu oan vi ở các bộ này lạc quan cho TR3 / FTBE. icsi / cven (en) sạch. LoRA w2v-BERT (ssl_ft) chỉ học natvi / naten.
- Số vft4v cũ của `p4_dieukien_kenh` thật ra là verify vft4v trên fuse1 GỐC (`fu_ft4v_p4_dieukien_kenh.pkl` rỗng → `p6_thay` không thay) — không cùng định nghĩa với vft4v trên natvi.
- `p4_that_ngoai_{cven, cvvi, datahive}`: không có số vft4v cũ (chưa từng chấm vft4v).
