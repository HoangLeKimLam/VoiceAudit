# Sổ đặc trưng `.npy` đã xoá — 20/12/2026 (Long duyệt, «phải đảm bảo 100 % xoá được»)

18 tệp, 108,8 GB, + 4 symlink trong `VA_i8du` trỏ vào chúng. Danh sách từng tệp + bytes: `experts/P4/dem/DA_XOA_NPY_2012.txt`.

## Kiểm trước khi xoá (20/12)

1. **Triển khai / chấm không đọc**: `p4_ghep_xoa_v1/score.py` (fold 5) chỉ nạp `weights/` của gói; `build.py`, `luoi.py`, chuỗi đo `on_dinh` / `chac` / `tt_cur` / LEN / MK1 không đọc tệp nào trong danh sách. Ngoại lệ: phép kiểm khớp MEPD trong `p4_ghep_xoa_v1/tests/kiem_score.py` đọc `n1116_ssl_ghep/f_w2vbert.npy` — phép kiểm này đã không chạy được từ 19/12 (cần weight fold 0-4), muốn chạy phải sinh lại.
2. **Chỉ là đầu vào huấn luyện**: 42 tệp mã đọc chúng đều là bước học / trích (`ft_ben.py`, `ssl_ft.py`, `ssl_ghep.py`, `bg_cuoi.py`, `mep_cuoi.py`, `bg_sach.py`, `ra.py`, các thí nghiệm n1111–n1212).
3. **Sinh lại được, đúng số hàng**: số hàng từng tệp khớp bảng sinh ra nó (`n1116_ssl_lon/tam_hn.pkl` 58 328, `n1116_ssl_ghep/tam.pkl` 31 641, `n1116_ft_ben/moi.pkl` 6 123, `VA_i8du/.../n1116_ssl_ghep/tam.pkl` 31 719, `n1111_m01_nen_vi/ung*.pkl` 26 239); **mọi wav của các bảng còn trên đĩa** (8 986 + 8 987 + 2 301 + 6 258 + 6 250 tệp, thiếu 0). Tăng cường cố định theo hàng (`seed` hàng trong `ft_ben.py`). Đầu vào phụ còn: `cache/rir_bank_day.npz`, `cache/n1116_ssl_ft/cat.npz`, `data/musan_noise`. Model nền `facebook/w2v-bert-2.0` @ `da985ba0…` còn trên HF.
4. Không tệp nào được git theo dõi; không tiến trình nào đang mở.

## Lệnh sinh lại (chạy ở gốc kho, `HF_HOME=../VoiceAudit_dl/.cache/hf`, tải w2v-BERT trước vì job chạy `HF_HUB_OFFLINE=1`)

| tệp | GB | lệnh (job gốc trong `experts/P4/dem/hang/xong/`) | ước |
|---|---:|---|---|
| `n1116_ft_ben/au_xoa.npy` | 5,2 | `ft_ben.py tang --bang xoa --jobs 4` (`9c1_30`) | 90 ph CPU |
| `n1116_ft_ben/{au,cl}_moi.npy` | 1,1 | `ft_ben.py tang --bang moi --jobs 3` (`9c1_31`) | 30 ph |
| `n1116_ft_ben/{au,cl}_ghep.npy` | 5,7 | `ft_ben.py tang --bang ghep --jobs 4` (`9c1_32`) | 60 ph |
| `n1116_ssl_ft/f12.npy` | 16,7 | `ssl_ft.py cache` (`9c1_33`) | 45 ph GPU |
| `n1116_ft_ben/f12_{au_xoa,cl_ghep,au_ghep,cl_moi,au_moi}.npy` | 38,3 | `ft_ben.py cache --src <src>` (`9c1_34`) | 120 ph GPU |
| `n1116_ssl_ghep/f_w2vbert.npy` | 12,3 | `ssl_ghep.py trich` (`92_fp_41_sg_trich`) | 40 ph GPU |
| `VA_i8du/.../n1116_ssl_ghep/f_w2vbert.npy` | 12,3 | như trên, trong cây `VA_i8du` (`90_i8_41_sg_trich`) | 40 ph GPU |
| `VA_i8du/.../n1116_ft_ben/{cl_ghep,f12_cl_ghep}.npy` | 11,9 | `ft_ben.py tang --bang ghep` + `cache --src cl_ghep` trong `VA_i8du` (`90_i8_43_bg_cache`) | 90 ph |
| `n1111_m01_nen_vi/mel.npy` | 0,5 | `n1111/m01_nen_vi/a1.py` (bước trích mel) | < 30 ph CPU |
| `n1111_m01_nen_vi/mel_w{20,40}.npy` | 4,7 | `n1113/f1_rong/a1w.py` (`31_f1_hoc_w40` …) | < 30 ph CPU |

Tổng ≈ 8–9 h tuần tự, 5–6 h chia hai GPU. Các bảng `.pkl`, OOF `.npy`, `cat.npz`, `ung*.pkl` GIỮ.
