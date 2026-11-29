# BAO ft_ben — LoRA w2v-BERT 2.0 BỀN với điều kiện thực tế (cột xoá → cột ghép)

Agent `ft_ben`, 16/11 tối. Mã: `experts/P4/n1116/ft_ben/ft_ben.py`. Cache: `experts/P4/cache/n1116_ft_ben/` (≤ 60 GB). Hàng đợi: job `9b_*`.
Backbone `facebook/w2v-bert-2.0` (MIT, 580 M), công thức LoRA của `ssl_ft` giữ nguyên (r 16, α 32, tầng 13–18, đầu `ssl_lon.dau` trên {12, 14, 16, 18}, 2 epoch, bs 32, lr 3e-4, 1 seed).

## 0. Thiết kế (chọn trước khi chạy)

**Tăng cường SAU khi sửa, 1 biến thể cố định / hàng** (seed = chỉ số hàng), áp lên cửa sổ rộng [s0 − 1 s, s0 + 3,015 s + 0,25 s] rồi cắt lại đúng đoạn 3,015 s của `ssl_ft` (cùng s0 / tâm ⇒ bản tăng cường thẳng hàng bản sạch). Thứ tự vật lý: phòng → ồn → thiết bị / kênh.
- vang p 0,5: RIR `cache/rir_bank_day.npz` (2 000 RIR mô phỏng, RT60 0,15–1,2 s, LOẠI phòng 6×5×3 m của bộ chấm), giữ RMS;
- ồn p 0,4: MUSAN noise (60 tệp free-sound), SNR U(5, 25) dB;
- kênh p 0,6: WebRTC NS / AGC p 0,3, HPF 80–200 Hz p 0,2, rồi **1–3 chặng codec** ngẫu nhiên (Opus VoIP 12/16/24, Opus 24/32/48, AMR-WB 12,65/15,85/23,85, AAC 24–128, MP3 32–128; `v6/phone/channels.codec`, ffmpeg tĩnh 7.0.2), mất gói 1–5 % p 0,15 sau chặng 1;
- không trúng gì thì ép 1 trong 3. Kiểm thẳng hàng (300 hàng smoke, bỏ hàng có vang): lệch trễ 0 / ±1–3 mẫu.
- Lưu ý trung thực: bộ chấm «kênh» `p4_dieukien_kenh` sinh bằng CÙNG `v6/phone/channels` (các kịch bản `app_*` cố định); học dùng chuỗi ngẫu nhiên khác cấu hình nhưng cùng bộ mã ⇒ lát kênh có thể lạc quan. Kiểm thật là bộ thử thực tế (`thuc_te`).

**Vì sao cache chứ không on-the-fly**: chạy đủ 24 tầng mỗi bước ≈ 6 h GPU / 5 fold; cache hs[12] của 1 biến thể tăng cường (17,9 GB, ~40 phút GPU) + tái dùng hs[12] SẠCH của `ssl_ft` (chỉ đọc) ⇒ học nhanh như `ssl_ft`. Mỗi bước, mỗi hàng lấy bản sạch hay tăng cường với p 0,5 (cùng số bước như `ssl_ft`). Âm thanh tăng cường dựng trước bằng job CPU (4 tiến trình).

**Âm cứng tệp dài / hội thoại** (hàng mới, `moi.pkl`): chấm dày bằng LoRA `ssl_ft` (mô hình fold của chính tệp) trên tệp THẬT: `amilong` (bỏ 30 tệp tập khoá; tệp có sửa thì che ±1 s quanh sửa), `p4_cao_vi_dai`, `p4_cao_vi_hoithoai{,_dz,_ngoaile}`, `p4_cao_en_dai_d5` (chỉ tệp nguyên bản), `p4_hn_vi`. Lấy ≤ 1 + dài/30 s (tối đa 12) đỉnh cao nhất / tệp, cách nhau ≥ 0,5 s, cách mọi mốc / đoạn sửa ≥ 1 s. Thêm DƯƠNG = mốc xoá (và mốc ghép, cho cột B) của các tệp dài có sửa trong cùng các bộ. Fold = `person_fold(meta)`. Hàng mới lặp ×2 khi học. `p4_cao_en_dai` (350 h) không dùng (chấm dày quá đắt). `p4_dd_*` chưa có khi dựng.
- Ghi chú: `p4_hn_vi` gộp từ 7 bộ `p4_that_ngoai_*` vi (CONTEXT #280: các bộ đó đã không còn sạch để đo vu oan ngoài) — dùng theo đúng giao việc.

**Cột ghép (B)**: cùng mã `--cot ghep`: bảng (a)+(b) của `ssl_ghep` (tam.pkl, chỉ đọc) + âm ngẫu nhiên (b, y 0) của bảng xoá (= nhóm (r) của `ssl_ghep`, tái dùng đặc trưng sạch + tăng cường) + hàng mới (y_ghep). Âm cứng tệp dài của B lấy từ đỉnh LoRA XOÁ (chưa có LoRA ghép để đào) — chỗ yếu.

## 1. Cổng — đặt TRƯỚC khi xem số (ghi 16/11 tối, trước job GPU đầu tiên)

Đối chứng = LoRA `ssl_ft` (cùng giao thức, cùng hàng, cùng τ). Mọi số OOF 5 fold theo người, 1 seed.

**Cột xoá (A), bản `BA` (tăng cường + hàng mới):**
- **(i) sạch**: AUC (a) vi trên bản SẠCH ≥ 0,926 (ssl_ft 0,936 − 0,01).
- **(ii) bền** — tỉ lệ bắt mốc xoá ở τ mức tệp (τ = phân vị 0,995 «higher» max tệp thật gốc nat của chính mô hình, vi bỏ VSS; cửa sổ ±0,5 s), vi + en gộp:
  - G-vang: bắt gộp vang03/06/10 ≥ max(1,5 × ssl_ft, ssl_ft + 0,05);
  - G-kênh: bắt gộp `p4_dieukien_kenh` (loại xoá*) ≥ ssl_ft + 0,05 và vu oan (tệp nguyên bản qua kênh có max ≥ τ) ≤ ssl_ft + 0,01;
  - G-dài: bắt `p4_tepdai_dev_{vi,en}` (xoá) ≥ ssl_ft + 0,05 và vu oan tệp dài nguyên bản ≤ ssl_ft + 0,02;
  - **(ii) QUA nếu G-vang và ít nhất 1 trong G-kênh / G-dài, và không lát nào (nat, vang*, kênh, dài; vi / en) tụt bắt > 0,02.**
- **(iii) thước cuối** (chỉ khi (i) và (ii) qua): công thức FTBE (vi z-TB a2z, x1x, x1g, ft; en z(ft)) với ft = BA → `ghep_thu` 3 seed + `tc.py --thuoc cuoi`; CỔNG NHẬN MỚI so TR3: 7a vi giảm ≤ 0,005, 7b không giảm > 0,01, vu oan ≤ +1; so thêm FTBE (ssl_ft). Mục tiêu báo riêng: 7b en ≥ 0,65 (FTBE 0,6267). Bộ thử thực tế: harness `thuc_te` khi hỗ trợ thành viên LoRA.

**Cột ghép (B)**: (i) AUC (a) vi (tập `thanh_vien.gop`: bỏ VSS, p nền > 2e-4) ≥ probe đóng băng `ssl_ghep` 0,926 + 0,01; (ii) như A nhưng trên mốc ghép (cột 0); (iii) công thức W2G (thành viên w2b → LoRA B) thước cuối: 10g vi TB ≥ +0,02 so TR3, 7a vi ≥ 0,80 cả 3 seed, vg ≤ +1.

## 2. Nhật ký / trạng thái

(cập nhật dưới đây sau mỗi bước)

### 2.1 Smoke (16/11 20:05, job `9b_01_smoke`, rc 0)
- Chấm dày LoRA `ssl_ft` trên 3 tệp dài en: VRAM allocated / reserved 1 107 / 1 284 MiB, RTF 0,023 → khai `# GPU: 2000`.
- Tăng cường 300 hàng (2 tiến trình): 38 s (≈ 8 hàng/s); tỉ lệ thao tác: vang 0,51, ồn 0,44, AAC 0,32, MP3 0,31, Opus 0,30, WebRTC 0,20, AMR-WB 0,17, HPF 0,12, mất gói 0,10. Thẳng hàng: lệch 0 (112), −1 (30), ±2–3 (6) mẫu.
- Cache hs[12] từ âm đoạn: 300 hàng / 10 s (≈ 30 hàng/s → 58 k hàng ≈ 32 phút), VRAM 1 107 / 1 124 MiB.

### 2.2 Chuỗi job (cập nhật liên tục)
| job | loại | việc | trạng thái |
|---|---|---|---|
| `9b_02_tang_xoa` | CPU (4 tiến trình) | âm tăng cường 58 328 hàng → `au_xoa.npy` (5,6 GB) | chạy từ 20:05 |
| `9b_03_day0` | GPU 2 000 | chấm dày `ssl_ft` trên bộ đào (amilong, cao_vi_dai, cao_vi_hoithoai×3, cao_en_dai_d5 — chỉ tệp nguyên bản; hn_vi) + `dk_kenh:x` + `td_vi:x` / `td_en:x` | chạy từ 20:06 |
| (sau) `9b_04_dao_tang` | CPU | `dao` → `moi.pkl`; `tang --bang moi` | chưa nộp |
| (sau) `9b_05_cache` | GPU | `cache` au_xoa, cl_moi, au_moi; `oof --mo ssl_ft` (đối chứng trên bản tăng cường); smoke `hoc` 20 bước | chưa nộp |
| (sau) `9b_06_hoc` | GPU | `hoc --cot xoa --tag ba` 5 fold | chưa nộp |
| (sau) `9b_07_day` | GPU | `day --mo ba --bo nat,dk_vang,dk_kenh:x,td_vi:x,td_en:x` | chưa nộp |
| (sau) `9b_08_bao` | CPU | `bao --cot xoa --mo ssl_ft,ba` (cổng i, ii) | chưa nộp |

### 2.3 Mốc «trước» = LoRA `ssl_ft`, bắt ở τ mức tệp (cột xoá, `ft_ben.lat('ssl_ft', 1)`, CPU 16/11 20:25)
| lát | vi | en |
|---|---|---|
| τ (logit) | 3,047 | 2,387 |
| nat gốc | 0,188 (904 mốc) | 0,355 (594) |
| vang03 / 06 / 10 (× mức gốc) | 0,033 / 0,017 / 0,000 (× 0,19 / 0,10 / 0,00; gốc 0,175, n 120) | 0,134 / 0,050 / 0,008 (× 0,38 / 0,14 / 0,02; gốc 0,353, n 119) |
| tệp dài dev: bắt / vu oan nguyên bản | 0,140 (50) / 0,096 (52) | 0,263 (19) / 0,000 (19) |
| vang TRƯỚC khi sửa (`p4_vangtruoc`): bắt / vu oan | 0,000 (12) / 0,000 (20) | 0,143 (42) / 0,014 (70) |
| kênh (`dk_kenh:x`) | chờ `thuc_te` (`day_ft_p4_dieukien_kenh.pkl`) hoặc `9b_03` | |

- Chấm dày `ssl_ft` của agent `thuc_te` (`cache/n1116_thuc_te/ft/day_ft_*.pkl`) TRÙNG bit với của tôi (kiểm 3 tệp, max|Δ| 0,0) ⇒ tôi symlink thay vì chấm lại: `day_ssl_ft_{td_vi_x,td_en_x,dk_kenh_x,vangtruoc_x}.pkl` → tệp của `thuc_te` (`9b_03` sẽ tự bỏ qua bộ nào đã có).
- `9b_03` chậm hơn smoke: amilong RTF 0,084 (tệp dài + CPU chung tải ~26) ⇒ ước ~2–3 h; `9b_02` ≈ 6 hàng/s ⇒ ~2,7 h.

### 2.4 BÀN GIAO (16/11 ~20:30) — agent dừng giữa chừng, CHƯA có số của bản mới
Các job đã nộp sẵn, xích `# DEP`, sẽ tự chạy nối tiếp (không cần làm gì cho tới `9b_08`):
`9b_02_tang_xoa` (CPU, đang chạy) ∥ `9b_03_day0` (GPU, đang chạy) → `9b_04_dao_tang` (CPU) → `9b_05_cache` (GPU 2 600: cache au_xoa / cl_moi / au_moi + `oof --mo ssl_ft` + smoke `hoc` 20 bước) → `9b_06_hoc` (GPU 2 600, 5 fold, tag `ba`) → `9b_07_day` (GPU 2 000) → `9b_08_bao` (CPU → `experts/P4/dem/N1116_FT_BEN_A.md`). Song song: `9b_11_tang_ghep` (CPU, sau `9b_02`).
- Trước khi `9b_06` phát: đọc log `9b_05` dòng smoke `hoc` (VRAM reserved); nếu > 2 300 MiB thì sửa `# GPU:` của `9b_06` = reserved + 400 + ≥ 300.
- Đọc `N1116_FT_BEN_A.md`, chấm cổng (i)(ii) ở §1. Nếu qua → bước (iii) (CPU, mẫu `9f_20_tc.job`):
  `FB_TAG=ba .venv/bin/python -X utf8 -B -W ignore experts/P4/n1116/ft_ben/h6fb.py --vi a2z,x1x,x1g,ft --en --enm ft --ra h6fbbe` (và `--them ft --en --enm ft --ra h6fba`), rồi `ghep_thu --name p4_fbbe_<s>_ns005 --col ghep=experts/P4/oof/h32tr3_<s>.pkl:0 --col xoa=experts/P4/oof/h6fbbe_<s>.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025` cho s ∈ {vft4v, vft4vs1, vft4vs2}, rồi `tc.py --arms TR3=gt_p4_tr3_{s}_ns005 FTBE=gt_p4_ftbe_{s}_ns005 FTA=gt_p4_fta_{s}_ns005 FBBE=gt_p4_fbbe_{s}_ns005 FBA=gt_p4_fba_{s}_ns005 --thuoc cuoi --md experts/P4/dem/N1116_FT_BEN_TC.md`.
- Bộ thử thực tế: harness `thuc_te/ft.py` chấm thành viên FTBE từ thư mục `m_f{k}.pt` (symlink tới `ssl_ft`) — muốn chấm bản `ba` chỉ cần thư mục symlink `m_f{k}.pt → cache/n1116_ft_ben/m_ba_f{k}.pt` (xin agent `thuc_te` tham số hoá `FD`, không sửa mã của họ).
- Cột ghép (B) — mã sẵn, CHƯA nộp job GPU: sau `9b_11`: `cache --src cl_ghep` + `cache --src au_ghep` (GPU ~35 phút) → `hoc --cot ghep --tag bg` → `day --mo bg --bo nat,dk_vang:g,dk_kenh:g,td_vi:g,td_en:g,vangtruoc:g` → `bao --cot ghep --mo bg` (lưu `oof_ft_bg.npy`; ghi chú: bảng (a) AUC cột ghép trong `bao` CHƯA lọc p nền > 2e-4 — cổng (i) B phải đo bằng `sg_fb.py bao --tag bg`) → thước cuối `sg_fb.py day --tag bg --ra fbg` rồi `ghep_thu` (cột ghép = `oof/fbg_<s>.pkl:0`, cột xoá `h6i8f_<s>:1`) + `tc.py` so TR3 / W2G.
- Mã: `experts/P4/n1116/ft_ben/{ft_ben.py, h6fb.py (bản sao h6ft.py, đọc oof_ft_<FB_TAG>.npy), sg_fb.py (bản sao ssl_ghep.py, đọc oof_ft_<tag>.npy, bí danh nền <s>h_fbg)}`.
- Đĩa dự kiến: au_xoa 5,6 + f12_au_xoa 17,9 + hàng mới ~6 + cột ghép (âm 6,1 + f12 19,4) ≈ 55 GB (trần 60).
