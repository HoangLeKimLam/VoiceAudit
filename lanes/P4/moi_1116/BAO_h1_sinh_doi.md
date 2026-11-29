# BAO h1_sinh_doi — cặp sinh đôi cho cột xoá (H1, `lanes/P4/NGHIEN_CUU_1811.md` §2)

Agent P4 / H1, 18/11 tối. Mã: `experts/P4/n1118/h1_sinh_doi/{h1.py, cong.py, xep_hang.sh}`. Cache: `experts/P4/cache/n1118_h1/` (< 1 GB dự kiến: trọng số LoRA 12 MB × 15, ckpt 37 MB × 15, OOF, điểm dày). Job: `9w1_*`.

## 0. Thiết kế (chốt TRƯỚC khi chạy học)

**Giả thuyết.** Gai giả cột xoá trên tệp thật nằm ở chỗ ngắt lặng nông / lời liền mạch, nơi LoRA (z_ft 3,6 so với 1,05 ở mốc ngẫu nhiên) và X1 cùng bắn (`experts/P4/dem/N1118_TEPDAI_PHAN_LOAI.md`). Mô hình học «có chỗ ngắt ⇒ xoá» thay vì «khác với chính chỗ đó khi chưa cắt», vì mọi lần học trước dùng âm KHÔNG ghép cặp.

**Mã** `h1.py` = bản sao `experts/P4/n1116/vong_1118/ssl_ft8.py` (bản sao `ssl_ft.py` có chế độ trực tuyến). Công thức FTBE giữ nguyên hoàn toàn: bảng `tam_hn.pkl` (58 328 tâm: ứng viên (a), mốc xoá + âm ngẫu nhiên (b), âm khó (c)), fold `it["fold"]` theo người, đoạn 3,015 s, tâm U[1, 2] s (cùng rng 0), K 12 đóng băng, LoRA r 16 tầng 13–18, đầu `ssl_lon.dau` {12, 14, 16, 18} ±25 khung, bs 32, 2 epoch, OneCycle, lr 3e-4 / 2e-2 / 1e-3, fp16 + GradScaler, cùng hoán vị lô (rng `1000 f + ep + 100000 seed`), cùng số bước (`len(tr) // 32` mỗi epoch, tính trên hàng GỐC).
- Khác duy nhất về hạ tầng: **chạy trực tuyến** (thân đóng băng chạy mỗi bước) vì `n1116_ssl_ft/f12.npy` (17,9 GB) đã bị xoá và vượt hạn cache 15 GB. Đầu vào giống bản cache tới làm tròn fp16.

**Âm sinh đôi.**
- Mỗi hàng dương (y 1; 3 229 hàng — tất cả đều nằm ở mốc `op = xoa_loi`, kể cả kind `da_hai_cho` / `da_ghep_nen` / `da_ghep_giong` có một sửa xoá; |tc − joint| ≤ 0,11 s) → mốc xoá gần nhất trong `meta.edits`.
- Tệp gốc = host thô `data/natural_v6/{hosts,hosts_en}/<source>/<host_file>.wav`. Kiểm: host thô ≡ `nguyen_ban` cùng `host_file` (182 / 200 trùng bit; 18 tệp vox còn lại lệch biên độ ≤ 1e-3, tương quan ≥ 0,999999997). Dùng host thô vì `nguyen_ban` chỉ có cho ~30 % host của tệp xoá (natvi 219 / 750, naten 108 / 540).
- **Căn chỉnh tự kiểm bằng NCC dạng sóng** (`h1.py cap`, không đoán quy ước start / end / joint): đoạn trái `x[j − 1 s, j − 50 ms]` và phải `x[j + 50 ms, j + 1 s]` của tệp sửa (bỏ vùng fade), tìm đỉnh tương quan chéo chuẩn hoá trên host.
- Tâm sinh đôi = `tc + lệch_trái` trên host (điểm bắt đầu đoạn bị xoá + cùng độ lệch tâm–mốc của hàng dương); vị trí tâm trong đoạn `u` = của hàng dương ⇒ nửa trái hai cửa sổ trùng bit (khi không bị kẹp biên). Nhãn 0, fold = fold hàng dương (cùng người).
- Chỉ dùng sinh đôi khi đỉnh NCC trái ≥ 0,95.

**Loss / sampler.** Lô gốc giữ nguyên (32 hàng), mỗi hàng dương trong lô có sinh đôi thì nối sinh đôi của nó vào CHÍNH lô đó (TB ≈ 1,7 cặp / lô). Loss = BCE (trên cả hàng gốc + sinh đôi, nhãn 0) + λ · mean_cặp relu(m − (s_dương − s_sinh_đôi)), **m = 1,0 logit, λ = 1,0** (`H1_M`, `H1_LAM`).
- **Vì sao logit tâm chứ không max ±k khung:** đầu `ssl_lon.dau` đã gộp cửa sổ ±25 khung (±0,5 s) quanh tâm thành MỘT logit — đúng đại lượng mà OOF ứng viên (vào h6 / FTBE) và chấm dày (mỗi khung = một lần đầu tại tâm) dùng. Max ±k sẽ cần k lượt đầu nữa mà vẫn đo cùng cửa sổ chồng lấn; margin trên logit tâm ép đúng đại lượng được tiêu thụ.
- **Vì sao m = 1, λ = 1:** lúc đầu s_dương ≈ s_sinh_đôi ⇒ hạng margin ≈ 1, cùng cỡ BCE (0,69); hinge tắt khi cặp đã tách ≥ 1 logit (odds × 2,7), nên chỉ đẩy những cặp mô hình chưa phân biệt được — đúng chỗ giả thuyết nhắm. Không quét m / λ (không có fold để chọn mà không rò).
- Không thêm «âm ngắt nông tự nhiên» (đề xuất phụ ở NGHIEN_CUU §2): giữ đúng một biến đổi để so sạch.

## 1. Cổng — đặt TRƯỚC khi xem số (18/11 ~20:00, trước job học đầu tiên), so FBGME3_FTBE3, thước cuối `tc.py --thuoc cuoi`

Bản H1 = FBGME3_FTBE3 với LoRA `ssl_ft` thay bằng LoRA H1 trong công thức FTBE (`h6ft8.py --vi a2z,x1x,x1g,ft --en --enm ft`), cột 0 `fbgme3_<s>`, `ghep_thu --f03 0.005 --freg 0.005 --fh 0.0025`.
- **Sàng lọc** (LoRA seed 0 trên cả 3 nền `vft4v / vft4vs1 / vft4vs2`, Δ = TB 3 nền mới − TB 3 nền FBGME3_FTBE3):
  - Δ 7b vi ≥ +0,02 HOẶC Δ 7b en ≥ +0,02;
  - Δ 7a vi ≥ −0,005;
  - vu oan natvi: Σ 3 nền (vg vi + v03 vi) mới − cũ ≤ +1.
  - Qua ⇒ `cache/n1118_h1/QUA`, trượt ⇒ `TRUOT` (job `9w1_16_sang`, `cong.py sang`).
- **Xác nhận** (3 seed LoRA ghép cặp nền như FTBE3: seed 0 ↔ vft4v, 1 ↔ vft4vs1, 2 ↔ vft4vs2):
  - ba điều kiện như trên trên TB 3 seed;
  - với chỉ số 7b nào đạt +0,02 (vi / en), Δ của nó > 0 ở RIÊNG vft4vs1 và RIÊNG vft4vs2 (seed chưa xem; ít nhất một chỉ số thoả);
  - bộ thực tế `bao_kv.py` (τ vi bỏ VSS, nền vft4v, LoRA seed 0), FBG_H1 so FBG_FTBE (cùng harness, chỉ đổi cột xoá): không ô nào tụt > 2 điểm % VÀ > 1 tệp (ô vu oan: tăng), trên 18 bộ của `9c_04`; vu oan tệp thật ngoài (`p4_that_ngoai_*`, vi + en) không tăng > 1 tệp / bộ.
  - Kết quả ⇒ `XN_QUA` / `XN_TRUOT` (job `9w1_40_xn`, `cong.py xn`).
- **Bổ sung đo (ngoài cổng, ghi vào bảng):** vu oan `p4_dd_tepdai_vi` (cột «vi vu oan» của `bao_kv`, FBG_FTBE → FBG_H1); số đỉnh cột xoá ≥ τ trên tệp thật `p4_dd_tepdai_vi` và tỉ lệ rơi vào ngắt lặng (luật `phan_loai.py`: dB min ±0,15 s < dB ±1,5 s − 20; `cong.py dinh`); cặp OOF (s_dương > s_sinh_đôi) và cặp trên điểm dày (mốc sửa vs điểm tương ứng trên `nguyen_ban`, LoRA H1 vs `ssl_ft`) trong `N1118_H1_AUC.md`.

### 1b. ĐỔI LUẬT 18/11 21:55 (Long, qua điều phối; thay cả tin nhắn 21:45 «thêm seed 1») — áp từ đây

- **Chỉ LoRA seed 0**, đủ 5 fold. **Bỏ bước xác nhận nhiều seed.** Cổng sàng lọc ở trên (đặt trước, không đổi) CHÍNH là cổng nhận.
- **Cổng NHẬN** = ba điều kiện sàng lọc (TB 3 nền, LoRA seed 0) **+ bộ thực tế `bao_kv`** (LoRA H1 seed 0, nền vft4v, FBG_H1 so FBG_FTBE): không ô tụt > 2 điểm % VÀ > 1 tệp; vu oan `p4_that_ngoai_*` không tăng > 1 tệp / bộ. Ghi `cache/n1118_h1/NHAN_QUA` / `NHAN_TRUOT` (`cong.py xn`, đã bỏ điều kiện seed 1 / 2; các mục «bổ sung đo» giữ nguyên, ngoài cổng).
- Bản 21:45 (seed 1 trên 3 nền + lãi ≥ 2/3 nền) đã sửa xong rồi bị đính chính thay; không dùng.

## 2. Kiểm căn chỉnh sinh đôi (job `9w1_00_cap`, rc 0; `experts/P4/dem/N1118_H1_CAN_CHINH.md`)

| đo | kết quả |
|---|---|
| hàng dương → mốc xoá duy nhất | 3 229 → 1 498 |
| đỉnh NCC trái ≥ 0,95 | **1 457 / 1 498 (97,3 %)**; trung vị 1,0000 |
| đỉnh NCC phải ≥ 0,95 | 96,5 %; trung vị 1,0000 |
| lệch trái = 0 mẫu | 95,9 % (62 mốc lệch ≠ 0: 48 là `da_hai_cho` — sửa khác nằm trước mốc, NCC vẫn ~1) |
| độ dài bị xoá (lệch phải − lệch trái), tệp 1 sửa | trung vị 0,79 s; khớp (len host − len sửa) ±1 ms ở **99,3 %** (1 269 mốc) |
| 41 mốc NCC trái < 0,95 (bị loại) | `xoa_loi_ky` vi 18, `da_ghep_nen` vi 17 / en 4, `da_hai_cho` 2 — tệp qua xử lý (nén / làm kỹ) nên dạng sóng không còn trùng; lệch vẫn 0 nhưng loại cho chắc |
| sinh đôi dùng | **3 150 / 3 229 hàng dương**, 1 353 tệp gốc |

**Quy ước suy ra (đo):** `edits.start / end` = cửa ±0,25 s quanh `joint` trên TỆP SỬA (end − start = 0,5 s ở mọi mốc), không phải đoạn bị xoá. Tiền tố trước `joint` trùng bit tệp gốc ⇒ điểm bắt đầu đoạn bị xoá trên tệp gốc = `joint` (+ lệch trái khi có sửa trước đó).

## 3. Smoke (18/11 ~20:05, cả hai rc 0)

- `9w1_01_smoke` (GPU): `hoc --fold 0 --lim 3000 --steps 30` (1 531 hàng học, 69 có sinh đôi; 3 137 hàng gồm sinh đôi, 1 679 tệp, 5,1 h âm vào RAM trong 8 s). VRAM allocated / reserved đỉnh **1 869 / 2 896 MiB** (lúc chấm lô 64) → khai `# GPU: 3600`. Tốc độ ≈ 1,0–1,3 s / bước (trực tuyến; bản cache cũ 0,27) → ~2 900 bước / fold ≈ 50–60 phút → khai `# ETA: 75`. Chấm dày 3 tệp: RTF 0,045, VRAM 1 107 / 1 296.
  - Ghi nhận (không phải cổng): sau 30 bước, 68 cặp fold 0 của nhóm (a) đã tách 100 % (trung vị s_dương − s_sinh_đôi 3,07). Nhóm (a) là ứng viên H6 — mốc xoá ĐÃ được đề cử, dễ; cặp khó nằm ở (b) (fade ≥ 20 ms, xoá kỹ). Nếu cặp tách sẵn thì hinge ≈ 0 và H1 ≈ FTBE — chính là điều phép đo trả lời.
- `9w1_02_smoke_cpu`: chạy trọn đường bộ thực tế + cổng xác nhận + `dinh` bằng LoRA FTBE dưới tên `FBG_H1` (FT_TAG rỗng) trên `p4_that_ngoai_cvvi`, ra `cache/n1118_h1/smoke/` (biến `H1_CONG_CD`, không đụng tệp cổng thật). Kết quả đúng kỳ vọng: Δ = 0 mọi ô ⇒ TRƯỢT (7b), bộ thực tế 0 ô tụt. `dinh` tái lập đúng `N1118_TEPDAI_PHAN_LOAI.md` (FTBE: 13 đỉnh ≥ τ trên 12 / 214 tệp, 7 rơi vào ngắt lặng = 54 %).

## 4. Chuỗi job (nộp 18/11 ~20:08; sinh bằng `experts/P4/n1118/h1_sinh_doi/xep_hang.sh 75 3600`)

| job | hàng | GPU | ETA | DEP | việc → tệp |
|---|---|---|---|---|---|
| `9w1_00_cap` | cho | 0 | 20 | — | căn chỉnh → `sinh_doi.pkl`, `dem/N1118_H1_CAN_CHINH.md` (**xong**) |
| `9w1_01_smoke`, `9w1_02_smoke_cpu` | cho | 4000 / 0 | 25 / 40 | cap | §3 (**xong**) |
| `9w1_10..14_hoc_f0..4` | f chẵn cho, f lẻ cho1 | 3600 | 75 | 2 smoke xong | LoRA seed 0, tag `_h1` → `m_h1_f*.pt`, `oof_h1_f*.npy`, `oofsd_h1_f*.npy` |
| `9w1_15_day` | cho | 2000 | 40 | 5 fold | chấm dày natvi / naten → `day_ft_h1.pkl` |
| `9w1_16_sang` | cho | 0 | 120 | day | `bao` → `dem/N1118_H1_AUC.md`; `h6ft8` (FT_CD = cache H1, FT_TAG `_h1`) → `oof/h6h1be_<s>`; `ghep_thu` → `gt_p4_h1be_<s>_ns005`; `tc` → `dem/N1118_H1_SANG.md`; **cổng sàng lọc** → `cache/n1118_h1/QUA` / `TRUOT` |
| `9w1_21{0..4}_hoc_s1_f*`, `9w1_22{0..4}_hoc_s2_f*` | chẵn / lẻ | 3600 | 75 | `QUA` hoặc `TRUOT` | dòng đầu: `TRUOT` ⇒ thoát 0; FT_SEED 1 / 2, tag `_h1s1` / `_h1s2` |
| `9w1_30_day_bo` | cho1 | 2000 | 150 | `QUA` hoặc `TRUOT` | `TRUOT` ⇒ thoát; `thuc_te/ft.py day` (FT_CD / FT_TAG `_h1`) 18 bộ + `p4_dieukien_kenh__goc` + `p4_dd_tepdai_vi` → `cache/n1116_thuc_te/ft/day_ft_h1_<bo>.pkl`; `ft.py hs` → `hs_ft_h1.json` |
| `9w1_40_xn` | cho | 0 | 240 | cổng + 10 fold s1/s2 + day_bo | `TRUOT` ⇒ chép `N1118_H1_SANG.md` → `N1118_H1_TC.md`, thoát. Ngược lại: `bao` s1 / s2 → `N1118_H1_AUC_h1s1/2.md`; `h6ft8` ghép cặp seed ↔ nền → `oof/h6h1be3_<s>`; `ghep_thu` → `gt_p4_h1be3_<s>_ns005`; `tc` (FBGME3_FTBE3, H1BE, H1BE3) → **`dem/N1118_H1_TC.md`**; `bao_kv` FBG_FTBE / FBG_H1 → `cache/n1118_h1/kv_{ref,h1}.md`; `cong.py dinh` ×2; **cổng xác nhận** → `XN_QUA` / `XN_TRUOT`, ghi vào `N1118_H1_TC.md` + **`dem/N1118_H1_THUC_TE.md`** |

Đo thật lúc chạy (20:16): `9w1_10..13` phát song song 20:09–20:12 (f4 chờ chỗ). Fold 0: 61 478 hàng (gồm 3 150 sinh đôi), 10 310 tệp, 27,7 h âm vào RAM trong 162 s (RSS ~3–4 GB / tiến trình); 2 134 bước; **1,12 s / bước** khi 4 job chạy cùng; VRAM 1 823 / 2 782 MiB. Ở bước 200: BCE TB 0,25, hạng margin TB 0,27 (lô hiện tại 0 — cặp đã tách ≥ 1 logit).

ETA tổng (ước, phụ thuộc chỗ GPU trống và khoá `run_serial`): sàng lọc ~4–5 h (5 fold song song 2 GPU ~1,5–2,5 h + chấm dày 0,7 h + sàng 1,5–2 h) ⇒ biết QUA / TRƯỢT khoảng 01:00 19/11; nếu QUA thêm ~5–7 h (10 fold + day_bo song song, rồi xác nhận ~3–4 h) ⇒ bảng cuối khoảng 06:00–09:00 19/11.

### 4b. Chuỗi SAU khi đổi luật (18/11 21:55) — đây là chuỗi đang chạy

- Không đổi: `9w1_10..14_hoc_f0..4` (f0–f3 xong, f4 đang chạy), `9w1_15_day`, `9w1_16_sang` (ghi `QUA` / `TRUOT`, bảng `dem/N1118_H1_SANG.md`).
- `9w1_30_day_bo` (cho1, GPU 2000, ETA 150): giữ nguyên — LoRA seed 0, DEP `QUA` hoặc `TRUOT`, thoát ngay nếu `TRUOT`.
- **`9w1_40_nhan`** (cho, CPU, ETA 120; thay `9w1_40_xn`): DEP (`QUA` hoặc `TRUOT`) và `9w1_30_day_bo` xong. Chép `N1118_H1_SANG.md` → **`dem/N1118_H1_TC.md`**; `TRUOT` ⇒ dừng ở đó. `QUA` ⇒ `bao_kv` FBG_FTBE / FBG_H1 (18 bộ + `p4_dd_tepdai_vi`) → `cache/n1118_h1/kv_{ref,h1}.md`; `cong.py dinh` ×2; `cong.py xn` (cổng nhận) → nối vào `N1118_H1_TC.md` + **`dem/N1118_H1_THUC_TE.md`**, `NHAN_QUA` / `NHAN_TRUOT`.
- Đã chuyển sang `experts/P4/dem/hang/hoan/` (KHÔNG xoá): `9w1_210..214_hoc_s1_f*`, `9w1_220..224_hoc_s2_f*` (vẫn DEP `QUA`/`TRUOT`, dòng đầu thoát nếu `TRUOT`; nếu chạy lại nên khai `# GPU: 4000` vì fold 0 đo reserved 3 648), và `9w1_40_xn_s1.job.cu` (bản xác nhận seed 1, không chạy được với `cong.py` hiện tại). `xep_hang.sh` đã ghi chú «không chạy lại».
- Kiểm: `bash -n` cả hai job đạt; `cong.py xn` chạy thử CPU trên số có sẵn (FTBE3 so FBGME3 + bảng bao_kv smoke) ra đúng định dạng và `NHAN_TRUOT` trong thư mục thử.
- Kết quả học seed 0 (OOF, mỗi fold): AUC (a) vi 0,933 / 0,945 / 0,947 / 0,977 (f0–f3); cặp s_dương > s_sinh_đôi 0,991–0,998, trung vị hiệu 10,9–12,5 logit. Fold 0 mất 47 phút, f1–f3 ~55–65 phút (4 job song song).
- **ETA mới:** f4 xong ~22:40 → day ~23:20 → sàng lọc (QUA / TRƯỢT) ~01:00–01:30 19/11. TRƯỢT ⇒ `N1118_H1_TC.md` ngay sau đó. QUA ⇒ `day_bo` ~2,5 h + `nhan` ~2 h ⇒ bảng cuối ~05:30–06:30 19/11.

## 5. Lệnh chạy tay (từ gốc kho)

```
PY=".venv/bin/python -X utf8 -B -W ignore"; H=experts/P4/n1118/h1_sinh_doi/h1.py
$PY $H cap                                            # căn chỉnh + sinh_doi.pkl (CPU, ~7 phút)
FT_SEED=0 $PY $H hoc --fold F --tag _h1               # (GPU) 1 fold; seed 1/2: FT_SEED=1 --tag _h1s1 ...
$PY $H day --tag _h1; $PY $H bao --tag _h1            # chấm dày + AUC / bắt τ / cặp
FT_CD=experts/P4/cache/n1118_h1 FT_TAG=_h1 $PY experts/P4/n1116/vong_1118/h6ft8.py --vi a2z,x1x,x1g,ft --en --enm ft --ra h6h1be
$PY experts/P4/n1118/h1_sinh_doi/cong.py sang --ref gt_p4_ge_fbgme3f3_{s}_ns005 --moi gt_p4_h1be_{s}_ns005 --md experts/P4/dem/N1118_H1_SANG.md
```
Phần còn lại: xem thân job `9w1_16_sang`, `9w1_30_day_bo`, `9w1_40_xn` (hoặc `xep_hang.sh`).

## 6. Ghi chú trung thực

- So sạch ở mức công thức chứ không ở mức bit: FTBE3 học bằng hs[12] cache, H1 chạy trực tuyến (cùng tính toán fp16, khác thứ tự làm tròn). Không có nhánh đối chứng «trực tuyến không sinh đôi» (tốn thêm 5 fold GPU); nếu H1 lãi nhỏ sát cổng, nên chạy nhánh đó trước khi tin.
- Bộ thực tế so FBG_FTBE ↔ FBG_H1 (harness `bao_kv`, cột 0 FBG chứ không phải FBGME3): chỉ cột xoá đổi, nên cổng «không ô tụt» đo đúng phần của H1.
- `day_ft_h1_<bo>.pkl` và `hs_ft_h1.json` nằm ở `cache/n1116_thuc_te/` theo quy ước harness (`ft.py` cố định FD / HSF; `_ba`, `_ng` cũng ở đó) — tên có hậu tố `_h1`, không ghi đè tệp nào.
