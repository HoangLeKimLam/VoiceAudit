# k02_vang — T4.5 vang (10/11/2026)

> Chẩn đoán là số **đo lại trên OOF có sẵn** (CPU, < 60 s mỗi lần), dùng đúng `do_dieu_kien.nguong` / `cham_tep`. Mã thăm dò: scratchpad `n1011/k02_vang/` (`diag.py`, `smear.py`, `members.py`, `fusew.py`, `rirstat.py`). Mã job: `experts/P4/n1011/k02_vang/`.
> «chong» của `p4_dieukien` = vang06 + ồn 25 dB + Opus 24k (k03 đã kiểm), nên mọi bảng / cổng ở đây báo thêm cột chong.

## 1. Chẩn đoán (vft4v trên `p4_dieukien`)

### 1.1 Vang giết đề cử hay giết điểm?

Đề cử = có đỉnh top-8 của fuse1' (cột 0 / 1, cách ≥ 0,3 s) trong ±0,3 s quanh mốc thật. Điểm = verify tại đỉnh đúng ≥ ngưỡng (lang, fold) chính thức.

| dk | ghép vi (thay + chèn): đề cử / điểm qua / trung vị verify tại đỉnh đúng | ghép en | xoá vi | xoá en |
|---|---|---|---|---|
| gốc | 0,98–0,99 / 0,54–0,61 / 0,97 | 1,00 / 0,82 / 0,97 | 0,72 / 0,19 / 0,50 | 0,79 / 0,31 / 0,67 |
| vang03 | **0,87–0,93** / **0,11–0,14** / 0,21–0,35 | 0,90 / 0,31 / 0,36 | **0,38** / 0,00 / 0,07 | **0,44** / 0,00 / 0,15 |
| vang06 | 0,75–0,84 / 0,03 / 0,06–0,08 | 0,82 / 0,18 / 0,08 | 0,18 / 0,00 | 0,16 / 0,00 |
| vang10 | 0,71–0,72 / 0,00–0,01 / 0,03 | 0,71 / 0,05 / 0,06 | 0,13 / 0,00 | 0,11 / 0,00 |

Ngưỡng verify: ghép vi 0,89, en 0,62; xoá vi 0,83, en 0,92.

- **Ghép: vang giết ĐIỂM, không giết đề cử.** Ở vang03, 87–93 % mốc vẫn được đề cử, nhưng verify chỉ còn 0,21–0,36 so với ngưỡng 0,62–0,89.
- **Xoá: vang giết cả hai.** Đề cử rơi từ 0,72–0,79 xuống 0,38–0,44, và mốc đã được đề cử cũng không qua (0/97).

### 1.2 Mất ở thành viên nào của fuse1'?

fuse1' = sig(0,5 logit FT-4v + 0,5 logit TCN-reg). Trung vị điểm tại mốc (±3 khung):

| | FT-4v một mình | TCN-reg (XLS-R đóng băng, học khô) | FT-2 | ft3d |
|---|---|---|---|---|
| gốc ghép | 1,00 | 0,90 | 0,99 | 1,00 |
| vang03 ghép | **0,77–0,84** | **0,03** | 0,003 | 0,001 |
| vang06 ghép | 0,26–0,39 | 0,007 | 0,001 | 0 |
| vang03 xoá | 0,07 | 0,001 | 0,001 | 0 |

- **FT-4v giữ được phần lớn mức ở vang03**, nhưng TCN chết hẳn và kéo fuse1' xuống 0,29. k03 cũng đo ra đúng điều này.
- Ở tầng fuse1' (bản dưới), vang **không làm nhoè đỉnh**: độ rộng nửa đỉnh 5–6 khung, như gốc. Toàn bộ khối xác suất quanh mốc co lại 4× (6,1 → 1,5). Tức là **mất bằng chứng, không phải lệch vị trí**, nên mục tiêu học kiểu chịu lệch (max-pool / MIL) bị loại.

| fuse1' (vft4v) | max ±0,3 s | khối ±0,3 s | rộng nửa đỉnh (khung) |
|---|---|---|---|
| gốc ghép | 0,991 | 6,15 | 6 |
| vang03 ghép | 0,290 | 1,50 | 5 |

- **Đổi trọng số trộn không đủ.** Thử a·logit FT + (1 − a)·logit TCN, không verify, ngưỡng tệp thật khô. vang03 vi đi từ ×0,16 (a = 0,5) lên ×0,27 (a = 1); en từ ×0,35 lên ×0,44. Cái giá là en gốc ghép tụt 0,86 → 0,77. Bỏ TCN thôi thì không tới ×0,6. Lý do: FT-4v một mình có max tệp thật p99 ≈ 1,0 ở cả tệp khô lẫn tệp vang, nên ngưỡng bão hoà.

### 1.3 Tệp thật có vang thì ngưỡng có đổi không?

- Ngưỡng **chỉ lấy từ tệp thật khô** natvi / naten. Tệp thật có vang trong `p4_dieukien` **không vào** tập đặt ngưỡng.
- Vang làm hệ **im hơn cả trên tệp thật**. Max verify ghép tệp thật: vi khô 0,93 → vang03 0,40; en 0,85 → 0,62.
- Trần khi biết trước điều kiện (ngưỡng = max tệp thật cùng dk, cùng ngôn ngữ):

  | | ×gốc |
  |---|---|
  | vang03 ghép vi | **×0,63–0,71** |
  | vang03 ghép en | ×0,32–0,39 |
  | vang03 xoá | ×0,06–0,21 |
  | vang06 / vang10 | ≤ ×0,18 |

  Áp mù thì bị ICSI chặn: micro xa thật làm detector **bắn**, ngược với vang tổng hợp (h06 §1c). Vì vậy **không** đi đường dời ngưỡng.

### 1.4 RIR chấm khác RIR học thế nào — lỗ mới

| | DRR (2,5 ms đầu) | C50 | phần năng lượng vọng 10–50 ms | argmax sau đường trực tiếp |
|---|---|---|---|---|
| bộ chấm vang03 (ShoeBox 6×5×3, ISM đủ bậc, nguồn–mic 2,71 m) | **−8,6 dB** | 12,4 | **0,58** | **135 mẫu** (vọng sàn mạnh hơn đường trực tiếp) |
| bộ chấm vang06 / vang10 | −13,1 / −15,8 | 4,9 / 1,0 | 0,58 / 0,45 | 135 |
| `rir_bank_day`, RT 0,15–0,45 (FT-4v học) | trung vị **−0,4** (p10 −5,3) | 14,4 | **0,26** | ≈ 1 mẫu |
| `rir_bank_day`, RT 0,45–0,8 | −4,8 | 6,1 | 0,36 | |
| `rir_bank_day`, RT 0,8–1,2 | −7,5 | 2,5 | 0,35 | |

- h06 §3 đã chỉ ra kẻ giết chính là **vọng rời rạc 10–50 ms**.
- `rir_bank_day` dùng ISM bậc 3 + ray tracing, phòng 3–12 m. Các RIR này có đường trực tiếp trội, đuôi khuếch tán, và **vọng sớm chỉ bằng nửa bộ chấm**. Đúng loại vang hại nhất thì FT-4v gần như chưa học.
- Lỗi phụ: `ft4.vang()` cắt RIR tại argmax. Với RIR kiểu bộ chấm, phép cắt này bỏ mất đường trực tiếp và vọng sớm. Với `rir_bank_day` thì vô hại vì argmax ≈ 1.

**Tóm lại (bằng chứng):**
- Ghép mất ở **điểm**, xoá mất ở **đề cử + điểm**.
- Ở tầng fuse1', TCN-reg kéo mức xuống, còn FT-4v giữ mức nhưng chưa đủ để vượt ngưỡng bão hoà.
- Họ RIR học lệch bộ chấm đúng ở trục gây hại.

**Suy đoán (chưa đo):** FT-4v bền trên họ nó học, gãy trên họ bộ chấm. Cổng 0 đo đúng điều này.

## 2. Ý tưởng (xếp hạng)

| # | ý tưởng | chi phí | xếp |
|---|---|---|---|
| **K1** | **FT-4v học tiếp 2 epoch trên ngân hàng RIR trộn**: 0,5 `rir_bank_day` + 0,5 `rir_k02`. `rir_k02` là ISM thuần đủ bậc như bộ chấm: phòng nhỏ 3,5–9 × 3–7 × 2,4–3,6 m, nguồn–mic 1,5–4,5 m, độ cao 0,8–1,8 m. Loại phòng 6×5×3 ± 0,5 và toạ độ của bộ chấm. RIR cắt ở đường trực tiếp, **không** cắt argmax. | ≈ 6,7 GPU-giờ | **làm** |
| **K2** | Trộn fuse1' nghiêng FT-4v (a = 0,8, một cấu hình, không dò lưới) rồi học lại verify (`cham_bo_moi --p6-tron k02a8`) | **0 GPU**, ~100 phút CPU | **làm** (rẻ, chạy song song K1). Tầng fuse (chưa verify) a = 0,8: vang03 vi ×0,16 → 0,21, en ×0,35 → 0,44; gốc vi ghép +7 điểm, en −3 |
| K3 | Dời ngưỡng theo ước lượng vang mù | 0 GPU | bỏ: trần ×0,63–0,71 vi chỉ có ở vang03; ICSI chặn |
| K4 | Mục tiêu chịu lệch (max-pool / MIL) | | bỏ: §1.2 cho thấy đỉnh không nhoè |
| K5 | Thay TCN-reg bằng TCN học trên đặc trưng vang | 1–2 GPU-giờ | sau K1: TCN chết (0,03), nhưng XLS-R đóng băng thì đầu vào đã hỏng (h06) |

## 3. Cơ chế K1 và vì sao khác hướng đã đóng

- **Khác FT-4v / ft4v2:** công thức giữ nguyên (CE khô + KL tới thầy ft3d khô, LoRA r16 12 tầng), chỉ đổi **phân bố vang**. Phân bố mới nhắm đúng trục đo được ở §1.4: DRR −3…−15 dB, vọng 10–50 ms 0,24–0,51 (thử 6 RIR), trong khi bank_day chỉ có 0,26. ft4v2 đổi thầy, không đổi RIR.
- **Khác D3:** không dùng CE nhãn cứng trên 687 bản kiểu S. Vẫn là chưng cất mức theo khung.
- **Khác S3:** S3 sửa verify. K1 sửa tầng đề cử / FT, nơi xoá mất 40–60 % đề cử.
- **Khác curriculum RT60:** không lịch. Học tiếp từ FT-4v đã bền với đuôi, chỉ bổ sung vọng sớm. Lịch thời gian để dành khi cổng cho thấy quên miền khô.
- **Chống học vẹt bộ chấm:** loại phòng 6×5×3 ± 0,5 m, không dùng toạ độ nguồn / mic của bộ chấm, RT lấy liên tục 0,2–1,1.
- RTF +0: kiến trúc suy luận không đổi.

## 4. Kế hoạch job (hàng đợi `experts/P4/dem/hang/cho/`)

| job | việc | GPU | ETA | cổng |
|---|---|---|---|---|
| `00_k02_vang_smoke` ✅ (lần 2, 22:16, log `hang/log/00_k02_vang_smoke.log` «SMOKE XANH»; lần 1 hỏng assert selftest do rò FFT 1e-8, đã nới) | sinh `rir_k02` (800 RIR, CPU ~2 phút); selftest `ft4k`; học 3 bước khởi tạo từ ft4v; probe 6 tệp; `cham_ngoai` 3 tệp; gate trên ft4vs1 vs ft4v (CPU) | 3,5 GB | 10 phút | xanh = log `SMOKE XANH` |
| `10_k02_vang_a_probe` | **Cổng 0, không học.** FT-4v fold 0 trên 60 tệp nguồn khô, chỉ đổi RIR: A `rir_bank_day` RT 0,25–0,4 / B `rir_k02` / C RIR bộ chấm vang03 | 3 GB | 10 phút | ĐẠT khi mức ghép C ≤ A − 0,10 **hoặc** AUC C ≤ A − 0,03 (lệch họ RIR là thật) → `probe.ok` |
| `10_k02_vang_b_f0` | BẠI cổng 0 thì ghi lý do rồi dừng. ĐẠT thì: `run_fold_k02.sh 0` (2 epoch, lr 1e-4, khởi tạo ft4v) → eval → chambo → ICSI cả 100 tệp bằng model fold 0 → `gate_k02.py` | 3,5 GB | ~110 phút | **Cổng fold 0**, đủ cả ba: G1 vang03 + chong ghép số tệp bắt ≥ 1,5× ft4v và ≥ +4 tệp, **hoặc** trung vị fuse1' tại mốc vang03 ≥ +0,10 · G2 gốc ghép vi / en và xoá không tụt > 3 điểm · G3 vu oan dk + ICSI không tăng > 3 điểm |
| `50_k02_vang_e_f1..4` | chỉ được tạo tự động khi cổng fold 0 ĐẠT | 3,5 GB mỗi job | ~90 phút mỗi job | |
| `00_k02_vang_k2smoke` → `30_k02_vang_k2` | K2: `fu_ghep_w.py --a 0.8 --out k02a8` → `cham_k02.sh k02a8 k02_vang_a8` (verify học lại, ghep_thu 0,4 % / 1 %, T4.5) | CPU | ~100 phút | không cổng (0 GPU); nhận khi vang03 tăng VÀ 7a / 7b (b) / (b1) không tụt quá 1 SD seed |
| `30_k02_vang_f_cham` | (tự tạo, DEP đủ 5 `.xong`) `ft3_ghep` → `cham_bo_moi --p6-tron k02vr --ban k02_vang_v` (n_jobs 1) → `ghep_thu` @ 0,4 % và 1 % cho k02 và vft4v → `bao_3_dong` (b) / (b1) → `do_dieu_kien` p4_dieukien + kenh → `experts/P4/dem/N1011_K02_VANG.md` + tự ghi CONTEXT | CPU | ~90 phút | |

- Kiểm cổng chạy thử trên CPU (ft4vs1 so với ft4v, cùng công thức, khác seed): G1 cho 29 → 27 tệp, mức 0,224 → 0,257, tức **BẠI**. Nhiễu seed không tự qua được cổng.
- `rir_k02` thật (800 RIR): RT 0,2–0,45 DRR trung vị −5,8 dB, C50 10,5, vọng 10–50 ms 0,42 (bank_day 0,26; bộ chấm 0,58); RT 0,45–0,8: −9,3 / 4,0 / 0,44; RT 0,8–1,1: −12,1 / 0,8 / 0,37.
- Probe trong smoke (6 tệp, chỉ để chạy mã, KHÔNG dùng làm bằng chứng): ghép kho 0,999 / A 0,935 / B 0,985 / C 0,950; xoá 0,037 / 0,003 / 0,032 / 0,002 — dấu hiệu sớm là FT-4v ghép bền NGANG nhau ở A và C (lệch họ có thể không phải nguyên nhân ở cột ghép), còn xoá chết ở mọi họ. Cổng 0 với 60 tệp phân xử; nếu BẠI thì K1 dừng và chỉ còn K2.
- Kết quả gộp: mỗi nhánh ghi `experts/P4/cache/n1011_k02_vang/bang_<tên>.md`, rồi nối thành `experts/P4/dem/N1011_K02_VANG.md`.
- Tổng GPU ≈ 0,3 (smoke + probe) + 1,3 (fold 0) + 4 × 1,3 ≈ **6,8 GPU-giờ**.
- Một seed. Đọc kèm dải 1 %. Trước khi nhận bản, cần seed 2, theo §3 brief; chưa xếp vì hết ngân sách.

Tệp kết quả:
- `experts/P4/cache/n1011_k02_vang/{probe.md, gate_k02vr.md}`
- `experts/P4/dem/N1011_K02_VANG.md`
- OOF: `experts/P4/oof/ft_k02vr_f*_*.pkl`, `fu_k02vr*.pkl` (tên theo tag do `ft3_ghep`), `k02_vang_v*.pkl`

## 5. Ước lượng và rủi ro

**Ước lượng (suy đoán):**
- Nếu cổng 0 đạt, kỳ vọng FT riêng ở vang03 đạt ~ mức của họ A. Khi đó fuse1' vang03 ghép lên khoảng 0,35–0,45, và T4.5 vang03 sau verify đạt **vi ×0,25–0,35, en ×0,45–0,6** (từ ×0,16–0,21 / ×0,27–0,43).
- vang06 / vang10 gần như không đổi (≤ ×0,2). C50 1–5 dB vẫn là giới hạn vật lý của khung 20 ms (h06).
- Xoá có thể nhích nhờ đề cử, nhưng verify xoá vẫn chặn.
- Xác suất vang03 ≥ ×0,6 ở cả 6 ô: khoảng 10 %.

**Rủi ro:**
1. TCN-reg vẫn kéo fuse1' xuống. K1 không sửa TCN; trần tầng fuse là ×0,27–0,44 khi bỏ TCN hẳn.
2. Học tiếp có thể làm quên miền khô. G2 chặn ở fold 0; 7a / 7b đo lại ở bước 30_.
3. Vọng sớm mạnh có thể làm detector bắn trên micro xa thật. G3 kiểm ICSI.
4. Fold 0 nhỏ: en chỉ 38 tệp ghép mỗi dk.

## 6. Kết quả cổng 0 (10/11 ~22:40, job `10_k02_vang_a_probe`, 60 tệp nguồn khô fold 0: 40 ghép + 20 xoá) — **ĐẠT**

| họ RIR (cùng tệp, cùng hàm nhân chập bộ chấm) | ghép: trung vị FT-4v tại mốc | ghép AUC cục bộ | xoá: trung vị tại mốc | xoá AUC |
|---|---|---|---|---|
| khô | 0,999 | 0,994 | 0,904 | 0,934 |
| A `rir_bank_day` RT 0,25–0,40 (họ FT-4v đã học) | **0,889** | 0,985 | 0,101 | 0,897 |
| B `rir_k02` RT 0,25–0,40 (mới) | 0,721 | 0,979 | 0,028 | 0,897 |
| C RIR bộ chấm vang03 | **0,722** | 0,986 | 0,056 | 0,894 |

- **Bằng chứng:** FT-4v mất mức trên họ bộ chấm so với họ nó học: ghép −0,17 (0,889 → 0,722), xoá −0,05.
- AUC cục bộ không đổi (0,985 so với 0,986). Như vậy lệch họ RIR làm **mất mức, không mất thứ hạng**, đúng loại lỗi đẩy điểm xuống dưới ngưỡng bão hoà (§1.2).
- **B ≈ C** (0,721 so với 0,722): `rir_k02` bắt đúng họ bộ chấm mà không dùng phòng hay toạ độ của nó. Ở xoá, B còn khắc nghiệt hơn C.
- Cổng 0 tự mở `10_k02_vang_b_f0` (học fold 0 + cổng fold 0).
- Với xoá: ngay cả trên họ A, FT-4v chỉ còn 0,10 so với 0,90 khô. Lỗ xoá không chỉ do lệch họ.

## 7. Cập nhật 10/11 23:15 (theo yêu cầu Claude chính / Long)

**1. OOM ở eval fold 0.** `ft_k02vr_f0.pt` đã học xong 2 epoch lúc 22:51 (21,8 phút). Claude chính viết `gate_f0_tiep.sh`: chỉ eval → chambo → `.xong` → ICSI → gate.
- Đã kiểm, logic đúng. Job `10_k02_vang_b_f0tiep` (khai 4500 MiB) đang chạy từ 23:03 nên **không sửa** tệp `.sh` này.
- Lỗi khai thiếu VRAM: các job 50_ do nó tự tạo khai `# GPU: 3500`, trong khi lúc học FT_MEM_FRAC 0,45 tức ~5,1 GB. Đã chặn ở `run_fold_k02.sh`: thiếu `K02_GPU_OK=1` thì script **tự xếp lại** `50_k02_vang_e5_<tag>_f<k>.job` với `# GPU: 5200` rồi thoát 0, không học trên GPU khai thiếu. Đã chạy thử khô trong scratchpad.

**2. Seed 2 của K1** (tag `k02vrs1`):
- FT3_SEED = 1, học tiếp từ **ft4vs1** (seed 1 của FT-4v).
- Job `60_k02_vang_g_s1_f0..4` (GPU 5200, ~90 phút mỗi fold) và `60_k02_vang_h_s1_cham` (CPU, ~100 phút → `bang_k02_vang_vs1.md`).
- DEP chờ `gate_k02vr.ok|.bai`. Cổng BẠI thì tự thoát rc 0.
- Nếu cổng ĐẠT, cả hai seed cộng lại ≈ 13 GPU-giờ, **vượt ngân sách 8** (Long yêu cầu xếp đủ).

**3. K3 — bộ định tuyến theo vang** (đề xuất k03 §2 ý 1), `dinh_tuyen.py`:
- **Ước lượng vang mù:** logistic trên 9 đặc trưng bao sóng 10 ms (dải động p95−p10, khoảng lặng p50−p10, tự tương quan bao sóng ở 50/200/500 ms, tốc độ tắt p2/p98, nghiêng phổ).
- Học trên tệp thật natvi / naten khô so với chính các tệp đó nhân chập `rir_bank_day`, OOF theo fold. **Không** học hay hiệu chuẩn trên `p4_dieukien`.
- Tệp có p vang ≥ 0,5: bỏ TCN và verify, dùng FT-4v riêng qua **ánh xạ phân vị**. Ánh xạ đưa max tệp của FT-4v trên tệp thật + `rir_bank_day` về max tệp của vft4v trên tệp thật khô (mỗi ngôn ngữ, fold khác). Nhờ vậy ngưỡng chung (lấy từ tệp thật khô) giữ được tỉ lệ vu oan.
- Tệp còn lại giữ vft4v. RTF phần thêm: STFT + logistic, ≪ 0,06.
- **Cổng** (CPU), đủ cả ba:
  - G1: vang03 + chong ghép, gộp vi + en, ≥ 1,3× vft4v và ≥ +10 tệp.
  - G2: gốc ghép / xoá không tụt > 2 điểm; định tuyến nhầm tệp thật khô ≤ 3 %.
  - G3: vu oan tệp thật trong dk / ICSI / amilong không tăng > 3 điểm.
- ĐẠT thì đo chính thức qua `cham_k02.sh - k02_vang_rt` (thêm chế độ `-`: OOF đã có sẵn, chỉ đo).
- Job:
  - `00_k02_vang_rtsmoke` (GPU 3500, 8 phút)
  - `10_k02_vang_c_rtcham` (GPU 3500, ~20 phút, FT-4v trên ~714 tệp thật vang)
  - `30_k02_vang_d_rt` (CPU, ~120 phút)
- Trần theo k03 (oracle): chong en ≈ ×0,4, vi ×0,15–0,2. Rủi ro chính: ICSI bị định tuyến, nên phải xem cột ICSI ở G3.

## 8. K1 cổng fold 0: **BẠI** (23:2x, `gate_k02vr.md`)

| fold 0, k02vr so với ft4v | kết quả |
|---|---|
| G1 vang03 + chong ghép (fuse1') | **29 → 29 tệp**, trung vị tại mốc 0,224 → 0,233 |
| gốc ghép vi / en | 78 → 85 / 32 → 34 (G2 đạt) |
| ICSI vu oan | 12 → 14 / 100 (G3 đạt) |

Thăm dò thêm (đọc pkl, < 60 s): FT riêng tại mốc, k02vr so với ft4v:

| | ft4v | k02vr |
|---|---|---|
| vang03 ghép | 0,756 | 0,767 |
| vang06 ghép | 0,302 | 0,332 |
| chong ghép | 0,221 | 0,206 |
| xoá vang03 | 0,044 | 0,057 |
| on10 xoá | 0,72 | **0,55** (tụt) |

**Đọc:**
- Lệch họ RIR **có thật** (cổng 0: 0,889 so với 0,722).
- Nhưng học tiếp 2 epoch với 50 % RIR vọng sớm **không** đóng được khoảng cách: FT riêng chỉ +0,01.
- Tầng fuse1' vẫn bị TCN chặn, nên không có gì chuyển lên trên.

**Suy đoán (chưa đo):** cần học lại từ đầu (8 epoch ≈ 15 GPU-giờ, vượt ngân sách) hoặc mở tầng thấp hơn LoRA r16. Không xếp.

Seed 2 (`60_k02_vang_g/h_*`) tự thoát rc 0 vì cổng BẠI. Còn chạy: K2 (`30_k02_vang_k2`, 0 GPU) và K3 (định tuyến).

- K3 smoke `00_k02_vang_rtsmoke` xanh (rc 0, «SMOKE XANH»). Dấu hiệu sớm (8 tệp): **amilong bị định tuyến 0,88**, vì micro xa thật bị coi là vang. G3 phải chặn vu oan amilong / ICSI.
- Hàng đợi còn: `10_k02_vang_c_rtcham` → `30_k02_vang_d_rt`, `30_k02_vang_k2`; `60_k02_vang_*` sẽ tự thoát rc 0.
