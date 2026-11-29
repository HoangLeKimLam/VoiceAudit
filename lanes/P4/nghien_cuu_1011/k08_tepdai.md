# k08_tepdai — T4.6 tệp dài (1–10 phút), đích ≥ 0,6

*10/11/2026 22:30 · lane P4 · đợt 1011. Số «đo» dưới đây lấy từ job `00_k08_tepdai_smoke` (log `experts/P4/dem/hang/log/00_k08_tepdai_smoke.log`, CPU). Kết quả chuỗi job sẽ ghi vào `experts/P4/dem/N1011_K08_TEPDAI.md`. Mã ở `experts/P4/n1011/k08_tepdai/` (`k08.py`, `chambo_k08.py`).*

Thước: `do_tep_dai.dem_tep`. Ngân sách Q = 0,5 %, ngưỡng đặt trên tệp thật **ngắn** natvi / naten ở fold khác, không lencal. Giải mã v1 (`decode_file`). (b) = bỏ VSS khỏi tệp thật đặt ngưỡng; đây là thước chính của vi. Không tệp natvi / naten nào dài hơn 30 s (0 / 9010), nên mọi luật «chỉ tệp > 30 s» **không đổi** 3 dòng, 7a hay 7b.

## 1. Chẩn đoán trên vft4v (đo, smoke)

| vft4v | ghép | xoá | vu oan tệp thật dài |
|---|---|---|---|
| dev vi (a) | 7 / 102 = 7 % | 0 / 50 | 0 / 52 |
| **dev vi (b)** | **19 / 102 = 19 %** [12, 27] | **2 / 50 = 4 %** | 2 / 52 |
| dev en | 28 / 38 = 74 % | 0 / 19 | 3 / 19 |
| amilong, fold 4 (46 / 80 tệp) | 24 / 35 = 69 % | 3 / 37 | **10 / 12** |
| **amilong, fold 0–3** | **6 / 19 = 32 %** | **0 / 16** | 4 / 13 |

So với verify_v1 (fcombo (b) 17 % / 6 %): vft4v **không đổi T4.6**, ghép +2 tệp, xoá −1, đều trong nhiễu.

- **Ngưỡng ghép en fold 4 = 0,271**, các fold khác 0,61–0,63. Chính ngưỡng này cho amilong fold 4 «bắt» 69 % nhưng vu oan 10 / 12. Lỗi đo h08 §1.4 vẫn còn trên vft4v. Đo bằng ngưỡng en **trung vị 5 fold** (sửa cách báo, không đổi chỉ tiêu; smoke2): amilong ghép 25 / 54 = 46 %, xoá 2 / 53, nhưng vu oan **10 / 25 = 40 %**. Vậy kể cả ở ngưỡng bình thường, tệp họp micro xa vẫn vu oan nặng.
- **Đề cử không phải lỗ ở vi / en.** Mối ghép có ứng viên verify trong ±0,1 s: vi 89 %, en 99 %. Mối xoá: vi 96 %, en 89 %. amilong mất nhiều hơn (72 % / 64 %).
- **Lỗ là mức điểm.** Ngưỡng vi (b) ghép / xoá ≈ 0,86–0,89 / 0,82–0,85. Mối là đỉnh top-1 của chính tệp chỉ ở 36 % (ghép, tính theo mối) và 54 % (xoá). Khớp h08: bậc khó (fade 10–50 ms, cắt ở khe từ) cộng lệch miền YouTube.

**Kết luận chẩn đoán:** khoảng cách tới 0,6 ở vi là ≈ 40 điểm ghép và ≈ 56 điểm xoá. Luật giải mã, theo h08, chỉ chạm được vài điểm. Đích 0,6 ở vi **không** đạt được bằng giải mã. Phải nâng điểm ở bậc khó và đúng miền (h01 / h02 / h09, k05). Đây là bằng chứng, không phải lời đề xuất hạ chỉ tiêu.

## 2. Ý tưởng, xếp hạng (chỉ giải mã / ngưỡng, đúng đề Việc 2)

| # | ý | cơ chế | trạng thái |
|---|---|---|---|
| R1 | **«đơn HOẶC cặp»** cho tệp > 30 s: đơn ở Q − q2, cặp (min h hai đỉnh ghép cách nhau 0,3–5 s) ở q2 | ghép có 2 mép. Max cặp của tệp thật thấp hơn hẳn max đơn, nên đa phép thử hiệu dụng nhỏ hơn | xếp job; q2 chọn trên tập học |
| R2 | **dịch ngưỡng tệp dài** dg (ghép), dx (xoá) theo logit, kiểm vu oan trên **tệp thật dài của tập học** | chọn điểm trên đường bắt / vu oan tệp dài, thay vì kế thừa nguyên điểm của tệp ngắn. Kết hợp R1 thì cho phép «chặt đơn, thêm cặp» | xếp job (cùng lưới) |
| R3 | **đề cử 16 / 16 s** cho tệp > 30 s (verify chấm gấp đôi ứng viên) | amilong mất 28–36 % mối ngay ở đề cử. vi mất 11 % mối ghép | xếp job; một lượt verify, rồi tách lại bản v1 bằng `ve_k8` |
| ✘ | đổi kiểu đỉnh ghép lẻ (không có cặp) thành xoá | dev vi chỉ 2 / 50 mối xoá có cột ghép vượt ngưỡng mà cột xoá thì không | bỏ: trần +2 tệp; phát cả hai loại tại cùng chỗ là lách thước |
| ✘ | lencal / ngưỡng theo n_eff | chỉ nâng ngưỡng nên tỉ lệ bắt giảm (§19.2: en 71 → 16 %) | đã đóng |

## 3. Cơ chế và bằng chứng
- R1: h08 §4.1. Ngưỡng đặt ngoài mẫu (tệp ngắn (b)), fcombo dev vi 17 → 24 %, en 71 → 84 %, vu oan +1. KENH_CAP.md lặp lại: vi 17 → 24, en 27 → 32, nhưng vu oan +1–2 / bộ và amilong −1…−3, nên **chưa** làm mặc định. Điểm mới lần này: (i) nền vft4v; (ii) **chọn q2 trên `p4_hoc_tepdai_vi`** (60 tệp thật + 529 tệp sửa, 8 kênh YouTube vi **khác** dev), không chọn trên dev; (iii) cho phép kết hợp với dg > 0 để giữ vu oan.
- R2: h08 §1.2 đo tỉ lệ vượt ngưỡng theo giây của tệp dài vi / en bằng tệp ngắn (0,06–0,09 so với 0,07 %/s). Vậy dịch ngưỡng không có «lãi miễn phí», chỉ trượt dọc đường ROC. Có R2 trong lưới để biết R1 có **trội** đường ROC đó hay không: R1 tốt hơn dg < 0 ở cùng mức vu oan thì mới là lãi thật.
- R3: đo đề cử ở §1. Ứng viên thêm là đỉnh p6 thấp hơn, nên lãi kỳ vọng nhỏ ở vi và có ý nghĩa ở amilong (micro xa). HGB chấm từng ứng viên độc lập, nên bản k8 lấy ra từ bản k16 bằng mặt nạ ứng viên v1. Job tự kiểm lại: `ve_k8(k16)` phải tái lập `vft4v_<bo>` đã có (in max |d|).

## 4. Khác gì các hướng đã đóng
- Giải mã cặp **bắt buộc** (§19.2) bị bác. R1 là **HỢP** với ngân sách chia đôi, chỉ áp cho tệp > 30 s, nên tệp ngắn không đổi.
- A2 kênh cặp B (cột 4, khoá trước trên t5) không giúp tệp dài (vi 17 → 15). Ở đây dùng điểm A (min h), q2 chọn trên tập học riêng.
- lencal chỉ nâng ngưỡng. R2 là dịch hai chiều, kiểm bằng tệp thật dài **của tập học**, không chỉnh theo bộ báo (luật cứng 2).

## 5. Kế hoạch: job đã xếp (`experts/P4/dem/hang/cho/`)
| job | phụ thuộc | GPU | ETA | việc |
|---|---|---|---|---|
| `00_k08_tepdai_smoke` | — | 3500 MiB | 5′ | **xanh** (rc 0): selftest, viec1 nhanh, chambo 2 tệp, đặc trưng verify 1 tệp |
| `00_k08_tepdai_smoke2` | — | 3500 MiB | 5′ | **xanh** (rc 0): như trên, sau khi thêm R3 (kiểm đặc trưng k16 ⊇ k8) và dòng amilong trung vị |
| `10_k08_tepdai_viec1` | smoke2 | 0 | 4′ | Việc 1 đủ: fcombo / vft4v / vft4vs1 × (a) / (b) × 3 bộ, amilong theo fold và trung vị, đề cử |
| `30_k08_tepdai_hoc` | smoke2 | 3500 MiB (≈ 5′ GPU) | 90′ | chambo ft2 / ft4v trên tập học (cache riêng) → fu_ft4v → `cham_bo_moi --p6-tron ft4v` (thư mục OOF gương, `file_feats` k16, `--jobs 1`) trên tập học và 3 bộ dev → `k08_tepdai_vft4vk16_*.pkl` và `k08_tepdai_vft4v_p4_hoc_tepdai_vi.pkl` |
| `10_k08_tepdai_cong` | hoc + viec1 | 0 | 8′ | **chọn** trên tập học: lưới 2 × 75 (đề cử k8 / k16 × q2 {0; 0,10; 0,15; 0,25; 0,35 %} × dg {−1…+1} × dx {−1; −0,5; 0}). Ràng buộc: vu oan tệp thật dài của tập học ≤ v1. Mục tiêu: số ca ghép + xoá bắt. Rồi **áp một lần** lên dev vi / en / amilong × vft4v / vft4vs1 → cổng → tự ghi CONTEXT |
| `30_k08_tepdai_s1k16` | do cổng tự tạo | 0 | 70′ | chỉ khi cổng chọn k16: chấm vft4vs1 k16 trên dev (seed 1), rồi chạy lại `ap` |

**Cổng (khoá trước):** cả vft4v lẫn vft4vs1 đều phải có dev vi ghép **+≥ 5 điểm**, vu oan tăng **≤ 1 tệp mỗi bộ**, dev en ghép không giảm. Gốc so sánh là v1 (đề cử k8) của cùng seed. Không cần job 50_, vì không có học.

**Tổng GPU:** ≈ 0,2 GPU-giờ (chỉ chambo). CPU: ≈ 2–3 giờ, 1 luồng. Không đụng tệp có sẵn: chambo, `ft3_ghep.ghep`, `cham_bo_moi.main` đều gọi lại qua bản chép hoặc vá trong tiến trình (`C.OOF_DIR` → `experts/P4/cache/n1011_k08_tepdai/oof`, `bang_mophong` tắt). RTF: R1 / R2 ≈ 0. R3 gấp đôi số ứng viên verify chỉ ở tệp > 30 s, mỗi ứng viên là STFT ±0,3 s + HGB, nên ≪ 0,01.

## 6. Ước lượng tăng điểm và rủi ro
| | dev vi ghép | dev vi xoá | dev en ghép | amilong (fold 0–3) |
|---|---|---|---|---|
| vft4v v1 | 0,19 | 0,04 | 0,74 | 0,32 / 0,00 |
| R1 (+R2), suy từ h08 / KENH_CAP | +0,04…+0,07 | 0 | +0,05…+0,10 | ≈ 0 |
| R3 | 0…+0,03 | 0…+0,02 | 0 | +0,03…+0,10 (suy đoán) |
| trần thực tế tổng | **≈ 0,25–0,28** (M1 0,25) | **≈ 0,04–0,06** (M1 0,10 ✘) | ≈ 0,80 | |

Rủi ro:
- (1) n nhỏ: CI ±8 điểm, 1 tệp vu oan = 2–5 điểm, nên cổng có thể trượt vì nhiễu.
- (2) Tập học là YouTube vi tới 2 phút. Tệp 10 phút có đa phép thử cặp lớn hơn, nên phải kiểm trên bộ 1–10 phút chính thức của P0.
- (3) Chỉ có tập học vi; en nhận cấu hình chọn từ vi.
- (4) Nội dung đã biên tập (VSS / YODAS2) có cặp vết cắt thật, nên R1 có thể «bắt» hậu kỳ thật. Phải báo riêng dòng (c) trước khi gộp.

**Việc nên làm tiếp (ngoài khoá này):** I3 của h08, tức chấm lại cửa sổ 8 s căn giữa ứng viên (n = 10: +1,1 logit, 1,7σ), là hướng duy nhất có tiềm năng ≥ +0,1 ở vi. Cần pilot ≥ 40 mối có hiệu chuẩn. Muốn tới 0,6 phải giải bậc khó (k05, k09).
