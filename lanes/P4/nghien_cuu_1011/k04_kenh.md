# k04_kenh — T4.5 kênh ứng dụng (Zalo / gọi ghi lại / VoLTE / WhatsApp): chưng cất kênh trên nền FT-4v

10/11/2026 · lane P4 · khoá `k04_kenh`. Mã: `experts/P4/n1011/k04_kenh/`. Cache: `experts/P4/cache/n1011_k04_kenh/`. Kết quả job: `experts/P4/dem/N1011_K04_KENH.md`.

## 1. Chẩn đoán (bằng chứng, số có sẵn)

**Số nền vft4v, `p4_dieukien_kenh` (× gốc, n = 120 / ô; `DIEU_KIEN_vft4v*_p4_dieukien_kenh.md`)** — seed 0 / seed 1:

| ô | vi thay | vi chèn | vi xoá | en thay | en chèn | en xoá |
|---|---|---|---|---|---|---|
| gốc (đếm) | 62 · 62 | 72 · 67 | **16 · 10** | 93 · 94 | 109 · 106 | 29 · 36 |
| zalo (NS2 + AGC → AAC 32) | 0,42 · 0,42 | 0,43 · 0,45 | 0,31 · 0,40 | 0,62 · 0,60 | 0,64 · 0,65 | **0,21 · 0,31** |
| gọi ghi lại (NS2 + AGC → Opus 24 → mất gói 2 % → AAC 64) | 0,44 · 0,45 | 0,53 · 0,49 | 0,50 · 0,70 | 0,74 · 0,69 | 0,72 · 0,71 | 0,41 · 0,33 |
| VoLTE (NS1 → AMR-WB 12,65 → AAC 128) | 0,52 · 0,48 | 0,62 · 0,58 | 0,50 · 0,70 | 0,69 · 0,66 | 0,70 · 0,67 | 0,55 · 0,50 |
| WhatsApp (HPF 80 → Opus 16, **không NS**) | 0,76 · 0,71 | 0,74 · 0,70 | 0,50 · 1,00 | 0,84 · 0,84 | 0,83 · 0,82 | 0,79 · 0,89 |
| AMR-WB 12,65 đơn | 0,68 · 0,61 | 0,71 · 0,63 | 0,56 · 0,70 | 0,84 · 0,84 | 0,76 · 0,80 | 0,66 · 0,58 |

Đọc:
- **Lỗ = vi ghép (thay + chèn) ở 3 ô có WebRTC NS (×0,42–0,62), en xoá ở cả 3 (×0,21–0,55).** WhatsApp (cùng Opus, không NS) và AMR-WB đơn đều đạt → bước hại nhất là NS (+ AGC), khớp h07 / brief 09/11 (NS 2 + AGC ×0,55).
- **vi xoá: gốc chỉ 16 / 10 mối bắt được** → × của vi xoá là nhiễu (1 mối = ±0,06–0,10). Không chọn được gì trên ô này; chỉ báo.
- h07 §1b–1c: phần mất nằm ở **điểm XLS-R (p6 / thành viên FT)**, tầng verify không bù được. vft4v thay FT-2 bằng FT-4v trong fuse1 → đòn bẩy vẫn là thành viên FT.
- **Mới (đọc mã, 10/11):** tập học FT hiện tại ĐÃ chứa ≈ 46 % tệp natvi / naten qua đúng 4 cấu hình app (`D.CFGS` = goc + 4 `app_*`, 1 600 / 1 070 tệp mỗi cấu hình). Tức mọi FT (FT-2, ft3d, FT-4v) đã học **CE trên mẫu kênh độc lập** mà vẫn ×0,4 → thêm dữ liệu kênh thuần CE không đủ (đúng tiên đoán h07 §3). Trong FT-4v, với tệp `app_*` thì **thầy ft3d cũng nghe bản kênh** → chưa bao giờ có tín hiệu «bản kênh phải cho cùng điểm như bản sạch».

Lượng cần: h07 p7 — muốn mọi ô ≥ ×0,6 cần xoá ≈ 75 % độ dịch logit tại mối (r ≥ 0,75); r ≈ 0,5 đưa gọi / VoLTE en xoá lên ≈ 0,55, zalo ≈ 0,41 / 0,52.

## 2. Ý tưởng, xếp hạng

1. **K1 — chưng cất kênh ghép đôi trên nền FT-4v (chọn, đã xếp job).** Trò khởi tạo từ `ft4v` (giữ khả năng vang), thầy `ft3d` **nghe bản sạch**, trò nghe **bản kênh tự mô phỏng** của cùng tệp, cùng cửa sổ: loss = CE(trò(sạch)) + KL(thầy(sạch) ‖ trò(kênh)). Kiểu vang / vang_on của FT-4v giữ cho phần còn lại của lô. Cùng kiến trúc LoRA r16 12 tầng → **thay FT-4v trong fuse1, RTF +0**.
2. K2 — như K1 nhưng cặp lấy từ `app_*` có sẵn trong natvi / naten (cùng toán tử bộ chấm, khác tệp nguồn). Rẻ hơn (không phải sinh), nhưng là chính toán tử của bộ chấm → nguy cơ quá khớp toán tử; đề bài yêu cầu mô phỏng riêng → **không làm**, chỉ dùng cặp này làm **dev của cổng** (không học).
3. K3 — curriculum NS (tăng dần mức NS 1 → 3) / loss L2 ẩn tầng L9: chỉ nếu K1 hoà ở cổng.
4. Đóng (h07): NS-chuẩn hoá ở tầng verify, đặc trưng tay mới, vết AGC làm dấu mối, trọng số ensemble theo kênh.

## 3. Cơ chế và bằng chứng

- Bằng chứng (h07 1c): đổi lại **10 cột p6 của bản gốc** vào HGB trên bản kênh phục hồi gần đủ AUC (zalo en 0,57 → 0,86). Đặc trưng tay không phục hồi gì. → cần p6 bất biến kênh.
- Bằng chứng (FT-4v): chưng cất «thầy khô → trò vang» đã cho vft4v 7a vi 0,698 (fcombo 0,622) mà vang chỉ nhích → chưng cất ghép đôi **không phá điểm sạch** với LoRA r16 + CE sạch.
- Suy đoán: KL ghép đôi ép logit tại mối của bản kênh về logit bản sạch của thầy → r > 0. Tài liệu cùng họ: Wav2code / HuBERT-VIC (cặp sạch ↔ hỏng trên SSL), Kuhlmann+ 2026 (nhất quán cấp khung). Chưa có bài nào đo định vị ghép / xoá dưới WebRTC NS / AGC.

**Ngân hàng kênh học (`kenh_k04.py`) — khác tham số bộ chấm (selftest kiểm):**

| bước | bộ chấm `v6.phone.channels` | k04 (tập học) |
|---|---|---|
| ồn trước NS | không | 50 %: ồn màu 1/f^b, b ~ U(0, 2), 15–35 dB (không dùng tệp MUSAN của on10 / on25) |
| WebRTC NS | mức 2 (+ AGC) hoặc 1 | 85 %: mức **1 hoặc 3** (không bao giờ 2), AGC 60 %; 15 %: HPF 100–200 Hz |
| kiểu tin nhắn | AAC 32 @ 16 k | AAC 20 / 24 / 40 / 48 @ 16 k |
| kiểu gọi app | Opus voip 24, mất gói 2 %, AAC 64 @ 44,1 k | Opus voip 12 / 20 / 32, mất gói 0,5–5 %, 70 % AAC 48 / 96 @ 44,1 k |
| kiểu VoLTE | AMR-WB 12,65 → AAC 128 | AMR-WB 8,85 / 15,85 / 23,85 → 70 % AAC 64 / 96 |
| kiểu WhatsApp | HPF 80 → Opus voip 16 | Opus voip 12 / 20 / 32 |
| RNG | crc32(id) % 2³¹ | crc32(id) ^ 0x04 |

Sinh trước 1 bản kênh / tệp cho 5 350 tệp gốc natvi / naten (ghép / xoá / nguyen_ban / da_, mọi fold; fold k chỉ đọc bản của tệp fold ≠ k). Smoke 4 tệp: ≈ 1,5 s / tệp, 250 KB FLAC.

**Học (`ft4k.py`, bản chép ft4.py):** khởi tạo `ft_ft4v_f<k>.pt`, `--thay ft3d`, 12 tầng LoRA r16, **2 epoch**, lr 1e-4 (đầu 3e-4), OneCycle. Tệp có bản kênh: xác suất 0,8 trò nghe bản kênh, còn lại vang / vang_on (rir_bank_day, như FT-4v). Ước 35 % tệp học có bản kênh → ≈ 28 % mẫu là kênh, 72 % vang (giữ vang FT-4v).

## 4. Khác gì các hướng đã đóng

| hướng | khác |
|---|---|
| FT-2 / D′ (CE trên dữ liệu kênh) | ở đây có **cặp** sạch ↔ kênh cùng cửa sổ, thầy nghe sạch; FT-2 / ft3d / FT-4v đã học CE trên 46 % tệp app_* mà vẫn ×0,4 |
| FT-4 (nhất quán tự thân, kiểu ns2agc nhẹ 20 %) | thầy là ft3d đông băng (không tự thầy), ngân hàng NS + codec + mất gói đầy đủ, ghép đôi trên tệp gốc thật |
| FT-4v | cùng khung chưng cất, thêm trục kênh, khởi tạo từ chính FT-4v |
| NS-chuẩn hoá / khử vang trước detector | không có tiền xử lý lúc suy luận |
| tầng verify (kcombo, m1, z, S1, S3) | sửa ở thành viên FT, nơi h07 chỉ ra thông tin mất |

## 5. Kế hoạch — job đã xếp (`experts/P4/dem/hang/cho/`)

| job | việc | GPU | ETA |
|---|---|---|---|
| `00_k04_kenh_smoke` | selftest ngân hàng; sinh 8 bản kênh đúng id tập học lấy mẫu; học 1 epoch K04_LIMIT=120 (tag `k04smoke`, khởi tạo ft4v); cổng `--limit 6`; chambo nạp ckpt | 5,2 GB | 6 phút |
| `10_k04_kenh_a_sinh` | sinh 5 350 bản kênh, 1 nhân CPU, tiếp tục được (DEP smoke xanh) | — | ~100 phút |
| `10_k04_kenh_b_cong` | học `k04kenh` fold 0 → `cong_k04.py` so với ft4v; ĐẠT → tự xếp `50_k04_kenh_f0` (eval + chambo) + `50_k04_kenh_f1..f4` + `30_k04_kenh_cham`; TRƯỢT → ghi CONTEXT, dừng | 5,2 GB | ~80 phút |
| `50_k04_kenh_f1..f4` (tự xếp) | học 2 epoch + eval + chambo 17 bộ | 5,2 GB | ~85 phút / fold |
| `30_k04_kenh_cham` (tự xếp, DEP 5 fold) | `ft3_ghep` → `cham_bo_moi --ban k04vk --p6-tron k04kenh --jobs 1` → `ghep_thu` 3 dòng @ f03 0,2 / 0,4 / 1 % (dải đuôi, cả vft4v) → `do_dieu_kien` p4_dieukien + p4_dieukien_kenh → `N1011_K04_KENH.md` + tự ghi CONTEXT | — | ~90 phút |

**Tổng GPU ≈ 6,5–7 GPU-giờ** (cổng ≈ 1,3; 4 fold ≈ 5,1; eval + chambo fold 0 ≈ 0,5). Dưới trần 8.

**Cổng fold 0 (`cong_k04.py`, luật cố định trước khi chạy):**
- dev = 1 688 tệp gốc natvi / naten fold 0 **ngoài 952 nguồn của p4_dieukien / p4_dieukien_kenh**, 1 884 bản `app_*` có sẵn của chúng (cặp, không học); vang dev = bản gốc qua `rir_bank.npz` (KHÔNG phải rir_bank_day mà FT-4v / k04 học).
- Đỉnh mối = max cột trong ±0,1 s quanh mốc; ngưỡng = phân vị 98 % max-tệp trên âm (nguyen_ban* gốc + app), riêng từng mô hình.
- ĐẠT khi đủ cả ba:
  1. tỉ lệ TPR(app khó: zalo / gọi / VoLTE) / TPR(gốc) trên cùng cặp, ở 3 ô đích (vi ghép, vi xoá, en xoá): **Δ trung bình so với ft4v ≥ +0,08, không ô nào lùi > 0,05**;
  2. TPR gốc mỗi ô (vi / en × ghép / xoá) ≥ ft4v − 1 SE;
  3. TPR vang (rir_bank) mỗi ngôn ngữ ≥ ft4v − 1 SE.
- Báo kèm r = 1 − Δlogit_k04 / Δlogit_ft4v (h07).

**Cổng B (5 fold, do job 30_ ghi, người / Claude chính đọc):** thay được FT-4v khi 7a / 7b (b)(b1) @ 0,4 % không dưới vft4v quá nhiễu (±0,015) ở cả dải 0,2 / 1 %, vu oan (b) ≤ +1 tệp, T4.5 vang03 không dưới vft4v, và T4.5 kênh: ≥ 4 / 6 ô hụt (zalo / gọi / VoLTE × vi ghép, en xoá) đạt ×0,6 hoặc trung bình × tăng ≥ +0,10. Một seed → cần seed 2 trước khi nhận (§3 BRIEF), ngoài ngân sách đợt này.

## 6. Ước lượng và rủi ro

- Trần (h07 p7 r = 1): ×0,84–0,97. **Kịch bản giữa (r ≈ 0,4–0,5):** vi ghép zalo / gọi / VoLTE ×0,42–0,62 → ≈ 0,50–0,68; en xoá ≈ 0,40–0,60. Ước: P(cổng fold 0 đạt) ≈ 45 %; P(≥ 4 / 6 ô ×0,6 sau 5 fold) ≈ 20–25 %; 7a / 7b sạch ±0,01 (CE sạch + khởi tạo FT-4v).
- Rủi ro:
  - **2 epoch có thể ít** (trò chỉ thấy mỗi bản kênh ≈ 1,6 lần). Nếu cổng hoà mà r > 0 rõ: tăng lên 4 epoch (≈ +2,5 GPU-giờ) — quyết định của Claude chính.
  - Quên vang: 72 % mẫu vẫn là vang và khởi tạo FT-4v; cổng (3) kiểm trên ngân hàng RIR khác.
  - Quá khớp toán tử: NS mức 2 và các bitrate của bộ chấm không xuất hiện trong ngân hàng học; nhưng cùng thư viện WebRTC / ffmpeg → lãi T4.5 có thể lớn hơn lãi ngoài đời.
  - n ≈ 120 mỗi ô, vi xoá gốc 10–16 mối: chỉ phân giải bước ≥ 0,2.
  - Bản kênh chỉ có cho 35 % tệp học (nen_* / giong_* / doi_giong không sinh, để rút 1,5 h CPU).

## 7. Smoke (10/11 22:09, `hang/log/00_k04_kenh_smoke.log`, rc 0)
- Lần 1 lỗi (OneCycle chia 0 khi 10 bước) → smoke tăng K04_LIMIT 40 → 120; mã không đổi.
- Lần 2 xanh: selftest ngân hàng đạt; 11 bản kênh, dài khớp, trễ còn lại 0 đến −5 mẫu (≤ 0,3 ms); học 30 bước với `{'vang': 75, 'vang_on': 32, 'kenh': 11}`; cổng chạy hết (dev rút gọn 12 tệp, TRƯỢT như dự kiến vì thiếu ô); chambo nạp ckpt k04 được.

## 8. Seed 2 (Long yêu cầu 10/11, ngoài ngân sách ≈ +7 GPU-giờ)
- Tag `k04ks1`: FT3_SEED=1, trò khởi tạo **ft4vs1** (FT-4v seed 1) → hai chuỗi độc lập. Mã: `run_k04s1_fold.sh`, `run_k04s1_cham.sh`, `tong2seed.py` (selftest đạt).
- Job (không sửa `10_k04_kenh_b_cong`; nhận kết quả cổng bằng `xong/` hoặc `loi/` của job đó cộng dòng «Cổng: ĐẠT» trong `cache/n1011_k04_kenh/cong.log`):
  - `60_k04ks1_a_don`: CPU. Cổng không ĐẠT thì xoá các job 60_k04ks1 còn chờ, rc 0.
  - `60_k04ks1_f0..f4`: GPU 5400 MiB (FT_MEM_FRAC 0,45 ≈ 4,9 GB + ngữ cảnh), 85 phút mỗi fold. Tự thoát 0 nếu cổng không ĐẠT.
  - `60_k04ks1_z_cham`: CPU, chờ đủ 5 fold seed 2 và `30_k04_kenh_cham`. Chấm 3 dòng @ 0,2 / 0,4 / 1 % cho vft4v / vft4vs1 / k04vk / k04vks1, cộng T4.5, rồi ghi **bảng trung bình 2 seed** (nền so với k04) vào `N1011_K04_KENH.md` và tự ghi CONTEXT.
