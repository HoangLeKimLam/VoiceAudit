# k10_nguong — 7a ghép vi (b) 0,698 → 0,80: đuôi điểm tệp thật + gộp OOF 0 GPU

> Agent k10, 10/11/2026 22:00–. Số **[đo]** = tự tính từ meta + OOF có sẵn (CPU, 1 luồng, `experts/P4/n1011/k10_nguong/duoi.py`), không phải số chính thức. Số chính thức sẽ do job ghi vào `experts/P4/dem/N1011_K10_NGUONG.md`. Không nghe tệp, không đụng VSS/bộ nghe/lockbox/`p4_suatay_claude`.

**Smoke 22:5x (log `experts/P4/dem/hang/log/00_k10_nguong_smoke.log`, rc 0):** `danh_gia` tái tạo **đúng** vft4v @ 0,4 %: vi (b) 0,698 / 0,347, vu oan 6/570; en (b1) 0,853 / 0,368. Một lần đo mất 3 s (Ctx9 nạp 2 s). Thử z:A0+A1 tại riêng 0,4 % cho vi 0,670 / 0,300, vu oan 7 (một điểm, chưa phải dải; cấu hình không đổi). YODAS2: vft4v báo 7/135 = 5,2 % cửa sổ ở ngưỡng (b).

## 1. Chẩn đoán (Việc 1, trên vft4v)

**Ngưỡng ghép @ 0,4 % (p99,6 max tệp thật cùng ngôn ngữ, fold khác)** [đo]:

| OOF | vi (b) f0…f4 | en f0…f4 | top-10 tệp thật vi trùng vft4v |
|---|---|---|---|
| vft4v | 0,898 0,892 0,898 0,864 0,884 | 0,639 0,638 0,640 0,642 **0,278** | 10/10 |
| vft4vs1 | 0,927 0,925 0,927 0,832 0,902 | 0,805 0,783 0,795 0,816 0,395 | 6/10 |
| vft4soup | 0,920 0,877 0,884 0,877 0,919 | 0,602 0,592 0,596 0,604 0,323 | 6/10 |
| vft4w | 0,919 0,917 0,907 0,903 0,930 | 0,663 … 0,676, f4 0,283 | 7/10 |
| t2n | 0,847 0,820 0,844 0,775 0,812 | 0,586 … 0,722 | 6/10 |
| fcombo | 0,909 0,893 0,908 0,788 0,781 | 0,658 … 0,674, f4 0,406 | 5/10 |

**Ai giữ ngưỡng vi** (581 tệp thật (b): celeb 270, vox 111, vsasv bonafide 200) [đo]:
- 15 tệp có max ghép > 0,6: celeb 6, vox 3, vsasv 6. Bỏ N tệp cao nhất khỏi tập đặt ngưỡng → ngưỡng tb 0,887 (N 0) / 0,799 (5) / 0,739 (8) / **0,697 (10)** / 0,439 (15).
- **Dồn theo người nói**: 15 tệp thuộc 10 người; 4 người giữ 10 tệp (vox:id00037 ×3, vsasv:id00001 ×3, vsasv:id00003 ×2, celeb:id00903 ×2). Vì fold chia theo người nên cả cụm rơi một fold.
- **Dồn theo fold**: fold 4 có 8/15 tệp đuôi trên 145 tệp (fold khác 1–3). Ngưỡng fold 0–3 do tệp fold 4 giữ (0353 celeb 0,965; ba tệp vox:id00037; ba tệp vsasv:id00001). Ngưỡng fold 4 do 0475 (celeb, f3), vsasv_0179 (f3), vsasv_0113 (f0) giữ. en có hiện tượng ngược lại: 3/4 tệp en > 0,6 nằm ở fold 4, nên ngưỡng en fold 4 chỉ 0,28.
- **Ổn định qua mô hình**: tệp số 1 (0353) đứng hạng 6/5/5/1/2 ở năm OOF còn lại; top-10 trùng 5–7/10. Nên trộn OOF chỉ gỡ được phần đuôi riêng của từng thành viên, không gỡ được lõi đuôi chung.
- **Loại khung (chỉ meta + điểm)**:
  - Đỉnh nằm giữa tệp (15–86 % độ dài, trung vị 48 %), không ở mép.
  - fuse1 khử ồn / đổi giọng / spl / ttsr tại đỉnh ≈ 0. Chỉ kênh ghép bắn; max xoá ≤ 0,23 ở 13/15 tệp.
  - Cảnh báo K1: 15/15 tệp có «SNR < 10 dB» hoặc «quá ít khoảng lặng». Nhưng **tỉ lệ nền là 556/581 = 96 %**, nên đây không phải dấu hiệu riêng (nền / nhạc liên tục là đặc trưng chung của tư liệu YouTube vi; h03 §1.5).
  - Nhiều người nói (K1): 2/15 so với 34/581 (13 % so với 6 %), n quá nhỏ.
  - Độ dài trung vị 7,6 s so với 7,2 s: không khác.
  - Theo h03 §1.4 (đo bằng wav, không phải tôi đo lại): đỉnh đuôi có nhảy mức trung vị 6,9 dB, còn mối ghép bắt được 2,9 dB.
- **Nguồn đã biên tập?** Cả ba nguồn đều gốc YouTube: celeb / vox theo tên shard, vsasv bonafide theo mô tả VLSP. Cụm theo người nói / bản ghi khớp giả thuyết «vết hậu kỳ của từng video». Không nghe thì **không chốt được từng tệp**; đây là suy đoán.
- **Lợi tối đa nếu gỡ đuôi** [đo thô, kênh ghép vft4v ±0,1 s quanh mép, 1 444 mối ghép vi (b)]: tỉ lệ mối ≥ 0,89 / 0,80 / 0,70 / 0,64 là 35,5 / 39,0 / 42,3 / 44,2 %. Hạ ngưỡng về mức en (0,64) thì recall tăng ×1,25, khớp ước tính «≈ 15 điểm R» của h03. Số chính thức của trần này («bỏ N tệp đuôi khỏi tập đặt ngưỡng») do job cổng ghi (`diag_dau`).

**Kết luận chẩn đoán:**
- Lỗ ≈ 15 điểm R nằm ở khoảng 10 tệp / 4–6 người YouTube.
- Đuôi chung cho mọi verify, kể cả verify đã học ~300 tệp thật **VSS** (YouTube vi đã biên tập) làm âm. Nghĩa là âm cùng miền đã có trong tập học mà đuôi vẫn còn.
- Thông tin để tách đỉnh đuôi khỏi mối ghép không nằm trong 44 cột verify (h02 §1, AUC âm khó ≈ 0,50).

## 2. Ý tưởng, xếp hạng

| # | ý tưởng | cơ chế | chi phí | đánh giá |
|---|---|---|---|---|
| 1 | **Gộp OOF verify theo đuôi (Việc 3)**: trung bình logit (m) hoặc **trung bình logit dịch theo ngưỡng riêng từng thành viên** (z: trừ logit(p99,6 tệp thật vi fold khác) của mỗi thành viên rồi mới trung bình), chỉ cho tệp vi | đuôi trùng 5–7/10 ⇒ tệp chỉ cao ở một thành viên bị kéo xuống; mối thật cao ở cả hai (tương quan 0,89–0,91). z cân đuôi các thành viên (vft4vs1 0,93 so với t2n 0,82) để không thành viên nào lấn | 0 GPU, ~1 h CPU | **làm**, cổng dải đuôi + 2 seed |
| 2 | **Âm khó đúng miền vi cho verify (Việc 2)**: verify kiểu vft4v + học thêm tệp thật YODAS2 vi (CC BY 3.0, 135 cửa sổ / 27 video, OOF theo fold người nói) + trọng số ×3 cho ứng viên ghép của mọi tệp thật vi | âm cùng kiểu «YouTube vi đã biên tập» | 0 GPU, 2 × ~40 phút CPU | **chỉ cổng** — prior âm (xem §4) |
| 3 | FT-4v học thêm âm YouTube vi (`FT3_THEM`) | như 2 nhưng ở tầng FT | 5 fold ≈ 8–10 GPU-giờ | **không làm**: vượt ngân sách; FT-4v đã học natvi gồm VSS; pilot 1 fold nằm dưới sàn phân giải |
| 4 | Ngưỡng ước lượng theo cụm người nói (mỗi người ≤ 1 tệp) | đuôi dồn 4 người | 0 | **không đề xuất** (đổi thước, nới vu oan) — chỉ ghi để P0 biết: n hiệu dụng của ngưỡng vi ≈ số người, không phải số tệp |

## 3. Cơ chế và bằng chứng cho ý 1
- Đuôi các thành viên khác nhau một phần: top-10 trùng 5/10 (fcombo), 6/10 (vft4vs1, soup, t2n), 7/10 (vft4w).
- h10 §1.6: một chồng «soup~» cho AUC bằng vfdt5 và dải đuôi không kém. Ensemble giúp kênh xoá nhiều hơn kênh ghép.
- Rủi ro: trộn với thành viên yếu (fcombo 0,622) làm loãng mối. Dịch z dùng ngưỡng ngoài mẫu (fold khác) nên không rò rỉ. Ở sản phẩm, dịch z là hằng số theo (thành viên, ngôn ngữ).
- RTF: bản trộn chỉ chạy trên tệp vi, tối đa 2 chồng FT mỗi tệp (p6 + 1 chồng thêm). Hai bản verify cùng một FT thì +0. Bảng `MEM` trong `danh_gia.py` ghi chồng của từng thành viên, có assert.

## 4. Khác gì các hướng đã đóng
- **vfdt5 / t5 / ensemble-as-features** (#58): đặc trưng nhiều thành viên vào HGB, 4 chồng ⇒ không nộp được. Ở đây trộn ở **đầu ra** với ≤ 1 chồng thêm, chọn trên dải đuôi chứ không trên 0,4 %.
- **soup** (#114): trộn trọng số. Ở đây trộn đầu ra hai verify, kể cả hai seed của cùng công thức. Soup / S6 là **thành viên** trong lưới.
- **E6b** (#67, en): âm EDACC / VoxPopuli không hạ vu oan. vfdt5am vi (b) 7a +0,011 (nhiễu).
- **tvcombo** (#21.1): tập học tệp dài YouTube vi (thật + sửa) làm vi (b) 7a 0,644 → 0,600.
- **h02 ý 2**: trọng số âm ×10 / MIL cho kênh xoá, ±0,02.
- **h03**: «âm cứng YouTube vi» xếp thấp vì có thể học sai nhãn.
- Ý 2 khác các hướng trên ở ba điểm: chỉ thêm **âm**, không thêm tệp sửa; dùng p6 FT-4v cho cả tập thêm (cham_bo_moi gốc không đổi p6 cho `--them-hoc` ⇒ lệch miền đặc trưng; bản này sửa); trọng số nhắm **kênh ghép**. Prior vẫn âm, vì VSS (296 tệp thật YouTube vi đã biên tập) vốn đã là âm trong mọi verify. Vì vậy ý 2 chỉ đi tới cổng.

## 5. Kế hoạch — job đã xếp (`experts/P4/dem/hang/cho/`)

| job | việc | DEP | ETA | GPU |
|---|---|---|---|---|
| `00_k10_nguong_smoke` | selftest; `duoi.py`; `am_vi --smoke`; `danh_gia smoke` = tái tạo vft4v (b) 0,698 / 0,347 / 6 trên 570, (b1) 0,853 / 0,368 (assert) | — | 5 phút | 0 |
| `10_k10_nguong_am` | Việc 2, p6 ft4v → `oof/k10_nguong_am.pkl` (+ yodas2 OOF, bảng vu oan yodas2) | smoke xong | ~60 phút CPU (đặc trưng 0,32 s/tệp × 9 010) | 0 |
| `10_k10_nguong_ams1` | như trên, p6 ft4vs1 (seed 1) | smoke xong | ~60 phút CPU (đặc trưng 0,32 s/tệp × 9 010) | 0 |
| `10_k10_nguong_cong` | `cong.sh` → `danh_gia chon` (không giữ khoá run_serial: 1 lần đo 3 s, bộ nhớ dư): 19 cấu hình × thể hiện × 7 mức f03 (0,2–2 %), bootstrap cụm người nói, chẩn đoán trần đuôi → `N1011_K10_NGUONG.md`, `cache/n1011_k10_nguong/khoa.json` | smoke + am + ams1 (xong hoặc lỗi) + (vft4vsp & vft4v2 có, hoặc sau 11/11 02:00) | 15 phút CPU | 0 |
| `30_k10_nguong_cham` | **chỉ tạo khi qua cổng**: `cham.sh` → xuất OOF thể hiện seed 0 / 1 → `ghep_thu` + `bao_3_dong` (b) + `bao_3_dong_en` (b1) @ 0,4 % **một lần** → N1011 + tự ghi CONTEXT | do cổng tạo | 25 phút | 0 |

**Luật cổng (khoá trong `danh_gia.py` LUAT / CFG trước khi thấy số):**
- Δ tb dải 7a vi (b) ≥ +0,015 (trung bình các thể hiện), mọi thể hiện ≥ +0,005 so với base **cùng seed**. Base: A0 = vft4v, A1 = vft4vs1; thể hiện không gắn seed thì so cả hai.
- vu oan (b) @ 0,4 % ≤ 8/570.
- P_boot(Δ > 0) ≥ 0,90.
- ≤ 2 chồng FT mỗi tệp.
- Thắng = Δ tb lớn nhất. Trượt thì cổng tự ghi CONTEXT và dừng.

Cấu hình: đơn S / W / F / T / P (vft4vsp) / V2 (vft4v2) / Y (Việc 2, 2 seed); m, z × {A0+A1, A+S, A+W, A+F (2 thể hiện)}; z × {P, V2} × {S, F}.

**Tổng GPU: 0 GPU-giờ** (trần 8). CPU ≈ 2,5 h qua hàng đợi, 1 luồng.

## 6. Ước lượng và rủi ro
- **Ý 1** (suy đoán): 7a vi (b) +0,00…+0,03 trên dải. P(qua cổng) ≈ 35 %. Lõi đuôi chung (≥ 5/10 tệp) không gỡ được bằng trộn ⇒ **không có đường tới 0,80 qua gộp**.
- **Ý 2**: P(qua cổng) ≈ 10 %. Rủi ro: hạ cả mối trong nền ồn (như tvcombo), hoặc học sai nhãn nếu YODAS2 chứa vết cắt thật.
- **Đường còn lại tới 0,80** (ngoài khoá này): cần thông tin mới tại đỉnh — whisper L4 W06 (k01, +0,05 AUC vi) — để tách đỉnh đuôi giữa lời (nhảy 6,9 dB) khỏi mối ghép. Mỗi tệp đuôi gỡ được ≈ +1,5 điểm R. Cần gỡ khoảng 10 tệp mới đưa ngưỡng vi về 0,70 (≈ en).

## 7. Mã
- `experts/P4/n1011/k10_nguong/duoi.py` — chẩn đoán đuôi (meta + OOF).
- `danh_gia.py` — bộ đo nhanh **chính xác** (đường bao_3_dong (b) / (b1), nạp Ctx9 một lần, thay PB trong bộ nhớ). Có lưới khoá, cổng, xuất OOF.
- `am_vi.py` — Việc 2, import hàm `cham_bo_moi`, không sửa tệp gốc.
- `cong.sh`, `cham.sh` — chuỗi job.

## 8. Bổ sung 11/11 (theo yêu cầu Long qua điều phối): xếp TOÀN BỘ, gồm T4.5 và FT-4v + âm khó vi

**Kết quả đã có:** `10_k10_nguong_am` (seed 0, rc 0, 17 phút). Vu oan YODAS2 @ ngưỡng (b) 0,4 %: vft4v 7/135 → Y0 8/135, dù Y0 đã học YODAS2 theo fold. Prior âm của Việc 2 tiếp tục đứng (số 7a / dải chờ cổng).

**LƯU Ý về YODAS2** (ghi cả trong `N1011_K10_NGUONG.md` và trong bảng của `am_vi`):
- Ở nhánh Việc 2 (Y0 / Y1), `p4_that_ngoai_yodas2` **vừa là tập học** (theo fold người nói) **vừa là bộ báo vu oan**.
- Bộ tệp thật vi **không** dùng để học: `p4_tepdai_dev_vi` (52 tệp dài, 8 kênh CC BY) và `p4_that_ngoai_datahive` (cuộc gọi thô). `am_vi` (từ am2 / ams1) chấm OOF trên cả hai và in vu oan.
- Nhánh FT không học `p4_that_ngoai_yodas2`. Tập học âm `hoc_yodas2` lấy từ các video **khác**: `dung_yodas.py` dựng lại phép bốc của bộ chấm, bỏ hẳn 150 video đó, có assert không trùng. Vì vậy ở nhánh FT, cả ba bộ là ngoài mẫu.
- Rủi ro còn lại: cùng kênh YouTube nhưng khác video, không kiểm được vì không có mã kênh.

**Job thêm:**

| job | việc | DEP | ETA | GPU |
|---|---|---|---|---|
| `10_k10_nguong_am2` | chạy lại Y0 bằng `am_vi` mới: thêm OOF p4_tepdai_dev_vi / datahive / p4_dieukien(_kenh); cùng công thức | am xong | 25 phút | 0 |
| `30_k10_nguong_t45` | `t45.sh`: cổng trượt → ghi lý do, rc 0. Qua → `danh_gia xuat` + `xuat_dk` (trộn OOF điều kiện, dịch z bằng ngưỡng NAT theo fold tệp nguồn) → `do_dieu_kien` (run_serial) trên p4_dieukien + p4_dieukien_kenh → N1011 + tự ghi CONTEXT. Thiếu OOF điều kiện của thành viên (T, Y0 cũ) thì ghi THIẾU | cổng + am2 (xong hoặc lỗi) | 20 phút | 0 |
| `00_k10_nguong_ft_smoke` | biên dịch; `ft4_am selftest`; `dung_yodas` 3 video; `ft_kiem` (tập âm vào HỌC, không vào CHẤM) | — | 6 phút | 0 |
| `20_k10_nguong_ft_dung` | `dung_yodas.py`: ≤ 300 video × 3 cửa sổ 12 s → `cache/n1011_k10_nguong/hoc_yodas2/` | smoke FT | 25 phút | 0 |
| `70_k10_nguong_ft0` | `ft_cong0.sh`: fold 0 + chấm bộ thật vi ngoài mẫu (k10 và ft4v fold 0, `cham_ngoai.py`) + cổng `ft_cong0.py` | dựng xong | 100 phút | 3500 MiB |
| `70_k10_nguong_ft1..4` | **tự xếp khi cổng fold 0 qua** | — | 80 phút mỗi fold | 3500 MiB |
| `70_k10_nguong_ftz_cham` | tự xếp: `ft_cham.sh` = ft3_ghep → verify vft4v (`am_vi --them none --w 1`) → dải đuôi (`danh_gia so K`) → `ghep_thu` / bao (b) / (b1) @ 0,4 % một lần → T4.5 → N1011 + tự ghi CONTEXT | 5 dấu `.xong` | 60 phút | 0 |

**FT-4v + âm khó vi (tag `k10ft4vy`, `ft4_am.py` = bản chép ft4.py):**
- **Học tiếp** từ `ft_ft4v_f<F>.pt` thêm 2 epoch, lr 5e-5, lr đầu 3e-4. Thầy ft3d, cùng RIR và cùng kiểu biến dạng như FT-4v. `FT3_THEM=p4_hoc_ft3` + `hoc_yodas2`. Tệp thật vi gốc (natvi + hoc_yodas2) lặp ×3.
- Học tiếp thay vì học lại 8 epoch: 8 epoch tốn 2,9 h mỗi fold (log ft4v f0), tức 16 GPU-h cho 5 fold, vượt trần. Học tiếp khoảng 1,2–1,6 GPU-h mỗi fold, **tổng ≈ 7 GPU-h nếu qua cổng, 1,6 GPU-h nếu trượt**.
- GPU khai 3500 MiB, ngang job FT-4v seed 2 của Claude chính (3000 MiB, cùng công thức có thầy) cộng lề 500. Trần cấp phát FT_MEM_FRAC 0,45 là 4,9 GB.
- **Cổng fold 0** (khoá trong `ft_cong0.py`; FT dùng riêng; ngưỡng nội fold 0 vì chưa có fold khác; q 1 / 2 / 3 / 5 %):
  - Δ TPR mối ghép vi (b) tb ≥ +0,02.
  - Δ en ≥ −0,02.
  - Vu oan tb trên 3 bộ thật vi ngoài mẫu tăng không quá +2 điểm.
  - Đối chứng nhiễu đo thử ft4vs1 so với ft4v fold 0: Δ vi +0,005, en −0,019. Nên +0,02 chỉ khoảng 1 SD seed; cổng hẹp, qua chưa chắc là thật. Bước 5 fold + dải đuôi mới là phép thử.
- Fold 0 của ba bộ thật vi trống trong `ft3.py chambo` (gán fold theo người: 0 tệp ở fold 0). Vì vậy `cham_ngoai.py` chấm **mọi** tệp thật của chúng bằng mô hình fold 0; chúng không vào tập học FT nào nên vẫn ngoài mẫu.

**Ghi ngoài danh sách §4.4 của BRIEF** (Long yêu cầu, theo đúng tên của công cụ gốc):
- `experts/P4/dem/DIEU_KIEN_k10_nguong_*.md` (do_dieu_kien).
- `experts/P4/oof/ft_k10ft4vy_*`, `fu_k10ft4vy*`, `f1p_k10ft4vy` (ft3.py / ft3_ghep theo tag; BRIEF §4.4 cho phép).
- Checkpoint `ft_k10ft4vy_f*.pt` trong cache của hệ thống.

**Sửa 11/11 (smoke FT lần 1 lỗi):**
- `00_k10_nguong_ft_smoke` báo «0 cửa sổ» rồi chết ở assert, nên `20_k10_nguong_ft_dung` và `70_k10_nguong_ft0` kẹt ở DEP.
- Nguyên nhân: YODAS2 vi000 shard 1 chỉ có 40 video, 31 qua lọc, và bộ chấm `p4_that_ngoai_yodas2` đã bốc cả 31 (lấy `ms[:150]`). Không còn video nào ngoài bộ chấm, nên tập học `hoc_yodas2` ở §8 không dựng được.
- Thay `dung_yodas.py` bằng `dung_am.py`: cửa sổ 12 s, tối đa 6 mỗi tệp, cắt từ 60 tệp **thật** YouTube vi của `p4_hoc_tepdai_vi`. Bộ này CC BY, 8 kênh, «chỉ để học», đã loại 8 kênh dev và 47 kênh tập chấm; FT-4v và vft4v chưa từng học nó. Có assert không trùng kênh với `p4_tepdai_dev_vi`.
- Ở nhánh FT, YODAS2, tepdai_dev_vi và datahive vẫn là bộ tệp thật vi ngoài mẫu.
- Job mới: `00_k10_nguong_ft_smoke2` → `20_k10_nguong_ft_dung` (DEP trỏ sang smoke2, `--out hoc_am`) → `70_k10_nguong_ft0` (giữ nguyên). Job lỗi cũ chuyển sang `hang/huy/`.
- Đã chạy thử `dung_am` trên 2 tệp ngoài hàng đợi (< 60 s): 6 cửa sổ, 2 kênh.
