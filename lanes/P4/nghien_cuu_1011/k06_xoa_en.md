# k06_xoa_en — Req 7b F1 xoá tiếng Anh (dòng b1), đích 0,65

*Agent k06, 10/11/2026 22:00–23:00. Số cũ lấy từ CONTEXT #102–#120, `experts/P4/dem/FT4SOUP.md`, `FT4VS1.md`, `S1_HIEU_CHUAN.md`, `FT3_SO_5F_ft4*.md`, `lanes/P4/nghien_cuu_0911/h01, h02, h10`. Số mới sẽ do job ghi vào `experts/P4/dem/N1011_K06_XOA_EN.md`. Ở đây mới là kế hoạch, chưa có số mới.*

## 1. Chẩn đoán: lỗ ở đâu, bao nhiêu điểm

| bản @ 0,4 % (b1) | 7b en | FT riêng «nat en xoá» (p99,5 tệp thật, n 540) |
|---|---|---|
| fcombo | 0,356 | ft2 24 % |
| vft4v (seed 0) | 0,368 | 31 % |
| vft4vs1 (seed 1) | 0,455 | 33 % |
| vft4w | 0,385 | 30 % |
| vft4soup (ft4v + ft4w) | **0,465** | **45 %** |
| S1-en trên vft4v | 0,434 | — (thiên lệch chọn) |

- **Phần lớn số mất là do nhiễu ngưỡng** [bằng chứng, h02 §1.4]: ở 0,4 %, ngưỡng nằm giữa tệp thật thứ 2 và thứ 3 trong khoảng 465 tệp. Ba tệp VoxPopuli đứng đầu ở mọi bản. Hạ 3 tệp này thì 7b en +0,10. Hệ quả: SD seed 3–7 điểm (0,368 so với 0,455 ở cùng công thức). Một điểm đo đơn ở 0,4 % không chọn được gì; cần trung bình trên dải.
- **Phân rã mốc xoá en** [h02 §1.2, đo trên t5]: 15 % mốc không được đề cử, 60 % được đề cử nhưng dưới ngưỡng, 25 % bắt được. Trần chấm lại là R ≈ 0,85, nên en không bị chặn bởi tầng đề cử như vi.
- **Verify làm loãng lợi thế FT ở cột xoá en** [suy từ số có sẵn]:
  - Ở FT riêng, soup bắt xoá en 45 %, so với 30–33 % của từng thành viên: +12–15 điểm trên n = 540, khoảng 4–5 SE.
  - Qua fuse1′ (0,5 FT + 0,5 TCN) rồi verify (HGB trộn 0,5 với p6), soup chỉ còn 0,465, so với 0,455 của ft4vs1.
  - Từ trước: fuse1 → fcombo, verify chỉ thêm khoảng +0,008 cho 7b en (0,348 → 0,356). h02 §1.5: HGB xoá chủ yếu hiệu chỉnh theo hạng trong tệp và độ dài tệp; không cột wav nào > 0,003.
  - ⇒ Giả thuyết H-X: với en, cột xoá lấy **trước verify** (fuse1′ hoặc FT riêng) giữ được nhiều hơn phần lợi của FT mạnh.
- Precision mất vì nhầm loại ghép ↔ xoá (41/48 FP en). Xử loại đã đo chính thức (`xu_loai.py`): t5 +0,013, fcombo +0,005 ⇒ cổng §10 h02 **bại**. Không làm lại.

## 2. Ý tưởng, xếp hạng

| # | hướng | cơ chế | chi phí | xếp |
|---|---|---|---|---|
| A | **Chọn thành viên theo ngôn ngữ**: vi giữ vft4v, en dùng họ soup | Soup FT cùng khởi tạo trung bình ΔW, nên đỉnh riêng của từng mô hình trên tệp thật bị hạ, ngưỡng thấp hơn. Bằng chứng: FT riêng 45 % so với 31 % | 0 GPU cho bản có sẵn; mỗi soup mới ≈ 30 phút GPU (eval) + 45 phút CPU (verify) | **1** |
| B | **Cột xoá en lấy trước verify** (`xf1p` = fuse1′, `xft` = FT riêng); cột ghép giữ verify | H-X ở §1 | 0 GPU, mỗi bản khoảng 10 phút CPU | **2** |
| C | **S1-en kiểm lại** trên các bản KHÔNG dùng để chọn (vft4vs1, vft4w, vft4soup, …) | Hiệu chuẩn theo tầng tệp (#111). en +0,066 trên vft4v nhưng do chọn sau khi xem | 0 GPU, 30 s / bản | 3 (gỡ thiên lệch chọn) |
| D | Hạt giống độc lập cho họ soup: soup ft4vs1 + ft4ws1 | Nhân bản thứ 3, không chung thành viên ft4w | ≈ 7 GPU-giờ | **Claude chính đã xếp** (S8 `80_ft4ws1_*`, `86_soups1_*`); k06 không chạy trùng, chỉ đưa `vft4soups1` (cùng `vft4vs2`, S9 `vft4vsp3`) vào ket2 |
| E | Trung bình logit 4 chồng (vft4v / vs1 / w / soup) | Đo trần của phương sai | 0 GPU | **chẩn đoán**, không nộp được (4 chồng) |
| — | Phân xử loại (h02 ý 1) | đã đo chính thức +0,005…+0,013 | — | **đóng** |

**Nộp theo ngôn ngữ có hợp lệ không** [đọc `lanes/CHUNG.md` §1, `v6/boundary/fuse9.py:52`]:
- K1 đã có LID chọn bộ ngưỡng vi / en (CHUNG §1, sơ đồ K1). Chọn thêm bộ trọng số FT theo LID vẫn chỉ chạy **một chồng XLS-R mỗi tệp**, nên RTF +0; tốn thêm bộ nhớ một bộ trọng số LoRA đã gộp. Hợp đồng H3 (cột điểm 20 ms) không đổi.
- Rủi ro: K1x nhận en đúng khoảng 83 % (fuse9.py:52). Khoảng 17 % tệp en sẽ đi nhánh vi.
  - Thước hiện hành dùng ngôn ngữ theo bộ, nên số trộn đo trên thước = số của thành viên en.
  - Vì vậy job đo thêm bản `nop_*_lid17`: 17 % tệp en ngẫu nhiên lấy điểm vft4v. Đây là mô phỏng, chưa phải LID thật.
- Cần P0 duyệt (giải mã K7 thuộc P0). Agent không được ghi `lanes/DE_XUAT/`, nên Claude chính đề xuất nếu nhận.
- Biến thể B cũng theo LID (cột xoá en lấy trước verify), RTF âm (bỏ được HGB cho cột này).

## 3. Khác gì các hướng đã đóng
- **S1 (#111):** đóng cho vi. Với en, nó chỉ là một điểm đơn có thiên lệch chọn. Ở đây đo lại trên bản khác và trên dải, theo luật định trước.
- **S2 soup (#113):** chỉ một hiện thực (ft4v + ft4w seed 0). Ở đây thêm `sp2w` (ft4v2 + ft4w, cùng khởi tạo) và `sp3` (ft4v + ft4v2 + ft4w); seed 1 độc lập (D) chạy khi qua cổng.
- **S6 `ft4vsp`, S4 `ft4v2`:** không chạy lại. Job ket1 lấy bound `gt_p4_vft4vsp_ns004` / `gt_p4_vft4v2_ns004` khi có.
- **mix-xoa 1,0 (vfdt5m1, h02 V0 «en w 1,0»):** khác B. Chỗ đó bỏ p6 khỏi trộn nhưng vẫn giữ HGB. B bỏ HGB, giữ điểm FT / fuse1′, và chỉ áp cho en.
- **Mục tiêu học ở verify (h02 ý 2):** không đụng.

## 4. Kế hoạch: job, cổng, ETA, VRAM

Mã nằm trong `experts/P4/n1011/k06_xoa_en/`:
- `tron.py`: trộn theo ngôn ngữ, `--xoa-en`, `--lid-sai`.
- `s1en.py`: bản chép hieu_chuan_tang, chỉ đổi tên ra.
- `cham.py`: cham_bo_moi không ghi LEDGER / MOPHONG chung.
- `soup_chuoi.sh`, `bien.sh`, `dai.sh` (dải đuôi), `bang.py` (bảng + luật chọn), `ket.sh`.

| job | GPU | ETA | việc |
|---|---|---|---|
| `00_k06_xoa_en_smoke` | 0 | 5 ph | selftest; soup fold 0 (CPU); S1-en + 2 biến thể trên vft4vs1; ghep_thu; dải 2 bound |
| `10_k06_xoa_en_dai1` | 0 | 50 ph | `bien.sh` vft4v / vs1 / w / soup: s1en, xf1p, xft; tb4 chẩn đoán; dải → mục dai1 |
| `50_k06_xoa_en_sp2w` | 3000 MiB | 90 ph (≈ 30 ph GPU) | soup ft4v2 + ft4w → eval 5 fold → fuse1′ → verify → dải + biến thể. DEP: ft4v2 đủ 5 fold |
| `50_k06_xoa_en_sp3` | 3000 MiB | 90 ph (≈ 30 ph GPU) | soup ft4v + ft4v2 + ft4w, như trên |
| `30_k06_xoa_en_ket1` (cổng) | 0 | 30 ph | DEP: sp2w, sp3, dai1 xong; S6 / S4 đã chấm xong (HET 00:00). Làm: thêm vft4vsp / vft4v2 + biến thể; luật chọn; trộn nộp + lid17; `N1011_K06_XOA_EN.md` + CONTEXT |
| `30_k06_xoa_en_ket2` | 0 | 60 ph | DEP: ket1 xong và S8 soups1 / S9 ssoup3 chấm xong (hoặc quá 18:00 11/11). Thêm vft4soups1, vft4vs2, vft4vsp3 → chọn lại → md + CONTEXT |

Tổng GPU của k06: khoảng 1 GPU-giờ (2 lần eval soup). Hàng đợi từ 23:43 chỉ phát GPU 0, nên sp2w / sp3 có thể chờ.

**Luật chọn định trước** (viết trong `bang.py` lúc 22:30, trước mọi số mới; 00:20 chỉ THÊM bản S8 / S9 / ft4vs2 vào họ, trước khi chúng có số):
- D = trung bình 7b en (b1) qua f03 0,2 / 0,3 / 0,4 / 0,6 / 1 / 2 %. Nền = trung bình D của vft4v và vft4vs1.
- **Nhận một họ thành viên** khi có ≥ 2 hiện thực, mỗi hiện thực có D ≥ nền + 0,03, và tại 0,4 %: vu oan en thô 0/53, đã xử lý ≤ 10/607.
- **Nhận một biến thể** (s1en / xf1p / xft) khi đo trên ≥ 3 bản gốc (s1en thì bỏ vft4v): mọi ΔD > 0, trung bình ≥ +0,02, vu oan đã xử lý ≤ bản gốc + 2.
- **Cách chọn:** bản gốc = bản có D cao nhất trong các họ đã nhận (không họ nào nhận thì giữ vft4v); sau đó áp biến thể đã nhận có ΔD trung bình lớn nhất. Không chồng hai biến thể.
- **Số nên báo:** trung bình họ, không phải bản tốt nhất. Chọn bản tốt nhất trong họ vẫn còn thiên lệch nhỏ.

## 4b. Số đầu tiên (smoke 00:11, đã xanh)
| @ (b1) | 7b 0,2 % | 0,3 % | 0,4 % | 0,6 % | 1 % | 2 % | D | 7a 0,4 % | đã xử lý 0,4 % |
|---|---|---|---|---|---|---|---|---|---|
| vft4vs1 | 0,413 | 0,438 | 0,455 | 0,478 | 0,546 | 0,618 | 0,491 | 0,836 | 8/607 |
| vft4vs1 + S1-en | 0,436 | 0,476 | 0,500 | 0,562 | 0,591 | 0,601 | **0,528** | 0,822 | 9/607 |

- S1-en lặp lại trên một bản **không** dùng để chọn: ΔD +0,036. Lãi ở 5/6 điểm, chỉ thua ở 2 %.
- 7a en giảm −0,014 ở 0,4 %.
- Mới có 1/3 bản gốc theo luật; dai1 sẽ đo thêm vft4w, vft4soup và vft4v.
- Số do chuỗi khác ghi (ghep_thu, chưa có dải): vft4vsp 7b en 0,375, vft4v2 0,463 @ 0,4 %.

## 5. Ước lượng và rủi ro
- **A:**
  - Nếu sp2w giữ mức vft4soup thì 7b en (b1) @ 0,4 % khoảng 0,44–0,47 (D cao hơn nền khoảng +0,03–0,05).
  - vi không đổi theo cấu tạo (vi = vft4v).
  - Rủi ro: lợi của soup ở 7b có thể chủ yếu là nhiễu (0,465 so với 0,455 của vs1), dù ở FT riêng thì chắc.
- **B** [suy đoán]: nếu verify thật sự làm loãng, cột xoá trước verify của soup có thể +0,03–0,08.
  - Rủi ro 1: HGB đang hiệu chỉnh đa phép thử theo độ dài tệp (h02 §1.5); bỏ nó thì tệp thật dài đẩy ngưỡng lên.
  - Rủi ro 2: FP ở mốc ghép tăng.
- **C:** kỳ vọng +0,00–0,04 trên dải; S1 en dựa vào corr μ chỉ 0,10 (cột xoá), nên có thể co về 0.
- **Trần thực tế:** ngay cả khi cả A, B, C đều nhận, ước lượng 7b en khoảng 0,50–0,55. **Chưa tới 0,65.**
  - Phần còn lại nằm ở 3–5 tệp VoxPopuli đặt ngưỡng (≈ 0,10, h02 §1.4) và ở 15 % mốc không được đề cử.
  - Cần thông tin mới tại mối xoá. Probe #120: whisper L4 không lãi cho en (M −0,007). Đây chỉ là suy luận, không có job.
- **Rủi ro LID:** xem bản `lid17` (mô phỏng 17 % tệp en sang nhánh vi). Nếu D tụt quá nửa phần lãi thì cần LID tốt hơn trước khi nộp theo ngôn ngữ.
