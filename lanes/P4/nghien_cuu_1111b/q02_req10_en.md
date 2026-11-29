# q02_req10_en — Req 10 ghép en 0,779 → ≥ 0,78 ở TB và ≥ 2/3 seed (11/11/2026, agent n1111b)

Mọi số dưới đây là **thăm dò CPU trên OOF có sẵn**, không phải `ghep_thu`. Phạm vi: naten gốc, 1 005 thao tác ghép (mẫu số req_check, bỏ tệp Constraint 04), 660 tệp thật en, @ 0,5 %/kênh.
- Nền = **STACK** đúng như `N1111_M01_A2_CHONG.md`: bound `gt_p4_m01_nen_vi_<s>_ns005` (phía en = vft4v), giải mã A1, A2 ≤ 20 s (`kenh_cap_dai.patch`).
- Tái lập nền khớp từng số: Req 10 en **0,810 / 0,770 / 0,757**, 7a 0,861 / 0,859 / 0,854.
- Mã: `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/n1111b/q02_req10_en/`
  - `q02.py`, `ungvien.py`, `bang.py`;
  - bảng thô ở `bang.md` và `bangb.md`;
  - cổng ghi trước khi có số: `CONG_DAT_TRUOC.txt`.
- Job đều rc 0, log ở `experts/P4/dem/hang/log/`: `00_q02_req10_en_{vft4v,vft4vs1,vft4vs2}` và `00_q02_req10_en_b_*`.

## 1. Chẩn đoán: vì sao seed 1 / 2 thấp

Cột A1A2 là STACK @ 0,5 %; số thao tác trên 1 005.

| nhóm | s0 | s1 | s2 |
|---|---|---|---|
| đạt | 814 | 774 | 761 |
| **nhầm loại** (dòng xoá trên đoạn ghép) | **16** | **42** | **47** |
| dưới ngưỡng (3 dải z) | 106 | 114 | 136 |
| mất dòng | 16 | 26 | 11 |
| lệch (hẹp / rộng / hai chỗ) | 53 | 49 | 50 |
| 7a en | 0,861 | 0,859 | 0,854 |
| 7b en · Req 10 xoá en | 0,383 · 0,248 | 0,466 · 0,335 | 0,509 · 0,381 |

- **7a gần như bằng nhau giữa 3 seed, nhưng Req 10 cách nhau 40–53 thao tác.** Seed thấp không phải vì bắt kém.
- **Khoảng 60 % khoảng cách là nhầm loại** (+26 / +31 thao tác). FT-4v seed 1 / 2 có kênh xoá mạnh hơn (7b en +0,08…+0,13), nên dòng xoá lấn sang mối ghép. Đây là đổi chác giữa xoá en và ghép en ngay trong FT, không phải nhiễu.
- Phần còn lại ở s2 là dưới ngưỡng (+30 thao tác).
- Theo từng thao tác: 727 đạt ở cả 3 seed, 206 trượt ở cả 3, **113 phụ thuộc seed**. Chuyển nhiều nhất từ s0 → s1 / s2 là:
  - ok → z05_1: 15 / 20;
  - ok → nhầm loại: 7 / 13;
  - z05_1 → nhầm loại: 11 / 11.

## 2. Ý tưởng (xếp hạng)

| # | ý tưởng | nhắm vào | kết luận |
|---|---|---|---|
| **W** | **Mở gộp muộn của thành viên whisper m01 A1 (đã tinh chỉnh) sang tệp en.** Mô hình đã có sẵn và đã học trên ứng viên vi + en; OOF en có đủ 5 fold | dưới ngưỡng | **rất hứa hẹn**; 0 GPU-giờ |
| X | **A2x:** kênh cặp lấy đỉnh trên max(cột 0, cột 1) thay vì chỉ cột 0, để mối ghép bị FT đẩy sang kênh xoá vẫn ghép được cặp | nhầm loại (seed 1 / 2) | **đáng thử**, chỉ en; 0 RTF |
| Wg | W + chặn: không đổi đỉnh khi kênh xoá trội (max cột 1 trong ±3 khung ≥ cột 0) | giữ 7b | dự phòng nếu không nhận 7b s2 −0,015 |
| Z | Zipformer-vi (a2z) cho en | — | **thấp**: Δ +0,005 / +0,011 / +0,011, không cộng thêm gì vào W |

## 3. Cơ chế
- **W.**
  - `a1.py ung` đã dựng bảng ứng viên cho cả vi lẫn en. `hoc` học trên mọi ứng viên; AUC en theo fold 0,840–0,883.
  - Nhưng `gop` chỉ áp cho `lang == "vi"`. W chỉ đổi điều kiện ngôn ngữ, giữ nguyên công thức:
    - s = logit(vft) + 0,5 · (p99 − trung vị)_vft · z(whisper);
    - z lấy từ ứng viên **tệp thật en** ở fold khác.
  - Whisper nâng các mối ghép dưới ngưỡng: dưới ngưỡng 106 / 114 / 136 → 79 / 83 / 95. Đuôi tệp thật en thì xếp khác vft4v: top-15 tệp thật trùng chỉ 2–4 / 15.
- **X.** Dòng cặp có mép là hai đỉnh. Lấy đỉnh trên max(c0, c1) giúp ghép đúng loại các đoạn ghép mà một mép nằm ở kênh xoá. Dòng xoá vẫn được giữ, nên 7b không đổi.
- **Wg.** Whisper học nhãn «mối ghép», nhưng thực tế bắt mọi mối nối. Vì vậy nó đẩy cột 0 lên ở cả mối **xoá**: nhầm loại phía xoá 76 / 44 / 45 → 113 / 80 / 89. Ở s2 việc này lấy mất 10 dòng xoá đúng, qua luật tối đa 2 dòng / khúc 14 s. Wg chặn đúng chỗ đó.

## 4. Bằng chứng

### 4.1 Mức ứng viên (en, `ungvien.out`)

| thành viên | AUC ứng viên | corr với vft | AUC vùng đuôi p ≥ 0,5 |
|---|---|---|---|
| vft4v / s1 / s2 (đối chứng) | 0,946 / 0,947 / 0,946 | — | 0,796 / 0,772 / 0,764 |
| whisper wh0 | 0,852–0,855 | 0,66–0,67 | 0,665–0,700 |
| whisper wh1 (seed học 1) | 0,849–0,853 | — | 0,660–0,684 |
| Zipformer | 0,796–0,801 | — | 0,641–0,661 |

- corr giữa wh0 và wh1 là 0,95.
- Nếu áp cổng A-0 của m01 cho en: whisper đạt AUC và AUC đuôi, nhưng corr 0,66–0,67 nhích quá ngưỡng 0,65.

### 4.2 Req 10 ghép en @ 0,5 %
Δ so với STACK **cùng seed nền**. SE bootstrap 2 000 lần theo tệp. f± là số fold dương / âm.

| arm | s0 | s1 | s2 | TB | seed ≥ 0,78 |
|---|---|---|---|---|---|
| STACK (nền) | 0,810 | 0,770 | 0,757 | 0,779 | 1/3 |
| **W (wh0, λ 0,5 — khoá trước)** | **0,827** (+0,017, SE 0,006, 4/1) | **0,795** (+0,025, 0,007, 4/0) | **0,784** (+0,027, 0,006, 5/0) | **0,802** | **3/3** |
| W, TB 2 seed học whisper | 0,827 | 0,799 | 0,784 | 0,803 | 3/3 |
| W, λ 0,25 / λ 1 (chỉ báo) | 0,827 / 0,824 | 0,783 / 0,809 | 0,772 / 0,809 | 0,794 / 0,814 | 2/3 / 3/3 |
| **X (A2x, không thành viên)** | 0,818 (+0,008, SE 0,003, 4/0) | 0,785 (+0,015, 0,004, 5/0) | 0,762 (+0,005, 0,002, 3/0) | 0,788 | 2/3 |
| **W + X** | 0,830 (+0,020) | 0,807 (+0,037) | 0,789 (+0,032) | **0,809** | 3/3 |
| Wg (λ 0,5) | 0,816 (+0,006, 0,005) | 0,785 (+0,015, 0,006) | 0,776 (+0,019, 0,006) | 0,792 | 2/3 |
| Wg + X | 0,822 (+0,012) | 0,802 (+0,032) | 0,785 (+0,028) | 0,803 | 3/3 |
| W chỉ trên A1 (không A2) | 0,807 | 0,790 | 0,773 | 0,790 | 2/3 |
| Z / W + Z | 0,815 / 0,825 | 0,781 / 0,798 | 0,768 / 0,795 | 0,788 / 0,806 | — |

Whisper và A2 chồng nhau một phần: trên A1 trần W cho +0,042…+0,057, trên STACK còn +0,017…+0,027.

### 4.3 Đuôi và tác dụng phụ

**Đuôi Req 10 en (TB 3 seed):**

| | 0,2 % | 1 % | 2 % |
|---|---|---|---|
| STACK | 0,758 | 0,799 | 0,803 |
| W | 0,782 | 0,819 | 0,827 |
| Wg | 0,776 | 0,806 | 0,812 |

W dương ở 9 / 9 ô seed × ngân sách; nhỏ nhất là s0 @ 0,2 % +0,003.

**Tác dụng phụ @ 0,5 % (s0 / s1 / s2):**

| arm | vu oan ghép / 03 trên 660 tệp thật en | 7b en | Req 11 ghép en | 7a en |
|---|---|---|---|---|
| STACK | 6/10 · 5/8 · 9/14 | 0,383 · 0,466 · 0,509 | 0,861 · 0,859 · 0,860 | 0,861 · 0,859 · 0,854 |
| W | 6/10 · 5/8 · **5/10** | 0,382 · 0,466 · **0,494** | 0,852 · 0,853 · 0,848 | 0,861 · 0,862 · 0,863 |
| Wg | 6/10 · 5/8 · 5/10 | 0,384 · 0,471 · 0,511 | 0,854 · 0,852 · 0,849 | 0,867 · 0,862 · 0,867 |
| X | = nền | 0,385 · 0,470 · 0,510 | 0,861 · 0,863 · 0,861 | 0,866 · 0,864 · 0,856 |

- Vu oan en không tăng; s2 còn giảm 9 → 5.
- Req 11 en giảm khoảng 0,008 với mọi arm có whisper, nhưng vẫn ≥ 0,84 (ngưỡng P0 0,80). Đây là suy đoán: có thể là hiệu ứng thành phần, vì các thao tác mới được cứu có IoU thấp hơn. Chưa tách.

### 4.4 Tài liệu (chỉ là bằng chứng phụ cho «thành viên khác nền»)
- BAM, [arXiv 2407.21611](https://arxiv.org/abs/2407.21611) (2024): WavLM + chú ý biên, thắng trên PartialSpoof.
- SAL, [arXiv 2601.21925](https://arxiv.org/abs/2601.21925) (2026): XLS-R / WavLM; mô hình khung dựa quá nhiều vào dấu chuyển tiếp.
- Dự phòng nếu cần thành viên en thứ hai: WavLM-base+ (MIT, học trên tiếng Anh). Ở đây **không cần**: whisper Apache-2.0 đã có trong gói.

## 5. Khác gì các hướng đã đóng
- **k06** (chọn thành viên theo ngôn ngữ cho en): k06 chọn giữa các bản cùng nền Gustking. W gộp một thành viên **khác nền, đã tinh chỉnh**, ngoài HGB, vốn là cơ chế duy nhất có lãi thật (#173).
- **k01 / k05** (whisper đóng băng làm cột HGB): bản này tinh chỉnh và gộp muộn.
- **k07** (bộ chọn mép): X thêm dòng cặp, không chọn lại mép.
- **m05 «đổi loại xoá → ghép»** (trần 12–15 thao tác): X không đổi loại dòng xoá. Nó thêm dòng ghép cặp, giữ dòng xoá.
- **m01 A1:** cùng mô hình, chỉ mở thêm cho en. Không có trong đề bài cũ, vì m01 khoá «chỉ vi» để giữ en (b1) y nguyên.

## 6. Cách làm trong khung P4
- **Học:** 0 GPU-giờ. Mô hình `experts/P4/cache/n1111_m01_nen_vi/m_f*.pt` và OOF `pred_f*.npy` đã phủ en.
- **Mã:**
  - chép `a1.py gop` thành bản `--lang vi en`; z en lấy từ ứng viên tệp thật en fold khác (như `q02.py them/ap_dung`). Ghi ra `oof/m01_nen_vien_<nền>.pkl`.
  - X: một dòng trong bản chép `kenh_cap_dai` (`diem_cap` trên max(c0, c1)), **chỉ cho tệp en**.
- **RTF:**
  - Mật độ ứng viên en 0,269 / s so với vi 0,324 / s ⇒ whisper trên tệp en ≈ 0,0197 × 0,83 ≈ **0,016 trên 4 nhân**.
  - Mỗi tệp đi một nhánh ngôn ngữ, nên RTF lane vẫn ≈ **+0,02**. Nếu nhận Zipformer cho vi thì nhánh vi đắt nhất: +0,04–0,05.
  - X: ≈ 0.
- **Đo chính thức (Long chạy, khoá `run_serial`):**
  - `ghep_thu` @ 0,5 % với cột ghép mới → `kenh_cap_dai bao` (A1 + A2 / A2x) 3 seed;
  - `bao_3_dong_en` (b1: thô / đã xử lý), `do_tep_dai` (`p4_tepdai_dev_en`, amilong), T4.5 `p4_dieukien*` en.
  - ≈ 1–1,5 giờ CPU.

## 7. Ước lượng

| | Req 10 ghép en TB 3 seed | seed ≥ 0,78 |
|---|---|---|
| STACK | 0,779 | 1/3 |
| + W (khoá trước) | **0,802** (+0,023) | 3/3 |
| + W + X | 0,809 (+0,030) | 3/3 |
| + Wg (nếu không nhận 7b s2) | 0,792 | 2/3 |

Phép thăm dò tái lập đúng số nền, nên số `ghep_thu` dự kiến khớp ±0,003.

**P(Req 10 en đạt luật báo — TB ≥ 0,78 và ≥ 2/3 seed):**
- Dev chính thức: W ≈ 85–90 %, W + X ≈ 90 %.
- Tập khoá: ≈ 60–70 %. Lề TB +0,02 ngang SD giữa seed (≈ 0,02).
- Thiên chọn nhỏ ở W: λ 0,5 và công thức khoá từ m01 (vi), không chọn trên en. Wg và X chọn **sau** vòng 1 nên có thiên chọn một bước.

**7a en:** +0,002…+0,009, vẫn đạt.

## 8. Cổng đo đặt trước
Ghi trong `CONG_DAT_TRUOC.txt` lúc 22:09, trước khi có số.
1. Req 10 ghép en Δ − 2SE > 0 ở ≥ 2/3 seed.
2. TB ≥ 0,78 và ≥ 2/3 seed ≥ 0,78.
3. Đuôi 0,2 % / 1 % TB Δ ≥ 0.
4. Vu oan ghép en ≤ nền + 1 / seed; 7b en |Δ| ≤ 0,002; 7a en TB và Req 11 TB không giảm.

**Kết quả thăm dò:**
- **W: mục 1–3 ĐẠT** (3/3 · 0,802 · +0,024 / +0,020). **Mục 4 BẠI:**
  - 7b en s2 −0,015 (TB 7b 0,453 → 0,447);
  - Req 11 en TB −0,009 (0,860 → 0,851).
- **Wg** (chọn sau): mục 1–3 đạt (2/3 · 0,792 · +0,018 / +0,007). Mục 4 bại vì Req 11 −0,008 và 7b s1 lệch **lên** +0,005.
- ⇒ Theo đúng luật đặt trước, **chưa có arm nào ĐẠT trọn**. Mục 4 lấy nguyên từ cổng m05 (A2 vốn làm Req 11 tăng). Mọi gộp whisper đều kéo Req 11 −0,008, trong khi Req 11 en vẫn 0,85 ≥ 0,80.

**Đề xuất cổng cho lần đo chính thức (Long quyết trước khi chạy):**
- Giữ mục 1–3 và vu oan (b1 thô 0/53, đã xử lý ≤ +1 / seed).
- Đổi mục 7b / Req 11 thành:
  - 7b en TB không tụt quá 0,01;
  - Req 11 en mọi seed ≥ 0,82 (giữ lề trên 0,80).
- T4.5: không ô en nào giảm > 0,02. Tệp dài en: vu oan không tăng.
- Arm chạy: **W + X**, kèm báo W riêng.

## 9. Rủi ro
- 7b en s2 −0,015 với W (Wg chữa được nhưng mất khoảng 0,01 Req 10).
- Req 11 −0,008.
- Vu oan đếm nhỏ (5–9 / 660).
- Tệp dài và điều kiện en chưa đo với cột ghép mới. Whisper chỉ chạy cửa sổ quanh ứng viên, nhưng ngưỡng tệp dài dùng chung.
- X đo chỉ cho en; với vi chưa đo, nên đừng bật.
- Mô hình A1 học một lần; wh01 (2 seed học) cho cùng số, nên rủi ro theo seed học thấp.

## 10. Kết luận
- **W (mở whisper m01 sang en): RẤT HỨA HẸN.**
  - Req 10 en 0,779 → 0,802, 3/3 seed ≥ 0,78, Δ > 2SE ở cả 3 seed, đuôi dương 9/9.
  - 0 GPU, RTF lane không tăng.
  - Cái giá: 7b en s2 −0,015 và Req 11 −0,009 (vẫn đạt P0).
- **X (cặp trên max(c0, c1), chỉ en): ĐÁNG THỬ.** Một mình +0,005…+0,015 ở 3/3 seed, không đổi vu oan / 7b / Req 11. Cộng với W lên 0,809.
- **Wg:** dự phòng nếu Long không nhận 7b s2.
- **Z:** thấp.
- Seed 1 / 2 thấp chủ yếu vì **nhầm loại** (kênh xoá FT mạnh hơn lấn mối ghép), không vì 7a. W giảm phần dưới ngưỡng, X giảm một ít nhầm loại. Sau W còn 37 / 41 thao tác nhầm loại ở s1 / s2, so với 14 ở s0.

## 11. Pha chạy (11/11 23:20, coordinator: «cái nào tốt hơn và hợp lệ thì nhận»)
- **Mã:** `experts/P4/n1111/q02_req10_en/` (tệp mới: `wx.py`, `run_cham.sh`, `smoke.py`). Tạo ra:
  - OOF `experts/P4/oof/q02_{wx,wg}_<s>.pkl`, lấy từ `m01_nen_vi_<s>.pkl`, chỉ đổi tệp en;
  - 6 bound `gt_p4_q02_{wx,wg}_<s>_ns005` qua `ghep_thu` dưới `run_serial`.
- **Đo:** 6 arm — STACK, X, W, W+X, Wg, Wg+X — trên 3 seed @ 0,5 %, kèm dải 0,2 / 1 / 2 %.
  - Chỉ số: Req 10 / 11 (mẫu số req_check), 7a, 7b, Req 4; Δ so STACK cùng seed, SE bootstrap.
  - 3 dòng: vi (b) cho STACK và W+X; en (b1 thô / đã xử lý) cho mọi arm.
  - Tệp dài en (`p4_tepdai_dev_en`, amilong).
- **Kết quả** → `experts/P4/dem/N1111_Q02_WX.md`, tự ghi CONTEXT.
- **Smoke `00_q02_wx_smoke`:** rc 0. X trên STACK seed 0, en (b1) thô 0/53, đã xử lý 10/607, giống nền. Tệp dài en đều > 20 s nên X / A2 không chạm tới (28/38, 30/54 không đổi).
- **W chưa đo được trên tệp dài:** không có điểm whisper trên các bộ đó.
- **Job chính `30_q02_wx_cham`:** ETA thực ≈ 100 phút chạy. Nó xếp sau khoảng 90 job `00_` của q06 / q09, cộng thời gian chờ khoá `run_serial`.
