# h03b — Cổng CPU (0) hướng A: encoder giấy phép mở ở mối ghép tiếng Việt

Chạy 09–10/11. Đây là cổng (0) của hướng A trong `h03_ghep_tieng_viet.md` (§2.2, §7, §11). **Mọi số là [thăm dò]**, không phải số chính thức `ghep_thu`. Mã và số thô (ngoài kho): `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/nc0911/h03b/` (`h03b.py`, `run.sh`, `pos.pkl`, `feat_*.npz`, `probe.pkl`, `q.log`).

**Tóm tắt.**
- whisper-small (Apache-2.0) **tầng 4**, cửa sổ ±0,6 s, là biểu diễn mở duy nhất hơn khung hệ thống trên vi với âm khớp E3: AUC 0,782 so với 0,730, **Δ +0,052 (SE 0,022, ≈ 2,4 SE)**. Trên en thì gần hoà (−0,018 ± 0,022).
- Lợi thế +0,07…+0,09 của wav2vec2-vi trong p7 cũ **không lặp lại** khi âm được khớp: L8 chỉ được +0,011 (0,025). Với âm ngẫu nhiên kiểu p7, nó cũng chỉ −0,003 (0,028).
- RTF đo 1 luồng, chạy đến L4, quanh 3 ứng viên mỗi 16 s: 0,035 cpu-s/s với tệp 10 s, 0,020 với tệp 300 s, nhưng **0,119** với tệp 3 s.
- Kết luận cổng: **ĐẠT phần AUC** (sát ngưỡng, có rủi ro chọn-tốt-nhất). **Phần RTF đạt có điều kiện**: không đo được trên 4 luồng, và tệp 3 s là điểm yếu. Chi tiết ở §4.

## 1. Thiết kế

### 1.1 Chỗ đổi so với brief gốc
- **Máy reboot 20:57 ngày 09/11, xoá sạch scratchpad trong /tmp**, gồm cả `h03/p7.py` và `rec_t5_0.004.pkl`. Vì vậy mã được viết lại theo đúng mô tả p7 ở h03 §2.2. Tệp không còn chọn từ `rec_t5` nữa mà lấy thẳng từ manifest `natvi` / `naten`, nên tập tệp **khác p7**.
- **Luật CPU mới**, áp từ sau reboot: `taskset -c 36 nice -n 19`, OMP / MKL / OPENBLAS = 1, `torch.set_num_threads(1)`, các bước chạy tuần tự. Hệ quả:
  - RTF chỉ đo **1 luồng**, không đo 4 luồng như brief gốc; không ngoại suy sang 4 luồng.
  - Bỏ cửa sổ ±1,5 s, chỉ giữ ±0,6 s đúng như §7.
  - Số mép giảm về 320 mỗi ngôn ngữ (vẫn ≥ 300).
- Âm có 3 loại thay vì 2 của p7: khớp E3 (M, âm A chính của cổng), nhảy mức (B), ngẫu nhiên (R, đúng như âm A của p7, giữ lại để so với p7).

### 1.2 Dữ liệu
- **Lọc tệp**: manifest `natvi` / `naten`, `meta.source ≠ vss`, `k1.decision ∉ {04, tu_choi}` (không VSS), không `lockbox`, có `xlsr_frames`. Cắt 20 s đầu như p7. Không dùng `p4_suatay_claude`.
- **Dương**: 160 tệp ngẫu nhiên mỗi ngôn ngữ, mỗi tệp đúng 1 thao tác `03_ghep_giong_that` (`ghep_thay` / `ghep_chen` / `_ky`). Lấy 2 mép start / end, cách mép tệp ≥ 10 khung. Được **320 mép vi, 320 mép en**.
- **Âm M (khớp E3)**: chỗ trong tệp `nguyen_ban` khớp với từng mép dương theo ba điều kiện.
  - **cùng nguồn** (celeb / vox với vi; voxp / edacc / ami với en);
  - **cùng bin độ dài ngừng**: lặng là khung 20 ms thấp hơn p95 dB của tệp 30 dB; độ dài đoạn lặng ±1 khung quanh vị trí được chia bin log2: 0 = không ngừng, 1…5 tương ứng 20 ms … ≥ 320 ms;
  - **|dB cục bộ (±3 khung) − dB của dương| ≤ 1,5**.

  Mỗi dương lấy 2 âm, tối đa 6 âm mỗi tệp thật, rút từ 180 tệp thật ngẫu nhiên mỗi ngôn ngữ. Được vi 640 âm (đủ cho mọi dương) và en 612 âm (13 dương không tìm được âm). **Kiểm tra khớp**: probe trên chính hai số (bin ngừng, dB) cho AUC 0,416 (vi) và 0,438 (en) với M, tức ngừng và mức không còn mang tín hiệu.
- **Âm B**: 2 chỗ nhảy mức lớn nhất (chập [1,1,1,−1,−1,−1]/3 trên dB) của mỗi tệp thật đã dùng cho M: vi 332, en 340. **Âm R**: 2 chỗ ngẫu nhiên mỗi tệp: vi 332, en 340.
- Người nói: vi 79, en 177.

### 1.3 Encoder, tầng, cửa sổ
| encoder | giấy phép (đã kiểm thẻ HF) | tầng đo |
|---|---|---|
| `vinai/PhoWhisper-base` | bsd-3-clause | L2 / L4 / L6 (encoder 6 tầng) |
| `vinai/PhoWhisper-small` | bsd-3-clause | L4 / L8 / L12 |
| `openai/whisper-small` | apache-2.0 (thẻ HF; GitHub là MIT) | L4 / L8 / L12 |
| `nguyenvulebinh/wav2vec2-base-vietnamese-250h` | CC BY-NC-SA, **chỉ đo** (đối chứng) | L4 / L8 / L12 |
| khung hệ thống XLS-R Gustking L12 PCA64 (`xlsr_frames`) | Apache-2.0 | (đối chứng) |

Lₙ là `hidden_states[n]` của HF, tức đầu ra tầng n; riêng tầng cuối đã qua `layer_norm`.

**Cách đưa audio vào Whisper**: encoder Whisper nhận 3000 khung mel (30 s). Có hai chế độ.
- **F (cả tệp)**: tệp ≤ 20 s → log-mel chuẩn đệm tới 30 s (`WhisperFeatureExtractor` mặc định), lấy T khung đầu. Cách dùng này đúng chuẩn, nhưng mỗi lần chạy tốn đủ 30 s.
- **W06 (cửa sổ)**: cắt ±0,6 s (1,2 s = 120 khung mel = 60 khung encoder) quanh vị trí, sát vào mép tệp nếu cần. Log-mel chỉ tính trên cửa sổ, **không đệm 30 s**. Bảng nhúng vị trí sin được cắt còn 60 vị trí đầu (đặt `max_source_positions` = 60), giống `audio_ctx` của whisper.cpp. Chuẩn hoá log-mel (kẹp max − 8) do đó tính trên riêng cửa sổ. Dương và âm đi qua đúng cùng một đường. Với wav2vec2, W06 chỉ đơn giản là chạy trên cửa sổ.

Khung encoder 20 ms của Whisper và wav2vec2 trùng lưới với khung dB 20 ms.

### 1.4 Probe
Giống p7: |tb 5 khung trái − tb 5 khung phải| → chuẩn hoá → PCA 32 (khi số chiều > 32) → logistic C 0,05, GroupKFold 5 theo người nói, OOF.
- **SE**: bootstrap theo cụm người nói, 300 lần, trên điểm OOF.
- **Δ**: hiệu AUC so với XLS-R trên cùng các dòng, SE **ghép cặp** từ cùng bootstrap.

## 2. Bảng AUC [thăm dò]
Mỗi ô là AUC (SE) · Δ so với XLS-R (SE ghép cặp). A = M là âm khớp E3, A+B = M ∪ B, R = âm ngẫu nhiên như âm A của p7.

**vi** (dương 320; âm M 640, B 332, R 332; 79 người nói)

| biểu diễn | chế độ | A = M (khớp E3) | B | A+B | R (p7 cũ) |
|---|---|---|---|---|---|
| xlsr_L12pca | F | 0,730 (0,020) | 0,857 (0,017) | 0,749 (0,020) | 0,741 (0,022) |
| stat_ngung_dB | - | 0,416 (0,021) · Δ -0,314 (0,030) | 0,601 (0,038) · Δ -0,256 (0,035) | 0,492 (0,028) · Δ -0,257 (0,034) | 0,387 (0,031) · Δ -0,354 (0,036) |
| phow_base_L2 | F | 0,703 (0,022) · Δ -0,027 (0,023) | 0,899 (0,013) · Δ +0,042 (0,019) | 0,732 (0,017) · Δ -0,018 (0,026) | 0,691 (0,023) · Δ -0,050 (0,023) |
| phow_base_L2 | W06 | 0,737 (0,020) · Δ +0,007 (0,023) | 0,904 (0,015) · Δ +0,047 (0,018) | 0,739 (0,019) · Δ -0,011 (0,029) | 0,751 (0,020) · Δ +0,010 (0,021) |
| phow_base_L4 | F | 0,625 (0,022) · Δ -0,105 (0,028) | 0,835 (0,020) · Δ -0,023 (0,019) | 0,677 (0,019) · Δ -0,072 (0,024) | 0,600 (0,023) · Δ -0,141 (0,032) |
| phow_base_L4 | W06 | 0,591 (0,018) · Δ -0,139 (0,028) | 0,835 (0,021) · Δ -0,022 (0,022) | 0,666 (0,017) · Δ -0,084 (0,028) | 0,597 (0,024) · Δ -0,145 (0,028) |
| phow_base_L6 | F | 0,656 (0,020) · Δ -0,073 (0,029) | 0,799 (0,024) · Δ -0,059 (0,025) | 0,650 (0,026) · Δ -0,099 (0,031) | 0,620 (0,023) · Δ -0,121 (0,029) |
| phow_base_L6 | W06 | 0,624 (0,024) · Δ -0,106 (0,033) | 0,808 (0,022) · Δ -0,049 (0,022) | 0,662 (0,021) · Δ -0,087 (0,026) | 0,634 (0,023) · Δ -0,107 (0,030) |
| phow_small_L4 | F | 0,697 (0,023) · Δ -0,032 (0,028) | 0,906 (0,013) · Δ +0,048 (0,019) | 0,739 (0,018) · Δ -0,011 (0,030) | 0,728 (0,019) · Δ -0,014 (0,023) |
| phow_small_L4 | W06 | 0,755 (0,019) · Δ +0,025 (0,021) | 0,922 (0,012) · Δ +0,065 (0,017) | 0,788 (0,014) · Δ +0,039 (0,025) | 0,743 (0,019) · Δ +0,002 (0,020) |
| phow_small_L8 | F | 0,684 (0,017) · Δ -0,046 (0,021) | 0,883 (0,015) · Δ +0,026 (0,016) | 0,745 (0,017) · Δ -0,005 (0,024) | 0,716 (0,021) · Δ -0,025 (0,026) |
| phow_small_L8 | W06 | 0,692 (0,021) · Δ -0,038 (0,029) | 0,890 (0,016) · Δ +0,033 (0,019) | 0,727 (0,017) · Δ -0,023 (0,025) | 0,717 (0,017) · Δ -0,025 (0,025) |
| phow_small_L12 | F | 0,743 (0,021) · Δ +0,013 (0,025) | 0,845 (0,021) · Δ -0,012 (0,022) | 0,775 (0,020) · Δ +0,025 (0,027) | 0,737 (0,023) · Δ -0,004 (0,031) |
| phow_small_L12 | W06 | 0,676 (0,023) · Δ -0,054 (0,030) | 0,834 (0,019) · Δ -0,023 (0,020) | 0,720 (0,019) · Δ -0,029 (0,029) | 0,681 (0,025) · Δ -0,060 (0,035) |
| wh_small_L4 | F | 0,717 (0,022) · Δ -0,013 (0,025) | 0,907 (0,013) · Δ +0,050 (0,018) | 0,767 (0,016) · Δ +0,017 (0,028) | 0,749 (0,018) · Δ +0,007 (0,021) |
| wh_small_L4 | W06 | **0,782 (0,021) · Δ +0,052 (0,022)** | **0,915 (0,014) · Δ +0,058 (0,018)** | **0,796 (0,014) · Δ +0,046 (0,024)** | **0,792 (0,018) · Δ +0,050 (0,021)** |
| wh_small_L8 | F | 0,703 (0,018) · Δ -0,027 (0,021) | 0,857 (0,018) · Δ -0,000 (0,020) | 0,746 (0,017) · Δ -0,003 (0,022) | 0,720 (0,021) · Δ -0,021 (0,024) |
| wh_small_L8 | W06 | 0,665 (0,019) · Δ -0,065 (0,027) | 0,864 (0,019) · Δ +0,007 (0,019) | 0,735 (0,015) · Δ -0,015 (0,025) | 0,678 (0,023) · Δ -0,064 (0,033) |
| wh_small_L12 | F | 0,748 (0,019) · Δ +0,018 (0,026) | 0,837 (0,023) · Δ -0,020 (0,026) | 0,757 (0,021) · Δ +0,008 (0,028) | 0,727 (0,024) · Δ -0,014 (0,030) |
| wh_small_L12 | W06 | 0,660 (0,022) · Δ -0,070 (0,029) | 0,827 (0,018) · Δ -0,030 (0,021) | 0,697 (0,018) · Δ -0,053 (0,027) | 0,677 (0,022) · Δ -0,065 (0,029) |
| w2v_vi_L4 | F | 0,684 (0,021) · Δ -0,046 (0,023) | 0,831 (0,022) · Δ -0,026 (0,021) | 0,713 (0,019) · Δ -0,036 (0,028) | 0,703 (0,022) · Δ -0,039 (0,025) |
| w2v_vi_L4 | W06 | 0,621 (0,021) · Δ -0,108 (0,025) | 0,842 (0,019) · Δ -0,016 (0,020) | 0,668 (0,018) · Δ -0,082 (0,025) | 0,695 (0,019) · Δ -0,046 (0,025) |
| w2v_vi_L8 | F | 0,741 (0,017) · Δ +0,011 (0,025) | 0,880 (0,016) · Δ +0,022 (0,021) | 0,780 (0,018) · Δ +0,031 (0,025) | 0,739 (0,023) · Δ -0,003 (0,028) |
| w2v_vi_L8 | W06 | 0,742 (0,020) · Δ +0,012 (0,027) | 0,880 (0,019) · Δ +0,023 (0,020) | 0,784 (0,019) · Δ +0,035 (0,025) | 0,742 (0,022) · Δ +0,001 (0,028) |
| w2v_vi_L12 | F | 0,720 (0,019) · Δ -0,009 (0,024) | 0,818 (0,021) · Δ -0,039 (0,022) | 0,717 (0,018) · Δ -0,032 (0,022) | 0,721 (0,021) · Δ -0,020 (0,029) |
| w2v_vi_L12 | W06 | 0,689 (0,021) · Δ -0,041 (0,024) | 0,817 (0,019) · Δ -0,040 (0,022) | 0,703 (0,016) · Δ -0,047 (0,020) | 0,722 (0,018) · Δ -0,019 (0,029) |

**en** (dương 320; âm M 612, B 340, R 340; 177 người nói)

| biểu diễn | chế độ | A = M (khớp E3) | B | A+B | R (p7 cũ) |
|---|---|---|---|---|---|
| xlsr_L12pca | F | 0,766 (0,019) | 0,919 (0,013) | 0,759 (0,017) | 0,740 (0,022) |
| stat_ngung_dB | - | 0,438 (0,028) · Δ -0,328 (0,034) | 0,736 (0,021) · Δ -0,182 (0,019) | 0,587 (0,021) · Δ -0,172 (0,029) | 0,496 (0,027) · Δ -0,244 (0,032) |
| phow_base_L2 | F | 0,655 (0,021) · Δ -0,112 (0,027) | 0,935 (0,014) · Δ +0,017 (0,011) | 0,667 (0,016) · Δ -0,092 (0,020) | 0,639 (0,024) · Δ -0,101 (0,024) |
| phow_base_L2 | W06 | 0,717 (0,019) · Δ -0,049 (0,024) | 0,947 (0,010) · Δ +0,029 (0,010) | 0,721 (0,014) · Δ -0,038 (0,021) | 0,714 (0,025) · Δ -0,027 (0,026) |
| phow_base_L4 | F | 0,618 (0,021) · Δ -0,148 (0,027) | 0,919 (0,013) · Δ +0,000 (0,012) | 0,672 (0,014) · Δ -0,087 (0,022) | 0,585 (0,023) · Δ -0,156 (0,030) |
| phow_base_L4 | W06 | 0,642 (0,020) · Δ -0,124 (0,026) | 0,927 (0,011) · Δ +0,008 (0,013) | 0,671 (0,016) · Δ -0,088 (0,023) | 0,610 (0,025) · Δ -0,131 (0,030) |
| phow_base_L6 | F | 0,589 (0,019) · Δ -0,178 (0,024) | 0,885 (0,017) · Δ -0,034 (0,014) | 0,643 (0,018) · Δ -0,116 (0,021) | 0,557 (0,023) · Δ -0,183 (0,027) |
| phow_base_L6 | W06 | 0,621 (0,021) · Δ -0,145 (0,028) | 0,880 (0,017) · Δ -0,038 (0,014) | 0,676 (0,020) · Δ -0,083 (0,021) | 0,545 (0,024) · Δ -0,195 (0,031) |
| phow_small_L4 | F | 0,688 (0,020) · Δ -0,078 (0,025) | 0,936 (0,013) · Δ +0,017 (0,010) | 0,702 (0,016) · Δ -0,057 (0,021) | 0,644 (0,024) · Δ -0,096 (0,024) |
| phow_small_L4 | W06 | 0,729 (0,017) · Δ -0,037 (0,021) | 0,941 (0,011) · Δ +0,022 (0,011) | 0,720 (0,015) · Δ -0,039 (0,021) | 0,733 (0,023) · Δ -0,007 (0,026) |
| phow_small_L8 | F | 0,688 (0,022) · Δ -0,079 (0,028) | 0,934 (0,012) · Δ +0,015 (0,011) | 0,716 (0,016) · Δ -0,043 (0,019) | 0,666 (0,021) · Δ -0,074 (0,026) |
| phow_small_L8 | W06 | 0,670 (0,020) · Δ -0,096 (0,025) | 0,929 (0,012) · Δ +0,010 (0,011) | 0,706 (0,018) · Δ -0,053 (0,021) | 0,641 (0,021) · Δ -0,099 (0,027) |
| phow_small_L12 | F | 0,695 (0,023) · Δ -0,071 (0,029) | 0,902 (0,014) · Δ -0,016 (0,013) | 0,737 (0,018) · Δ -0,022 (0,019) | 0,658 (0,021) · Δ -0,082 (0,028) |
| phow_small_L12 | W06 | 0,608 (0,024) · Δ -0,159 (0,032) | 0,892 (0,017) · Δ -0,027 (0,014) | 0,689 (0,019) · Δ -0,070 (0,023) | 0,632 (0,021) · Δ -0,108 (0,027) |
| wh_small_L4 | F | 0,698 (0,020) · Δ -0,068 (0,024) | 0,936 (0,012) · Δ +0,017 (0,010) | 0,705 (0,018) · Δ -0,054 (0,020) | 0,677 (0,023) · Δ -0,063 (0,026) |
| wh_small_L4 | W06 | 0,748 (0,017) · Δ -0,018 (0,022) | 0,952 (0,009) · Δ +0,033 (0,011) | 0,741 (0,014) · Δ -0,018 (0,018) | 0,763 (0,018) · Δ +0,023 (0,022) |
| wh_small_L8 | F | 0,699 (0,020) · Δ -0,068 (0,026) | 0,931 (0,012) · Δ +0,012 (0,011) | 0,745 (0,017) · Δ -0,014 (0,020) | 0,685 (0,024) · Δ -0,056 (0,028) |
| wh_small_L8 | W06 | 0,673 (0,019) · Δ -0,094 (0,024) | 0,926 (0,013) · Δ +0,007 (0,010) | 0,733 (0,018) · Δ -0,026 (0,021) | 0,616 (0,022) · Δ -0,124 (0,024) |
| wh_small_L12 | F | 0,744 (0,018) · Δ -0,022 (0,025) | 0,907 (0,014) · Δ -0,012 (0,012) | 0,751 (0,017) · Δ -0,008 (0,020) | 0,731 (0,020) · Δ -0,009 (0,024) |
| wh_small_L12 | W06 | 0,715 (0,020) · Δ -0,052 (0,028) | 0,902 (0,014) · Δ -0,017 (0,014) | 0,723 (0,018) · Δ -0,036 (0,022) | 0,726 (0,020) · Δ -0,014 (0,030) |
| w2v_vi_L4 | F | 0,652 (0,020) · Δ -0,114 (0,024) | 0,897 (0,016) · Δ -0,022 (0,013) | 0,647 (0,017) · Δ -0,112 (0,021) | 0,585 (0,024) · Δ -0,155 (0,024) |
| w2v_vi_L4 | W06 | 0,633 (0,019) · Δ -0,134 (0,022) | 0,896 (0,019) · Δ -0,022 (0,015) | 0,607 (0,018) · Δ -0,152 (0,020) | 0,583 (0,024) · Δ -0,157 (0,027) |
| w2v_vi_L8 | F | 0,640 (0,019) · Δ -0,126 (0,025) | 0,916 (0,014) · Δ -0,002 (0,013) | 0,687 (0,019) · Δ -0,072 (0,021) | 0,598 (0,022) · Δ -0,143 (0,028) |
| w2v_vi_L8 | W06 | 0,580 (0,021) · Δ -0,186 (0,029) | 0,904 (0,015) · Δ -0,014 (0,014) | 0,678 (0,018) · Δ -0,081 (0,019) | 0,593 (0,022) · Δ -0,147 (0,028) |
| w2v_vi_L12 | F | 0,609 (0,020) · Δ -0,158 (0,027) | 0,886 (0,017) · Δ -0,032 (0,015) | 0,671 (0,017) · Δ -0,088 (0,021) | 0,532 (0,023) · Δ -0,208 (0,031) |
| w2v_vi_L12 | W06 | 0,579 (0,019) · Δ -0,188 (0,028) | 0,910 (0,015) · Δ -0,008 (0,014) | 0,677 (0,015) · Δ -0,082 (0,021) | 0,462 (0,025) · Δ -0,278 (0,032) |

Đọc bảng:
- Trên vi, chỉ **whisper-small L4 W06** hơn XLS-R ≥ 2 SE ở âm M, và nó dương ở cả bốn cột: M +0,052 (0,022), B +0,058 (0,018), A+B +0,046 (0,024), R +0,050 (0,021). Hai biểu diễn có hướng tương tự nhưng yếu hơn là PhoWhisper-small L4 W06 (M +0,025 ± 0,021) và PhoWhisper-base L2 W06 (+0,007).
- **Tầng nông thắng.** Cả ba encoder Whisper đều tốt nhất ở tầng đầu và tụt dần lên tầng cuối. Với tầng nông, W06 tốt hơn F: whisper-small L4 W06 0,782 so với F 0,717. Ở tầng sâu thì ngược lại.
- PhoWhisper (tinh chỉnh ASR tiếng Việt) **không** hơn whisper-small gốc. Lần này không thấy lợi thế từ «học bằng tiếng Việt».
- **p7 không lặp lại.** Trong p7 cũ, w2v-vi L8 hơn XLS-R +0,07…+0,09 trên vi. Ở đây, với âm khớp E3 (M), L8 F chỉ được **+0,011 (0,025)**, L8 W06 +0,012 (0,027). Với âm ngẫu nhiên kiểu p7 (R), cũng chỉ −0,003 / +0,001. Mẫu bắt chéo trên en vẫn còn (w2v-vi thua XLS-R 0,11…0,19 ở M), nhưng phần lợi trên vi thì không. Lần đo này có tập tệp khác p7 và n lớn hơn (320 so với 140 mép), nên nhiều khả năng con số p7 là nhiễu mẫu nhỏ cộng âm chưa khớp. Đây là suy luận, chưa kiểm.
- Âm B (nhảy mức) dễ hơn M nhiều với mọi biểu diễn (0,80–0,95). M là âm khó đúng nghĩa.

## 3. RTF [thăm dò, đo 1 luồng]
- **Điều kiện đo**: `taskset -c 36 nice -n 19`, 1 luồng torch, máy đang chạy việc khác (load 6–10 lúc đo cả 12 tầng, 57–61 lúc đo L4).
- **Âm thanh**: ghép các tệp `nguyen_ban` vi thành 300 s, rồi cắt 3 / 10 / 300 s.
- **Các chế độ đo**:
  - `full`: khúc 30 s; với Whisper mỗi khúc đệm chuẩn 30 s.
  - `cand_W06`: 3 × ⌈L / 16 s⌉ cửa sổ ±0,6 s, gộp một lô, gồm cả thời gian tính log-mel.
- **Cách đo**: trung vị của 3 lần (1 lần với 300 s). cpu-s/s là CPU của tiến trình chia cho số giây âm thanh, ít phụ thuộc tải hơn wall.

| encoder | chế độ | 3 s wall / cpu-s/s | 10 s | 300 s |
|---|---|---|---|---|
| PhoWhisper-base (6 tầng) | full | 0,633 / 0,632 | 0,194 / 0,194 | 0,065 / 0,065 |
| PhoWhisper-base (6 tầng) | cand_W06 | 0,058 / 0,058 | 0,019 / 0,019 | 0,011 / 0,011 |
| PhoWhisper-small (12 tầng) | full | 2,411 / 2,409 | 0,731 / 0,731 | 0,252 / 0,252 |
| PhoWhisper-small (12 tầng) | cand_W06 | 0,240 / 0,240 | 0,076 / 0,076 | 0,047 / 0,047 |
| whisper-small (12 tầng) | full | 2,479 / 2,477 | 0,730 / 0,729 | 0,249 / 0,248 |
| whisper-small (12 tầng) | cand_W06 | 0,247 / 0,246 | 0,073 / 0,073 | 0,046 / 0,046 |
| **whisper-small, chạy đến L4** (`encoder.layers[:4]`) | cand_W06 | **0,142 / 0,119** | **0,040 / 0,035** | **0,025 / 0,021** |
| PhoWhisper-small, chạy đến L4 | cand_W06 | 0,115 / 0,114 | 0,034 / 0,034 | 0,020 / 0,020 |
| wav2vec2-vi (NC, đối chứng) | full | 0,343 / 0,343 | 0,341 / 0,340 | 0,383 / 0,383 |
| wav2vec2-vi (NC, đối chứng) | cand_W06 | 0,387 / 0,387 | 0,117 / 0,117 | 0,075 / 0,075 |

- **Chế độ F không chạy được** cho Whisper: một tệp 3 s tốn bằng một tệp 30 s. Chỉ W06 có nghĩa khi triển khai.
- **Cắt còn L4 chỉ giảm khoảng 0,47×** so với 12 tầng, chứ không phải 1/3, vì log-mel, conv đầu vào và overhead mỗi lô không giảm theo số tầng.
- **Tệp 3 s là ca xấu nhất**: 3 cửa sổ 1,2 s cho 3 s âm thanh, tức chạy encoder trên 3,6 s mỗi 3 s.
- Hai encoder small cùng kiến trúc nên số L4 gần bằng nhau. Chênh wall / cpu của whisper-small L4 là do máy tải 60 lúc đo.

## 4. Kết luận cổng
Tiêu chí của brief: encoder mở trên vi hơn khung hệ thống ≥ 2 SE (âm khớp E3), và RTF đủ nhỏ để chạy quanh ≤ 3 ứng viên mỗi 16 s. Tiêu chí h03 §11 (A-0): Δ ≥ +0,04, CI 95 % không chứa 0, RTF trên 4 nhân ≤ 0,03.

- **AUC: ĐẠT.** whisper-small L4 W06 vi M có Δ +0,052, SE ghép cặp 0,022, tức 2,4 SE. CI 95 % ≈ [+0,009; +0,095] không chứa 0, và Δ ≥ +0,04. Hai lưu ý:
  - **Rủi ro chọn-tốt-nhất**: đây là ô tốt nhất trong 18 biểu diễn mở (3 encoder × 3 tầng × 2 chế độ). Ngưỡng 2,4 SE chưa hiệu chỉnh cho việc chọn này. Ủng hộ cho hiệu ứng thật: cùng biểu diễn này dương ở cả B / A+B / R, và nằm trong một mẫu nhất quán (tầng nông + cửa sổ tốt nhất ở cả ba encoder Whisper). Nhưng các cột đều dùng chung tập dương.
  - Trên en, biểu diễn này không hơn XLS-R (M −0,018 ± 0,022). Đây không còn là «bắt chéo vi-đặc thù» kiểu p7; thông tin trực giao với XLS-R chỉ thấy rõ trên vi.
- **RTF: ĐẠT CÓ ĐIỀU KIỆN, chưa chốt được theo đúng tiêu chí.**
  - Đo 1 luồng, chạy đến L4, cand_W06: 0,035 cpu-s/s (10 s) và 0,020 (300 s), dưới 0,06 dù chỉ 1 luồng. Nhưng 0,06 là ngân sách của **cả hệ thống**, và tệp 3 s cần 0,119 cpu-s/s.
  - Ngưỡng «≤ 0,03 trên 4 nhân» của §11 cần số 4 luồng, nên lần này không kiểm được, và không ngoại suy.
  - Phần ngân sách mà các thành phần hiện có đã dùng không được đo ở đây.

**Quyết định đề xuất**: cho đi tiếp bước (1), vì trích đặc trưng ngoại tuyến không phụ thuộc RTF. Hai điều kiện:
- (a) trước khi tốn GPU, lặp lại probe whisper-small L4 W06 trên một mẫu tệp mới (seed khác, không trùng 320 mép này) để gỡ rủi ro chọn-tốt-nhất. Việc này rẻ: chỉ W06, 4 tầng, 1 nhân.
- (b) RTF triển khai chốt sau A-1 bằng phép đo 4 luồng thật khi được phép, kèm luật giới hạn số cửa sổ cho tệp ngắn.

## 5. Đề xuất cho bước (1)–(3) của h03 §7 (nếu (a) giữ được dấu)
- **(1) Trích đặc trưng.**
  - **Encoder**: `openai/whisper-small`, chỉ `encoder.layers[:4]`, bỏ decoder.
  - **Đặc trưng**: lấy đầu ra tầng 4 **trước** `layer_norm` cuối. Khi cắt còn 4 tầng, HF sẽ áp `layer_norm` lên `hidden_states[4]`, nên phải thay `layer_norm` bằng `Identity` để khớp đặc trưng đã probe.
  - **Cửa sổ**: ±0,6 s quanh mỗi ứng viên, log-mel tính trên riêng cửa sổ, nhúng vị trí cắt còn 60 vị trí, không đệm 30 s.
  - **Ứng viên**: ≤ 3 ứng viên fuse1 mỗi 16 s, cho natvi / naten và 15 bộ P4.
  - **Dự phòng**: PhoWhisper-small L4 W06 (BSD-3) yếu hơn (+0,025), chỉ giữ nếu (a) cho whisper-small tụt.
  - Không dùng tầng 8 / 12 hay chế độ F.
- **(2) Đầu nhỏ theo fold.** Mỗi fold k, học trên fold ≠ k, giữ OOF theo người nói. Đầu học đúng như probe: |tb 5 trái − tb 5 phải| → chuẩn hoá → PCA 32 → logistic C 0,05. Có thể thử MLP 1 lớp nếu logistic bão hoà. Ra 3 cột tại mỗi ứng viên:
  - logit;
  - ‖L − R‖ chuẩn hoá;
  - z cục bộ của logit so với các ứng viên cùng tệp.
- **(3) Thành viên `--ft-dt`.** Thêm thành viên `vissl` (ba cột trên) vào `cham_bo_moi.py --ft-dt …` → `vfdt6`. Rồi làm t6 = ghép vfdt6 + xoá tb 7 bản, chấm chính thức như h03 §7 (`ghep_thu --name p4_t6 …`, `bao_3_dong*.py`) với cổng A-1 của h03 §11 (vi (b) 7a ≥ 0,682, vu oan, en 7a ≥ 0,82, 7b không tụt > 0,01, 3 seed HGB).
- **RTF khi nộp**: đo 1 luồng, L4 cand_W06 thêm 0,035 cpu-s/s cho tệp 10 s và 0,119 cho tệp 3 s. Nếu ngân sách không đủ, cần đo lại (không có số ở đây):
  - giảm số cửa sổ cho tệp ngắn;
  - hoặc chưng cất L4 sang CNN nhỏ (h09).

## 6. Thời gian chạy (1 nhân, core 36)
| bước | thời gian |
|---|---|
| chọn tệp + khớp âm (prep) | 23 s |
| XLS-R (đọc khung có sẵn) | 10 s |
| PhoWhisper-base trích (656 tệp, F + W06) | 29 phút |
| wav2vec2-vi trích | 189 phút |
| PhoWhisper-small trích | 243 phút |
| whisper-small trích | 103 phút |
| probe (25 biểu diễn × 2 ngôn ngữ × 4 loại âm, bootstrap 300) | 7 phút |
| RTF 4 encoder × 3 độ dài (12 tầng) | 9 phút |
| RTF L4 (whisper-small + PhoWhisper-small) | 2 phút |
| **tổng hàng đợi chính** | 21:43 → 07:27, ≈ 9 giờ 44 phút; thêm 2 phút RTF L4 lúc 11:44 |

PhoWhisper-small và whisper-small cùng kiến trúc mà chênh 2,4× thời gian. Nguyên nhân là tải máy dao động trong đêm, không phải do mô hình.
