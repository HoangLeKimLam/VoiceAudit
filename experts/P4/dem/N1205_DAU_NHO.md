# N1205 — Đầu nhỏ trên hidden state ctx của P0 thay FT-4v (khả thi + bước 0 + pilot fold 0)

05/12, CONTEXT #469: làn P4 RTF ≈ 0,97 (CPU), 88 % là hai lượt FT-4v (12 tầng LoRA riêng). Đòn bẩy 1–2 (ghép int8 dùng lại đầu xoá; H1 cửa sổ) còn ≈ 0,22. Muốn ≤ 0,06 phải bỏ hẳn lượt FT-4v: thay bằng đầu nhỏ trên hidden state mà thân P0 đã tính.

Mã: `experts/P4/n1205/dau_nho/` — `b0.py` (thước trung gian + cổng pilot), `dn.py` (mô hình / học / chấm / RTF), `bao_pilot.sh` (báo + sinh job 5 fold nếu qua).

## 1. Kiểm kê ctx (cái P0 tính sẵn)

- **Thân P0** (`Product.encode`, bản xuất `he_thong_p1`): XLS-R 12 tầng ĐÔNG BĂNG (`Gustking/wav2vec2-large-xlsr-deepfake-audio-classification`, int8 động trong sản phẩm), khúc 32 s chồng 2 s, khung 20 ms (50 khung/s), **tính đủ hs[0..12]** (1024 chiều) cho mỗi khúc. Giữ lại: hs[12] → z (PCA 64, cache `data_labels/realistic_v4/xlsr_frames/<id>.npy`, 110 k tệp, 7,3 GB); thống kê gộp mean/std các tầng `LAYERS`; FT-2 (6 tầng học từ hs[6]) → xác suất (T, 6).
- **Hợp đồng ctx hiện tại** (`h6i8_v1/score.py`): P4 chỉ nhận `hidden_states[0]` hoặc `hs0_khuc` (+ `fuse1`, tuỳ chọn `ft2`, `z`). hs[1..12] **không** được chuyển: P0 tính rồi bỏ theo khúc.
- **Cache cho OOF:** chỉ có z (PCA 64 của hs[12]). hs[k] đủ 1024 chiều **không** cache; cache đủ 13 tầng cho 52 h tập học ≈ 9,4 M khung × 13 × 2 KB ≈ 250 GB — không làm (đĩa kitchen 1 827 / 2 000 GiB). ⇒ Học **trực tuyến**: thân đông băng chạy GPU fp16 trên cửa sổ 4 s như FT-4v (chỉ lan truyền xuôi), không cần cache.
- **Tích hợp sản phẩm** (đổi hợp đồng — phải hỏi P0): hoặc P0 gọi đầu P4 trong vòng khúc của `encode` (hook mỗi khúc), hoặc chuyển tổng có trọng số của P4 (1 tensor (T, 1024)) thay vì 13 tầng (13 tầng × 300 s × fp32 ≈ 0,8 GB RAM — không chấp nhận với trần 8 GB).

## 2. Bước 0 (đã chạy, CPU): thước trung gian fold 0 + cận dưới «đầu đông băng 1 tầng»

Tập: natvi / naten fold 0, cfg gốc, **bỏ mọi tệp nguồn VSS**: 1 733 tệp (vi: 576 mốc ghép / 154 mối xoá / 133 tệp thật; en: 416 / 109 / 138). AUC khung: dương = nhãn D.labels (± 60 ms), âm = nền. **R@b**: mốc → max điểm trong ± 0,2 s; tệp thật → max cả tệp; ngưỡng = phân vị (1 − b) «higher» của tệp thật (b = ngân sách tệp thật bị báo). Mã `b0.py`; bảng `cache/n1205_dau_nho/b0.md`.

### vi

| mô hình | ghép AUC | ghép R@1% | R@2% | R@5% | xoá AUC | xoá R@1% | R@2% | R@5% |
|---|---|---|---|---|---|---|---|---|
| FT-4v fp32 (đầu ghép sản phẩm) | 0.9869 | 0.679 | 0.689 | 0.769 | 0.9258 | 0.195 | 0.351 | 0.403 |
| FT-4v int8 (đầu xoá sản phẩm) | 0.9860 | 0.672 | 0.740 | 0.780 | 0.9253 | 0.188 | 0.318 | 0.338 |
| FT-2 (P0, 6 tầng học từ hs[6]) | 0.9758 | 0.316 | 0.458 | 0.658 | 0.8972 | 0.227 | 0.266 | 0.318 |
| fuse1 (P0) | 0.9839 | 0.418 | 0.585 | 0.639 | 0.9042 | 0.169 | 0.260 | 0.325 |
| **TCN đông băng hs[12] PCA64 (P0)** | 0.9617 | 0.309 | 0.332 | 0.505 | 0.8602 | 0.097 | 0.104 | 0.130 |
| FT-4v6 (LoRA tầng 6–11 từ hs[6]) | 0.9823 | 0.504 | 0.523 | 0.684 | 0.9259 | 0.156 | 0.175 | 0.208 |
| FT-3b (học cả tầng 7–12) | 0.9762 | 0.408 | 0.641 | 0.698 | 0.8948 | 0.110 | 0.143 | 0.266 |

### en

| mô hình | ghép AUC | ghép R@1% | R@2% | R@5% | xoá AUC | xoá R@1% | R@2% | R@5% |
|---|---|---|---|---|---|---|---|---|
| FT-4v fp32 | 0.9888 | 0.683 | 0.702 | 0.837 | 0.9888 | 0.303 | 0.376 | 0.578 |
| FT-4v int8 | 0.9878 | 0.700 | 0.714 | 0.825 | 0.9912 | 0.385 | 0.404 | 0.578 |
| FT-2 (P0) | 0.9798 | 0.526 | 0.551 | 0.688 | 0.9731 | 0.404 | 0.468 | 0.551 |
| fuse1 (P0) | 0.9920 | 0.589 | 0.647 | 0.750 | 0.9779 | 0.505 | 0.505 | 0.615 |
| TCN đông băng hs[12] PCA64 (P0) | 0.9789 | 0.558 | 0.560 | 0.611 | 0.9545 | 0.257 | 0.284 | 0.312 |
| FT-4v6 | 0.9804 | 0.599 | 0.625 | 0.642 | 0.9712 | 0.257 | 0.358 | 0.468 |
| FT-3b | 0.9783 | 0.579 | 0.630 | 0.798 | 0.9535 | 0.468 | 0.468 | 0.642 |

**Đọc:** AUC khung gần bão hoà (0,96–0,99) nên ít phân biệt; R ở ngân sách tệp thật mới tách mô hình. Đầu đông băng 1 tầng (TCN trên hs[12] PCA64) chỉ bằng ½ FT-4v ở ghép vi (R@2% 0,33 vs 0,69) và ⅓ ở xoá vi. Ngay FT-4v6 (học 6 tầng trên, nửa chi phí) đã tụt ghép vi 0,69 → 0,52, xoá vi 0,35 → 0,18 ⇒ **thông tin mối nằm ở tầng thấp và cần học tầng thấp**. Tiên nghiệm cho đầu nhỏ trên thân đông băng: THẤP; pilot đo xem đọc đủ 13 tầng (không nén PCA) + chưng cất từ FT-4v gỡ được bao nhiêu. Ghi chú phụ: R@1% chỉ dựa 1–2 tệp thật (133 tệp) — nhiễu; cổng dùng TB(R@2%, R@5%).

## 3. Thiết kế (dn.py)

- Thân XLS-R đông băng (fp16 GPU khi học / chấm OOF; int8 động CPU trong sản phẩm) → hs[0..12].
- **A:** h = LN(Σ_k softmax(w)_k · hs[k] / s_k) (s_k = RMS cố định của tầng k, đặt 1 lần từ 8 lô đầu; 1 LN/khung thay vì 13) → trừ trung vị theo khúc (như FT) → LN + Linear 1024→64 → đặc trưng bước nhảy log1p(|Δ|/trung vị) → TCN của P0 (96 kênh, 6 khối giãn) → 7 lớp như FT-4v (cột ghép = lớp 1, xoá = lớp 2; làm mượt D.smooth như OOF FT).
- **B:** như A nhưng Linear 1024→256 → 2 lớp transformer nhẹ (d 256, 4 đầu, ff 512) → Linear 256→64 → bước nhảy → TCN.
- **Học** = công thức FT-4v (`ft4.train4`, `run_ft4vs2_fold.sh`): tập FTM.setup(fold) + `FT3_THEM=p4_hoc_ft3` (fold ≠ k, cùng nhãn T.make_labels vùng 2), cửa sổ 4 s, lô 4 sạch + 4 biến dạng (`FT4_KIEU=vang:0.7,vang_on:0.3`, `rir_bank_day`), loss = CE(trò(sạch)) + 1,0 · KL(thầy(sạch) ‖ trò(biến dạng)), **thầy = FT-4v cùng fold** (đông băng), 8 epoch, AdamW + OneCycle lr 1,5e-3 (lr đầu của FT-4v). Không dùng bộ chỉ-chấm / sửa tay.
- Đo GPU 05/12 (smoke 200 tệp): torch đỉnh 1 403 MiB (khai 2 200), ≈ 150 bước/phút dưới tải ⇒ ≈ 19 phút/epoch, 8 epoch ≈ 2,5 h/kiểu/fold; chia 4 khúc 2 epoch (tiếp tục được: opt / sched / rng).
- **RTF đầu (CPU 4 luồng, không tính thân, tệp 300 s = 10 khúc 32 s):** đo 05/12 dưới tải ~40/40 nhân: A 0,045, B 0,059 — phóng đại nặng (TCN 96 kênh 1 600 khung đo 0,53 s/khúc, ~10× số FLOP); đo lại bằng job `98_dn_05_rtf` (ghi tải máy). Ước theo FLOP: A ≈ 0,003–0,005, B ≈ 0,006–0,01.

## 4. Cổng (ĐẶT TRƯỚC, 05/12 trước khi chạy pilot)

**Pilot fold 0** (thước trung gian mục 2, `b0.cong`; mR = TB(R@2%, R@5%); tham chiếu ghép = FT-4v fp32, xoá = FT-4v int8):
- vi: ghép AUC ≥ ref − 0,005 **và** ghép mR ≥ ref − 0,04 (≥ 0,689); xoá AUC ≥ ref − 0,01 **và** xoá mR ≥ ref − 0,04 (≥ 0,288).
- en: ghép mR ≥ ref − 0,06 (≥ 0,709); xoá mR ≥ ref − 0,06 (≥ 0,431).
- **Mở 5 fold** khi ít nhất một kiểu QUA tất cả; cả hai QUA → kiểu có ghép vi mR cao hơn (bằng → A, rẻ hơn). Cả hai TRƯỢT ⇒ đóng hướng ở bước này, không học thêm fold.
- Kèm: kiểm int8 — 20 tệp chấm lại bằng thân quantize_dynamic qint8 CPU (như sản phẩm), báo |Δp| p95 / max (chỉ báo, không cổng).

**Cổng nhận** (sau 5 fold, thay đầu vào chuỗi FBGME3_W6B2M3 + A1R, thước cuối, giải mã A2X; TB nền như #468): 7a vi ≥ 0,80 (dưới ⇒ báo P0 trước khi chọn bản); 10g vi tụt ≤ 0,005; 7b vi tụt ≤ 0,01; tệp thật bị báo (v03 + vg, vi + en) không tăng; RTF thêm (CPU 4 luồng) báo kèm. Đạt ⇒ đề xuất P0 đổi hợp đồng ctx (mục 1). Việc thay vào chuỗi (cây gương như VA_i8g, liên kết `boundary_oof_ft4v{h,q}_f*` → `oof_dn<K>_f*`) dựng sau khi pilot qua.

## 5. Job (runner `hang_doi_0512d.sh`, `experts/P4/dem/hang/cho/`)

| job | việc | GPU khai | ETA |
|---|---|---|---|
| `98_dn_05_rtf` | RTF đầu A / B ×3, ghi tải máy | 0 | 15 phút |
| `98_dn_10..13_A_e{0,2,4,6}` | học A fold 0, 2 epoch/khúc (xích DEP) | 2 200 | 4 × ~45 phút |
| `98_dn_15..18_B_e{0,2,4,6}` | học B fold 0 (chạy song song A) | 2 200 | 4 × ~45 phút |
| `98_dn_20_cham_A`, `98_dn_21_cham_B` | chấm 1 733 tệp (`ids_f0.json`) + kiểm int8 | 2 000 | ~20 phút |
| `98_dn_30_bao` | thước + cổng pilot → mục dưới; QUA ⇒ tự sinh `98_dn_4{1..4}_<K>_e*` (học fold 1–4) + `98_dn_5{0..4}_cham_<K>` (chấm đủ 5 fold) | 0 | 5 phút |

Pilot ≈ 3–3,5 h sau khi được phát (A, B song song); 5 fold thêm ≈ 4 × 3 h nếu chạy tuần tự (song song theo VRAM trống).

## Kết quả pilot fold 0 (05/12 19:37)

1733 tep chung (thieu theo mo hinh: {'FT-4v (fp32)': 0, 'FT-4v int8 (q)': 0, 'FT-2 (P0)': 0, 'fuse1 (P0)': 0, 'TCN dong bang hs[12] PCA64 (P0)': 0, 'DN-A': 0, 'DN-B': 0})

### vi (fold 0, goc, khong VSS)

| mo hinh | ghep AUC | ghep R@1% | R@2% | R@5% | xoa AUC | xoa R@1% | R@2% | R@5% | tep |
|---|---|---|---|---|---|---|---|---|---|
| FT-4v (fp32) | 0.9869 | 0.6788 | 0.6892 | 0.7691 | 0.9258 | 0.1948 | 0.3506 | 0.4026 | moc g/x 576/154, that 133 |
| FT-4v int8 (q) | 0.9860 | 0.6719 | 0.7396 | 0.7795 | 0.9253 | 0.1883 | 0.3182 | 0.3377 | moc g/x 576/154, that 133 |
| FT-2 (P0) | 0.9758 | 0.3160 | 0.4583 | 0.6580 | 0.8972 | 0.2273 | 0.2662 | 0.3182 | moc g/x 576/154, that 133 |
| fuse1 (P0) | 0.9839 | 0.4184 | 0.5851 | 0.6389 | 0.9042 | 0.1688 | 0.2597 | 0.3247 | moc g/x 576/154, that 133 |
| TCN dong bang hs[12] PCA64 (P0) | 0.9617 | 0.3090 | 0.3316 | 0.5052 | 0.8602 | 0.0974 | 0.1039 | 0.1299 | moc g/x 576/154, that 133 |
| DN-A | 0.9828 | 0.4149 | 0.4792 | 0.5747 | 0.9298 | 0.0974 | 0.1039 | 0.1948 | moc g/x 576/154, that 133 |
| DN-B | 0.9770 | 0.3785 | 0.4080 | 0.4931 | 0.9349 | 0.0714 | 0.1429 | 0.1818 | moc g/x 576/154, that 133 |

### en (fold 0, goc, khong VSS)

| mo hinh | ghep AUC | ghep R@1% | R@2% | R@5% | xoa AUC | xoa R@1% | R@2% | R@5% | tep |
|---|---|---|---|---|---|---|---|---|---|
| FT-4v (fp32) | 0.9888 | 0.6827 | 0.7019 | 0.8365 | 0.9888 | 0.3028 | 0.3761 | 0.5780 | moc g/x 416/109, that 138 |
| FT-4v int8 (q) | 0.9878 | 0.6995 | 0.7139 | 0.8245 | 0.9912 | 0.3853 | 0.4037 | 0.5780 | moc g/x 416/109, that 138 |
| FT-2 (P0) | 0.9798 | 0.5264 | 0.5505 | 0.6875 | 0.9731 | 0.4037 | 0.4679 | 0.5505 | moc g/x 416/109, that 138 |
| fuse1 (P0) | 0.9920 | 0.5889 | 0.6466 | 0.7500 | 0.9779 | 0.5046 | 0.5046 | 0.6147 | moc g/x 416/109, that 138 |
| TCN dong bang hs[12] PCA64 (P0) | 0.9789 | 0.5577 | 0.5601 | 0.6106 | 0.9545 | 0.2569 | 0.2844 | 0.3119 | moc g/x 416/109, that 138 |
| DN-A | 0.9817 | 0.3462 | 0.4183 | 0.5529 | 0.9662 | 0.1927 | 0.2110 | 0.2661 | moc g/x 416/109, that 138 |
| DN-B | 0.9805 | 0.3125 | 0.3654 | 0.4832 | 0.9844 | 0.1376 | 0.1560 | 0.2294 | moc g/x 416/109, that 138 |


**Cong pilot DN-A: TRUOT**

- DN-A vi ghep AUC: 0.9828 vs san 0.9819 ✅
- DN-A vi ghep mR: 0.5269 vs san 0.6892 ❌
- DN-A vi xoa AUC: 0.9298 vs san 0.9153 ✅
- DN-A vi xoa mR: 0.1494 vs san 0.2879 ❌
- DN-A en ghep mR: 0.4856 vs san 0.7092 ❌
- DN-A en xoa mR: 0.2385 vs san 0.4308 ❌

**Cong pilot DN-B: TRUOT**

- DN-B vi ghep AUC: 0.9770 vs san 0.9819 ❌
- DN-B vi ghep mR: 0.4505 vs san 0.6892 ❌
- DN-B vi xoa AUC: 0.9349 vs san 0.9153 ✅
- DN-B vi xoa mR: 0.1623 vs san 0.2879 ❌
- DN-B en ghep mR: 0.4243 vs san 0.7092 ❌
- DN-B en xoa mR: 0.1927 vs san 0.4308 ❌

- KIEM_INT8 20 tep: |dp| cot ghep/xoa p95 0.0081 p99 0.0542 max 0.3735
- KIEM_INT8 20 tep: |dp| cot ghep/xoa p95 0.0250 p99 0.0837 max 0.4323
- **Pilot TRƯỢT cả A và B ⇒ không mở 5 fold (đặt trước).**
