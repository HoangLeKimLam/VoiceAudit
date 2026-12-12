# C2F — ngữ điệu F0 qua mối xoá (định giá mức ứng viên, 5 fold)

Viết 06/12 23:23, TRƯỚC khi tính bất kỳ số nào trên tệp sửa của natvi. Hướng: `HUONG_FABLE_0612.md` §C2 (4b của #446), cổng chép nguyên văn CONTEXT #525. Mã: `experts/P4/n1206/c2f/c2f.py`. Cache: `experts/P4/cache/n1206_c2f/`. Báo cáo: `experts/P4/dem/N1206_C2F.md`. Job: `9f_c2f_NN_*`.

## Số đã thấy trước khi đặt cổng

- Chỉ đếm, chưa có điểm nào: `ung.pkl` (cây DU) vi không VSS 3 307 đỉnh (fold 0: 756 · 1: 679 · 2: 620 · 3: 508 · 4: 744), trên tệp thật 485 đỉnh. B1: 7 560 mối + 7 560 sinh đôi. `tam_b1.pkl` 78 834 hàng (nhóm a 8 107 · b 24 122 · c 26 099 · d 5 386 · e 15 120).
- Từ báo cáo C1W (`dem/N1206_C1W.md`): fold 0 có 154 mối xoá vi bản gốc; nhóm fade ≥ 20 ms gần như không bắt được. Tổng 5 fold 502 mối (theo cổng #525).
- Chưa đọc cột `h6w6b2m3_*`, chưa tính F0 ở bất kỳ vị trí nào.

## Cổng (chép nguyên văn CONTEXT #525, không đổi)

- **Cổng định giá C1 (mức ứng viên, 5 fold, nền DU, TB 3 nền `vft4v / vft4vs1 / vft4vs2`):** cột gộp `z_H6 + 1,0 × z_F0` (z chuẩn hoá trên đỉnh ứng viên của tệp thật thuộc fold học; λ = 1 đặt trước), ngưỡng mỗi fold = max-theo-tệp cao thứ 3 của tệp thật, phải bắt **≥ +40 mối xoá vi / 502** so với cột hiện hành ở cùng luật. Trượt ⇒ ĐÓNG: không dựng bound, không chạy thước cuối.
- **Nếu C1 qua, cổng nhận trên thước cuối (A2X + A1R, TB 3 nền):** tệp thật vi (vg + v03, tổng 3 nền) ≤ DU + 1; 7b vi ≥ DU + 0,020; 7a vi và 10g vi ≥ DU − 0,005; en không đổi (chỉ vi). Nếu tới bước này: DỪNG, báo phiên chính trước khi dựng bound.

## Bản (chốt trước, một lần chạy, không quét)

### F0 và năng lượng
- Đọc sóng ±1,2 s quanh vị trí (đệm 0 ở mép tệp), 16 kHz mono.
- F0: Praat qua `parselmouth` `Sound.to_pitch_ac(time_step=0.01, pitch_floor=70, pitch_ceiling=400)` (tham số mặc định khác của Praat). Khung hữu thanh = F0 > 0. Đổi sang semitone `12·log2(F0/100)`. (Không dùng `librosa.yin` — #425 / #442 segfault numba; Praat cho sẵn cờ hữu thanh.)
- Năng lượng: dB `10·log10(mean(x²) + 1e-10)` trên cửa sổ 25 ms tại đúng các mốc thời gian khung pitch.

### Đặc trưng tại vị trí t (13 cột; thiếu ⇒ NaN)
Trái L = khung hữu thanh trong [t − 1,0; t − 0,02] s, phải R = [t + 0,02; t + 1,0] s; «sát mốc» = 0,3 s gần t nhất của mỗi bên.
1. `nL`, `nR`: số khung hữu thanh mỗi bên trong 1,0 s.
2. `gap`: (khung hữu thanh đầu tiên sau t) − (khung hữu thanh cuối trước t), tìm trong ±1,0 s; không có bên nào ⇒ 2,0.
3. `dnear`: trung vị st của 5 khung hữu thanh đầu bên phải sát mốc − trung vị 5 khung cuối bên trái sát mốc (có dấu); `adnear` = |dnear|.
4. `eL`: st phải-sát-mốc − ngoại suy tuyến tính của bên trái (khớp trên L, ≥ 5 khung) tới thời điểm trung vị của 5 khung phải đó; `eR`: tương tự chiều ngược (st trái-sát-mốc − ngoại suy của bên phải). Có dấu.
5. `dslope`: độ dốc R − độ dốc L (st/s).
6. `dlevel`: TB st R − TB st L (1,0 s) — «declination reset» là dương.
7. `dE`: TB dB khung hữu thanh phải sát mốc − trái sát mốc; `dEall`: TB dB mọi khung 0,3 s phải − trái.
8. `resL`, `resR`: độ lệch chuẩn phần dư của hai đường khớp.

### Mô hình z_F0
- `sklearn HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=40, random_state=0)`; z_F0 thô = `decision_function` (log-odds).
- Dữ liệu học (chỉ vi, không VSS, CHỈ fold ≠ fold chấm; fold = fold người nói của từng bảng: `ung.pkl` / `items_nat` / `sinh.json` / `tam_b1.pkl`):
  - Dương: (P1) mối B1 vi (`sinh.json`, `tc`); (P2) mối xoá natvi mọi cfg (gồm `app_*`) tại `joint`.
  - Âm: (N1) sinh đôi B1 vi (`host_wav`, `tc_host`); (N2) hàng `tam_b1` y = 0, tệp thật vi không VSS, nhóm ≠ e; (N3) đỉnh H6 trên tệp thật vi (`ung.pkl`, tâm khung `(t + 0,5) × 0,02`).
  - Trọng số mẫu chốt: mỗi nguồn dương tổng trọng số 1 (P1, P2), mỗi nguồn âm tổng 2/3 (N1, N2, N3) ⇒ dương 2 = âm 2.
- Không dùng bộ chỉ-chấm / sửa tay / VSS. Không dùng cột H6 làm đặc trưng.
- Mô hình ngoài cho fold k: học trên mọi fold ≠ k, chấm đỉnh H6 vi fold k + mốc xoá vi fold k (mốc chỉ để báo AUC).
- **Hiệu chuẩn z (lồng):** với mỗi j ≠ k, mô hình trong học trên fold ∉ {k, j}, chấm đỉnh H6 tệp thật vi fold j ⇒ điểm ngoài mẫu cho mọi đỉnh tệp thật của fold học. z_F0 = (điểm − TB) / sd trên các điểm đó; z_H6 = (logit cột − TB) / sd trên cùng đỉnh (cột OOF, logit `X0.lg`).

### Chấm cổng C1
- Bộ 502 (đếm 23:25, trước mọi điểm): mối xoá natvi bản gốc (id có trong cột), không VSS, BỎ tệp có `meta.k1.decision ∈ {04, tu_choi}` (thước coi là Constraint, không chấm) ⇒ fold 0–4: 145 / 97 / 82 / 95 / 83 = **502** (bản C1W 537 = lẫn 35 mối của tệp K1 04). Tệp thật dùng đặt ngưỡng và hiệu chuẩn z: cùng luật bỏ K1 04 / tu_choi.
- Mỗi nền s ∈ {vft4v, vft4vs1, vft4vs2}: cột hiện hành = `h6w6b2m3_<s>[id][t, 1]` (cây DU) tại đỉnh; thiếu ⇒ −99.
- Mỗi fold k: ngưỡng = giá trị cao thứ 3 trong max-theo-tệp của tệp thật vi fold k (trên đỉnh ứng viên), riêng cho cột hiện hành và cột gộp. Mối xoá (natvi vi bản gốc = id có trong cột, không VSS) được bắt nếu có đỉnh cùng tệp, |t − joint| ≤ 0,5 s, điểm ≥ ngưỡng.
- Δ = Σ_fold bắt(gộp) − Σ_fold bắt(hiện hành), TB 3 nền. **QUA nếu Δ ≥ +40.**
- Báo kèm (KHÔNG đặt trước, không dùng để chọn): AUC z_F0 (mốc xoá so với đỉnh tệp thật) theo nhóm fade 0 / ≤ 5 / ≤ 20 / > 20 / kỹ; số bắt theo nhóm; số mối chỉ cột gộp bắt (cột hiện hành không); cột z_F0 riêng ở cùng luật ngưỡng.

## Kết quả (06/12 23:38; chi tiết `experts/P4/dem/N1206_C2F.md`)

- **Cổng C1: Δ TB 3 nền = −86,3 mối / 502** (vft4v 266 → 165, vft4vs1 254 → 169, vft4vs2 255 → 182; cần ≥ +40) ⇒ **TRƯỢT ⇒ ĐÓNG**. Không dựng bound, không thước cuối.
- Báo kèm (không đặt trước): AUC z_F0 mốc xoá so với đỉnh tệp thật: tất cả 0,610; fade 0 0,642; 5 0,622; 20 0,580; 30–50 0,559; kỹ 0,548. Tại đỉnh H6 khớp mối 0,554. B1 so với sinh đôi (fold 0 ngoài mẫu) 0,663. Đối chứng nhiễu N(0,1) cùng mã: Δ −30.
- Không đổi cổng, không quét tham số. Đếm lại bộ 502 (bỏ tệp K1 04 / tu_choi) làm 23:25, trước mọi điểm.
