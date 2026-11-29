# r1_ghep_vi — 7a ghép vi ≥ 0,80, Req 10 ghép vi ≥ 0,78, giữ Req 11 vi (12/11/2026)

Agent P4, khoá r1_ghep_vi. Nền = REF = ZW+X0+W+X 1 seed (bound `gt_p4_q02_zwxx0_<s>_ns005`), @ 0,5 %/kênh, 3 seed nền vft4v / vft4vs1 / vft4vs2.
Mã: `experts/P4/n1112/r1_ghep_vi/`. Bảng chấm: `experts/P4/dem/N1112_R1_GHEP_VI.md`.

## 1. Nghiên cứu (17:00–17:10, trước mọi số mới)
**Đã đọc:** BRIEF n1112, q01 (phân rã 7a), q13 (Req 10 ≈ 0,92·R; cần thành viên AUC riêng ≈ 0,91 độc lập), q14 (bảng C1–C6), q15, N1112_RTF_BAG2 §3–4, bag3, distill.

**Quan sát then chốt (số cũ, không phải số mới):**
- q14: **C4** (bag3 + G1 + cổng W en + cổng X0 0,1) QUA MỌI mục chất lượng: 7a vi 0,813 / 0,803 / 0,789 · TB 0,8018 (2/3 ≥ 0,80), vu oan ghép 14 → 13; chỉ BẠI RTF: vi mọi tệp 0,0703 (> 0,060).
- Chi phí thêm của bag3 = 2 seed × (A1 + Zip) chạy trên **mọi đỉnh G1** (p nền ≥ 0,1; 0,084 đỉnh/s). Nhưng ở 0,5 %, ngưỡng đơn đỉnh vi nằm ở logit ≈ 2,5 (p ≈ 0,92, #213). Một đỉnh mà điểm chồng 1 seed còn xa ngưỡng thì 2 seed nữa (corr s0/s1 0,89–0,955) gần như không thể đưa nó qua ngưỡng. ⇒ Phần lớn RTF của bag3 chi cho đỉnh không thể đổi kết quả.
- Mọi cổng đã đóng (G1, cổng W / X0, #220–#223) đều cổng theo **p nền vft4v** hoặc theo kênh. **Chưa ai cổng các seed thêm theo điểm chồng 1 seed (tầng hai)** — tức «cascade»: chạy seed thêm chỉ khi điểm gộp sau tầng 1 đã cao. Đây là đòn bẩy RTF mới, không phải bagging mới (chất lượng ≈ C4 đã đo), cũng không phải cổng p nền.
- Req 10 ghép vi: q13 chứng minh trong khung hiện tại cần thành viên AUC riêng ≈ 0,91, độc lập. Bagging (C4) chỉ +0,005. Cascade giải phóng RTF ⇒ lần đầu có chỗ cho **thành viên khác nền thứ ba** (chỉ chạy trên đỉnh tầng 2). Nền đã có: XLS-R (wav2vec2, đa ngữ, LoRA), whisper-small (log-mel, ASR), Zipformer (fbank, ASR vi). Chưa có: **SSL dạng sóng học khử ồn/chồng tiếng (WavLM)** — pretrain khác (gated rel. pos., denoising), dữ liệu khác (Libri-Light/GigaSpeech/VoxPopuli, en). Giấy phép mô hình MIT (`microsoft/wavlm-base-plus`). Học trên dữ liệu P4 sẵn có (cùng bảng ứng viên `ung.pkl`, nhãn, fold như A1).

## 2. Hướng chọn
- **H1 — Cascade tầng 2 cho bag3** (CPU, 0 GPU): giữ đúng C4, nhưng seed s1, s2 của A1 và Zipformer chỉ chạy trên đỉnh vi qua G1 **và** p chồng 1 seed (tầng 1 = vft + λ·z(A1 s0) + λ·z(Zip s0), đúng công thức gộp) ≥ g. Đỉnh dưới g giữ điểm chồng 1 seed. Hằng số z của từng tầng như bản không cổng.
- **H2 — Thành viên thứ ba WavLM-base-plus** (GPU, bước 0 fold 0): 6 tầng đầu tinh chỉnh, cửa sổ sóng ±0,6 s quanh ứng viên, đầu như A1 (trái / phải / |trái − phải| 5 khung), cùng `ung.pkl`, lr 2e-5, 3 epoch, seed 0. Gộp muộn λ 0,5 như mọi thành viên. Chạy theo cascade (chỉ đỉnh tầng 2) để vừa RTF.

## 3. Cổng ĐẶT TRƯỚC (ghi 12/11 17:12, trước mọi số mới của H1 / H2)

### H1 — cascade
- **Chọn g chỉ bằng RTF (không nhìn nhãn / chất lượng):** g = giá trị NHỎ NHẤT trong lưới {0,05; 0,1; 0,2; 0,3; 0,5; 0,7; 0,9} sao cho RTF S-b TB vi mọi tệp ≤ **0,057** (lề 0,003 dưới trần 0,060), tính bằng phương pháp q12/q14 (số đỉnh theo tệp từ OOF seed vft4v × chi phí lô 4 luồng thật §3 N1112_RTF_BAG2): vi = cp(A1, n_G1) + cp(Zip, n_G1) + 2·[cp(A1, n_g) + cp(Zip, n_g)] + cp(Zip, n_X0@0,1). en = C4 (0,0377). Không g nào đạt ⇒ H1 dừng.
- **Kiểm tái lập (bước 0):** g = 0 phải trùng cột 0 của `q14_rtf_cong/oof/c4_<s>.pkl` (max|Δ| ≤ 1e-3) cả 3 seed; g = 1,01 phải là bản 1 seed có G1. Trượt ⇒ dừng, sửa.
- **Cổng nhận** (so REF cùng seed, @ 0,5 %, `wx.do_bound` A2X như q14; cột xoá = `x0g10_<s>` như C4):
  1. 7a vi TB Δ ≥ **+0,003** (như #220; Δ ghép cặp cùng tệp nên SE Δ ≪ SE 7a ≈ 0,01; q14 C4 seed-sd Δ ≈ 0,007) và **không seed nào Δ < −0,005**.
  2. Vu oan (b) ghép tổng 3 seed ≤ REF + 1 (≤ 15); vu oan 03 (b) tổng ≤ REF + 1.
  3. 7b vi / en TB ≥ REF − 0,01; Req 10 ghép vi / en, Req 10 xoá vi / en TB ≥ REF − 0,005; **Req 11 ghép vi TB ≥ REF − 0,005**.
  4. RTF S-b vi mọi tệp ≤ 0,060 và en ≤ 0,060 (theo cách chọn g ở trên).
- **Báo «7a vi ĐẠT»** chỉ khi TB ≥ 0,80 VÀ ≥ 2/3 seed ≥ 0,80, vu oan (b) ghép mỗi seed ≤ REF.

### H1 bước 0 — kết quả (17:19): BẠI RTF
Tái lập C4 khớp (vi mọi tệp 0,0703, vi thật 0,0410). Cổng dưới g không đủ: g 0,05 / 0,1 / 0,2 / 0,3 / 0,5 / 0,7 / 0,9 → 0,0701 / 0,0694 / 0,0686 / 0,0679 / 0,0669 / 0,0654 / **0,0631** (> 0,057). Lý do (thăm dò không nhãn, seed vft4v): 83 % đỉnh G1 vi có p chồng 1 seed ≥ 0,5, 48 % ≥ 0,99 — chi phí bag3 nằm ở đỉnh tệp sửa đã bắt CHẮC, không phải đỉnh yếu. ⇒ H1 dừng; job `20_r1_ghep_vi_k` thoát rc 0 không chấm.

### H1b — cascade theo DẢI quanh ngưỡng (đặt 17:24, sau H1 bước 0, TRƯỚC mọi số chất lượng)
- Thăm dò không nhãn: ngưỡng đơn đỉnh ≈ T = phân vị 99,5 % của max logit chồng 1 seed theo tệp THẬT vi (T ≈ 4,4); |logit bag3 − logit 1 seed| trên đỉnh G1: trung vị 0,32, p90 0,87, p99 1,64. Đỉnh xa T hơn ~1,6 logit không thể đổi phía ngưỡng nhờ bag3.
- **Cấu hình:** như H1 nhưng tầng 2 chỉ chạy trên đỉnh G1 có logit chồng 1 seed trong [T − w, T + w); T tính trên tệp thật của chính seed nền. Ngoài dải giữ điểm 1 seed.
- **Chọn w chỉ bằng RTF:** w = giá trị LỚN NHẤT trong {2,0; 1,75; 1,5; 1,25; 1,0} có RTF S-b vi mọi tệp ≤ 0,057. Không w nào ⇒ H1b dừng.
- **Cổng nhận:** y nguyên 4 mục cổng H1 (so REF cùng seed), cột xoá `x0g10`, en = C4. Báo «7a vi ĐẠT» theo cùng luật.

### H2 — WavLM thành viên thứ ba
- **Smoke:** `selftest` + học fold 0 200 bước, ra số hữu hạn.
- **Bước 0 (fold 0, vi không VSS, đỉnh vft4v p > 2e-4 trong `ung.pkl`, cùng định nghĩa nhãn ≤ 100 ms):** gọi S1 = logit chồng 1 seed (vft + A1 s0 + Zip s0, công thức `he_so`), S3 = chồng bag3, SW = S1 + 0,5·sv·z(WavLM). ĐẠT khi CẢ BA:
  (a) AUC ứng viên vi của WavLM ≥ 0,80;
  (b) ΔAUC đuôi (đỉnh S1 có p ≥ 0,5) của SW so S1 ≥ ΔAUC đuôi của S3 so S1 (bag3 là thứ đã cho +0,004 7a ⇒ WavLM phải mang ít nhất chừng ấy thông tin với 1 lượt chạy);
  (c) corr logit WavLM với S1 trên đỉnh âm tệp thật ≤ 0,5.
  Báo kèm (không là cổng): ΔAUC mọi đỉnh, AUC đuôi, cổng q13 cho Req 10 (ΔAUC ≥ +0,02 và AUC đuôi ≥ 0,91), AUC theo tầng fade ≥ 30 ms / *_ky.
- **Cổng nhận H2** (chỉ khi bước 0 ĐẠT; 5 fold): cùng 4 mục cổng H1, so với bản tốt nhất đã nhận (H1 nếu nhận, không thì REF), với WavLM chạy theo cascade cùng g của H1 (RTF tính lại, vẫn ≤ 0,060 vi; nếu không vừa ⇒ chọn g lớn hơn theo cùng luật RTF ≤ 0,057, trước khi chấm). Thêm: Req 10 ghép vi TB Δ ≥ +0,005 để báo «có lãi Req 10».

## 4. Kết quả

### 4.1 H1b — cascade dải T ± w (job `20_r1_ghep_vi_kb`, 17:30–17:38) — **BẠI cổng (1), sát nút**
- RTF chọn w = 2,0 (lớn nhất trong lưới): vi mọi tệp **0,0532** (C4 0,0703, REF 0,0479), vi thật 0,0351; en = C4 0,0377. Kiểm tái lập g 0 ≡ C4: max|Δ| 0 cả 3 seed. T = 4,40 / 5,15 / 5,55 (s0 / s1 / s2); đỉnh vi tầng 2 1 818 / 1 595 / 1 567 trên ≈ 4 180 đỉnh G1.
- Chất lượng @ 0,5 % (REF → C4 → **K**), `experts/P4/dem/N1112_R1_GHEP_VI.md`:

| seed | 7a vi REF / C4 / **K** | Req 10 ghép vi REF / K | Req 11 vi REF / K | vu oan ghép (b) REF / K |
|---|---|---|---|---|
| vft4v | 0,8026 / 0,8132 / **0,8118** | 0,6960 / 0,6994 | 0,804 / 0,794 | 5 / 5 |
| vft4vs1 | 0,7988 / 0,8028 / **0,7998** | 0,6814 / 0,6870 | 0,811 / 0,808 | 4 / 4 |
| vft4vs2 | 0,7927 / 0,7894 / **0,7899** | 0,6497 / 0,6486 | 0,803 / 0,809 | 5 / 4 |
| **TB** | 0,7980 / 0,8018 / **0,8005** | 0,6757 / 0,6783 | 0,806 / 0,804 | 14 / 13 |

- Cổng: (1) 7a vi TB Δ **+0,0025 < +0,003 ❌**; không seed < −0,005 ✅ (min −0,0028); (2) vu oan ghép 13 ≤ 15, 03 25 ≤ 28 ✅; (3) 7b, Req 10 ghép / xoá vi–en, Req 11 vi (−0,002) ✅; (4) RTF ✅. ⇒ **H1b BẠI**; 7a vi K 1/3 seed ≥ 0,80 (s1 0,7998) ⇒ **7a vi CHƯA ĐẠT**.
- Đọc: dải giữ 66 % lãi của C4 (+0,0025 / +0,0038) với RTF 0,053. Phần mất (−0,0013) nằm ở s1 (0,8028 → 0,7998): bag3 còn đổi kết quả ở đỉnh ngoài dải ±2 logit — qua giải mã A1 / cặp A2 (dùng điểm đỉnh dưới ngưỡng đơn) chứ không chỉ qua ngưỡng đơn đỉnh. Không chỉnh w / T sau khi thấy số (chọn trên nhiễu dev; SE 7a ≈ 0,01).

### 4.2 H2 — WavLM bước 0 (đang chạy khi bàn giao, 18:47)
- Cache sóng ±0,6 s xong (`experts/P4/cache/n1112_r1_ghep_vi/wav.npy`, 26 239 cửa sổ, 1,0 GB).
- Lần 1 lỗi (`masked_spec_embed` None khi SpecAugment) → tắt SpecAugment; lần 2 treo IO (mmap ngẫu nhiên trên NAS) → nạp RAM; lần 3 = job `00_0uutien_r1_ghep_vi_b0` (GPU 4000, ETA 20). Kết quả cổng: dòng `BUOC0_DAT` / `BUOC0_BAI` cuối `experts/P4/dem/hang/log/00_0uutien_r1_ghep_vi_b0.log`.
- Chỉ khi ĐẠT mới học 5 fold (`wl hoc --fold 1..4`) rồi gộp cascade cùng w 2,0 và chấm theo cổng §3 H2. Chưa có job 5 fold nào trong hàng.
