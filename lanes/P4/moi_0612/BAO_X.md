# BAO X — A3: mất mát nhắm đuôi tệp thật cho LoRA cột xoá W6B2 (11/12)

Luồng X (HUONG_NGOAI_1112 §1, hướng A3; phần 2 = B1 nếu còn giờ). Mã: `experts/P4/n1211/x/`. Báo cáo: `experts/P4/dem/N1211_X.md`. Job `9h_x_NN_…`.
Ghi lúc 11/12 ~09:55, TRƯỚC khi xếp job học nào của luồng. Chưa có số nào của luồng.

## 1. Bản (một bản, không quét)

Mã `experts/P4/n1211/x/ssl_ft8x.py` = bản chép `n1116/vong_1118/ssl_ft8.py`, chỉ đổi mất mát trong `hoc` (diff: hàm `l_top`, 4 dòng trong `hoc`, thêm kiểm trong `selftest`). Mọi thứ khác GIỮ như W6B2 (job `9b2_20_hoc_f0`, #375 / #438): bảng `cache/n1120_b2/tam_b2.pkl` (kho gốc), `FT8_K=6 FT8_DOAN=6 FT8_TAM=0.75 FT8_ONLINE=1 FT8_HOP=2`, LoRA r16 tầng 7–18, ep 2, bs 32, lr 3e-4, OneCycle, thứ tự lô theo (fold, epoch, seed) y nguyên, seed `FT_SEED` 0 / 1 / 2.

Mất mát mỗi lô: ℒ = BCE + λ·ℒ_top, với
- ℒ_top = (1/|P|) Σ_{i∈P} log(1 + Σ_{j∈N} exp(τs·(M_j − s_i + m))).
- P = hàng dương của lô (y = 1); s_i = logit của hàng.
- N = các tệp thật có hàng âm trong lô; hàng âm của ℒ_top = `real` ∧ y = 0 ∧ KHÔNG `vss`.
- M_j = (1/β)·log Σ_{hàng k của tệp j trong lô} exp(β·logit_k) (smooth-max theo tệp trong lô; mỗi hàng là một cửa sổ 6 s quanh một tâm).
- Lô không có dương hoặc không có âm tệp thật ⇒ ℒ_top = 0.
- **λ = 0,2; β = 5; τs = 2; m = 1** (đơn vị logit). Cố định, không quét, không chọn lại.

Lý do chọn số (trước mọi số đo): BCE là TB trên 32 hàng nên mỗi hàng dương nhận gradient ~1/32; ℒ_top TB trên ~1–2 dương / lô nên mỗi dương nhận tới τs ⇒ λ 0,2 cho số hạng đuôi trội cỡ vài lần BCE mà BCE vẫn giữ thang logit. τs 2 làm Σ_j gần với «âm khó nhất trong lô». m 1 logit. β 5 gần max khi một tệp có nhiều hàng.

Về VSS: BCE giữ đúng bảng hàng của W6B2 (bảng này có hàng nguồn VSS của natvi làm âm, như mọi mô hình P4 từ trước) để so sánh sạch: chỉ đổi mất mát. Số hạng MỚI ℒ_top không học từ hàng VSS. Không học trên bộ sửa tay, `p4_dieukien*`, `p4_vangtruoc`, `p4_xacnhan_ngoai`, lockbox (bảng tam_b2 không chứa các bộ này).

## 2. Cổng bước 0 — pilot fold 0, seed 0 (đặt trước số)

Học `ssl_ft8x.py hoc --fold 0 --tag _w6b2x` (seed 0) ⇒ `cache/n1211_x/m_w6b2x_f0.pt`. Chấm lại hàng (a) của `tam_b2` cây DU (= ứng viên `ung.pkl`) fold 0 bằng mô hình này, như `n1205/i8du/w6b2_cham.py` ⇒ `cache/n1211_x/oof_ft_w6b2x_p0.npy`.

Cột so sánh (mức cột H6, nền DU, 3 nền `vft4v / vft4vs1 / vft4vs2`), mã `experts/P4/n1211/x/cong0.py`:
- Công thức H6 y như `h6ft8.py --vi a2z,x1x,x1g,ft --en --enm ft` (vi: logit nền + TB z 4 thành viên; en: logit nền + z(ft); λ 1; `cot1`).
- Thành viên ft = LoRA W6B2 **seed 0** (`oof_ft_w6b2.npy` cây DU), không M3.
- Hai nhánh chỉ khác ở hàng fold 0 của thành viên ft: nhánh NỀN giữ W6B2 seed 0; nhánh X thay bằng `oof_ft_w6b2x_p0`.
- Chuẩn hoá z của ft: hàng fold ≠ 0 dùng ref các fold ∉ {0, f} (để cột của các fold ≠ 0 GIỐNG HỆT nhau ở hai nhánh ⇒ ngưỡng giống hệt); hàng fold 0 dùng ref = ứng viên tệp thật fold 0 (không VSS, đỉnh ≥ 0,02) của chính nhánh đó — cả hai nhánh cùng cách. Lý do: mô hình X chỉ có ở fold 0, không có OOF fold khác để làm ref; ref fold 0 của chính mô hình không lẫn thang của mô hình khác. Thành viên a2z / x1x / x1g giữ z như sản phẩm.
- Ngưỡng fold 0 = max-theo-tệp hạng 3 (logit) của tệp thật cùng ngôn ngữ, không VSS, fold ≠ 0 (như DUR1 #528 / #529). Mối xoá (tệp sửa fold 0, `edits` loại xoá dạng đoạn) bắt được nếu max cột trong ±0,5 s quanh mốc ≥ ngưỡng. Như DUR1: không bỏ tệp Constraint.
- Kiểm tái lập trước: thay ft bằng `oof_ft_w6b2m3.npy` và z sản phẩm ⇒ cột phải trùng `h6w6b2m3_<s>` (max |Δ| ≈ 0, sai số fp16); không trùng thì dừng.

**Cổng (TB 3 nền, chỉ fold 0):**
- C0a: vi bắt ≥ nền + 10 mối.
- C0b: en bắt ≥ nền − 3 mối.
- C0c (luồng tự thêm, chỉ chặt hơn): số tệp thật fold 0 có max ≥ ngưỡng: vi ≤ nền + 1 và en ≤ nền + 1.
- Trượt bất kỳ ⇒ ĐÓNG luồng A3 (không học 5 fold × 3 seed).

## 3. Nếu qua bước 0 — dựng bản đủ

- Học 5 fold × 3 seed (`--tag _w6b2x`, seed 1 / 2 ⇒ `m_w6b2x_s1_f*`, `m_w6b2x_s2_f*`), checkpoint 200 bước, xích DEP.
- Chấm lại hàng (a) DU ⇒ `oof_ft_w6b2x{,_s1,_s2}.npy`, TB 3 seed ⇒ `oof_ft_w6b2xm3.npy`.
- Cột H6 `h6w6b2m3x_<s>` (h6ft8 với `FT_TAG=_w6b2xm3`), rồi MULCQG như sản phẩm ⇒ `h6w6b2m3mulcqgx_<s>`; bound `gt_p4_w6b2m3mulcqg_x_<s>_ns005` (thay ĐÚNG cột xoá; cột ghép giữ `fbgme3_<s>`). A1R học lại trên bound mới, records `on_dinh.ghi_rec`, thêm LEN như `n1210/chac/chac.py cham` (vi LEN7V-R1, en LEN2), bootstrap 500.
- Cổng chung G1–G4 của HUONG_NGOAI_1112 §2, nguyên văn (không đổi): G1 tệp thật vi ≤ nền + 1, en ≤ nền + 1; G2 7b vi ≥ 0,5688 + 0,010; G3 7a / 10P4 / 11P4 vi ≥ nền − 0,005; G4 en 7b ≥ 0,65 và 10P4 ≥ 0,78, mỗi số ≥ nền − 0,005. Qua ⇒ bộ thực tế `n1210/chac/tt_cur.py` (cổng #430 / #480).

## 4. Số đã thấy trước khi đặt cổng

- Nền hiện hành (HUONG_NGOAI §2): vi 7a 0,830 / 7b 0,569 / 10P4 0,661 / 11P4 0,827 / 13,7 tệp thật; en 7a 0,881 / 7b 0,709 / 10P4 0,815 / 11P4 0,869 / 17,3.
- DUR1 #529 (cột `h6w6b2m3` M3, 5 fold, cùng luật): vi 199,7 / 537 mối, en 371,0 / 594.
- Log học W6B2 fold 0 seed 0 (`9b2_20_hoc_f0`): AUC (a) vi fold 0 = 0,941; 2,7 s / bước.
- Của luồng X: chỉ selftest của `l_top` (không số đo).

## 5. KẾT QUẢ BƯỚC 0 A3 (11/12 13:10): **TRƯỢT C0a ⇒ ĐÓNG A3** (không học 5 fold × 3 seed)

`experts/P4/cache/n1211_x/cong0.log` (job `9h_x_03_cong0`; smoke với nhánh X = chính W6B2 seed 0 ra Δ 0 mọi ô; kiểm tái lập `h6w6b2m3_<s>` max |Δ| = 0 cả 3 nền).
- vi fold 0: bắt 47,3 → 50,3 / 154 mối (Δ +3,0; cần ≥ +10) ❌ (theo nền +3 / +4 / +2).
- en fold 0: 78,0 → 80,7 / 109 (Δ +2,7; cần ≥ −3) ✅ (−5 / +7 / +6).
- Tệp thật fold 0 ≥ ngưỡng: vi 2,0 → 2,0, en 0 → 0 ✅.
- Mô tả (không phải cổng): AUC (a) vi fold 0 trên bảng học 0,960 (W6B2 seed 0: 0,941); Pearson logit X với W6B2 trên hàng (a) DU fold 0 = 0,930; ℒ_top ở các lô được in: 4,39 (bước 0) rồi 0–0,05 từ bước 200, epoch 1 đều 0,0000.

## 6. Phần 2 — B1: cùng mất mát cho LoRA cột ghép G6 (ghi 13:30, TRƯỚC khi học)

Bản: `ssl_ft8x.py hoc --tag _g6x` với bảng `cache/n1122_g6/tam_g6.pkl` và cấu hình y như G6 (job `9e_10_g6_hoc_f0`: W6, 2 epoch, seed 0). Mất mát và tham số GIỐNG HỆT §1: λ 0,2; β 5; τs 2; m 1; âm ℒ_top = `real` ∧ y = 0 ∧ không VSS (13 474 hàng). Dương = hàng y = 1 (mối ghép).

**Cổng bước 0 B1 (pilot fold 0, seed 0; mức thành viên, vì G6 chưa từng được chấm lại trên bảng ứng viên của nền DU và mô hình mới chỉ có ở fold 0):** mã `experts/P4/n1211/x/cong0g.py`.
- Điểm: OOF fold 0 trên hàng nhóm a của `tam_g6` (ứng viên cột 0 + mốc ghép thật): nhánh NỀN `cache/n1118_vong/ft8/oof_g6_f0.npy` (G6, BCE), nhánh X `cache/n1211_x/oof_g6x_f0.npy`. Cả hai sạch OOF.
- Theo ngôn ngữ; tệp thật = tệp `real` fold 0 không VSS có hàng nhóm a; điểm tệp = max logit trên các hàng của tệp. Ngưỡng = điểm tệp thật cao THỨ HAI (trong fold 0, của chính nhánh đó). Lý do: không có OOF fold khác cho nhánh X; hạng 2 trên ~1/5 tệp ≈ hạng 3 trên 4/5 tệp còn lại của luật DUR1.
- Mối ghép = mỗi mép (start, end) của edit loại ghép dạng đoạn trên tệp sửa fold 0 không VSS; bắt được nếu có hàng nhóm a của tệp đó trong ±0,5 s quanh mép với logit ≥ ngưỡng.
- **Cổng: vi bắt ≥ nền + 10 mép VÀ en ≥ nền − 3 mép.** Trượt ⇒ đóng B1.
- Qua ⇒ học fold 1–4 (seed 0, như G6), chấm lại trên bảng ghép của nền DU, dựng cột ghép thay G6 vào chỗ `bg` như G6T, rồi cổng chung với vế ghép của G2 (10P4 vi ≥ 0,6609 + 0,010) cùng G1 / G3 / G4.
- Số đã thấy: BAO_G6 (AUC (a) vi G6 0,970 vs bg 0,955; G6T vu oan vi +10 / 3 nền). Chưa nhìn `oof_g6_f0.npy` ở luật này.

## 7. KẾT QUẢ BƯỚC 0 B1 (11/12 15:08): **TRƯỢT ⇒ ĐÓNG B1**

`experts/P4/cache/n1211_x/cong0g.log` (job `9h_x_41_cong0g`; smoke nhánh X = nhánh nền ra Δ 0). vi: 484 → 490 / 554 mép (Δ +6; cần ≥ +10) ❌. en: 334 → 370 / 414 (Δ +36) ✅. Ngưỡng hạng 2 tệp thật fold 0: vi −1,120 → −2,387; en 1,614 → −3,434. AUC (a) vi fold 0 trên bảng học 0,989 (G6 0,990).
