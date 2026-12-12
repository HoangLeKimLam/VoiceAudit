# BAO_GEM2_C — M4 (Gemini vòng 2 PP4) + câu hỏi 4; viết 12/12 ≈ 10:35, TRƯỚC mọi phép đo của luồng

Cổng = CONTEXT #600 nguyên văn (không đổi): **M4** đầu cổ chai trên embedding w2v-BERT đóng băng (Mixup đuôi 01, trọng số 2× cross-fade): loss đuôi train > 0,05 lúc hội tụ VÀ 7b vi ≥ +0,015 (≥ +18 mối ròng ở 0,5 %), tệp 01 ≤ nền + 1. Qua ⇒ G1–G4 (#581) + bộ thực tế (không bộ nào tăng tệp thật > 1, không ô bắt nào tụt > 1 tệp). Trượt ⇒ đóng, không chỉnh rồi chạy lại.
Mã: `experts/P4/n1212/gem2/c/`. Báo cáo: `experts/P4/dem/N1212_GEM2_C.md`. Job `9k_c_*`. Cache: `experts/P4/cache/n1212_gem2_c/` (kho), `VA_i8du/experts/P4/cache/n1212_gem2_c/` (cây). OOF / bound mới mang hậu tố `g2c…`.

Số đã thấy trước khi đặt cách đo: bảng nền W45 (`dem/N1211_WG.md`: vi 7a 0,8357 / 7b 0,5691 (0,5696 / 0,5701 / 0,5675) / 10P4 0,6746 / 11P4 0,8364 / tệp thật 13,7; en 0,8806 / 0,7094 / 0,8135 / 0,8675 / 17,3), N1211_GEM_C (soup ≈ m3, corr 0,988; PP7 bao.md). Chưa thấy số nào của đầu M4, embedding, hay biến đổi câu 4.

## M4 — bản (khai một bản)

- **Bảng đề cử** = hàng (a) của `tam_b2` ≡ `cache/n1113_h6i8/ung.pkl` (8 116 đề cử H6, vi 5 387): đúng các đỉnh mà thành viên `ft` (LoRA xoá) đang chấm trong cột xoá. `nhan_03` = `y` của bảng (đề cử tại mối xoá). Cross-fade theo ĐỀ CỬ: `fade_ms` của mối xoá (edit loại xoá) gần đề cử nhất (cột `fade` của bảng là max theo tệp — không dùng).
- **Embedding đóng băng**: thân w2v-BERT 2.0 + LoRA xoá W6B2 **3 seed gộp kiểu soup** (mã nạp GEM-C `pp5_bound.soup`: LoRA hạng 48 = TB ΔW 3 seed), đoạn 6 s đúng cấu hình OOF (FT8_K 6, DOAN 6, TAM 0,75, ONLINE, bảng `tam_b2`). Mỗi hàng dùng checkpoint của fold CHÍNH hàng đó (embedding OOF, như điểm `score_base`). Trộn 4 tầng đầu đọc (hs 12/14/16/18) bằng TB softmax(w) của 3 đầu seed. Khung 20 ms, c = khung tâm đề cử: **trái** = [c − 12, c − 2) (200 ms), **tâm** = [c − 2, c + 2) (80 ms), **phải** = [c + 2, c + 12) (200 ms), TB theo khung; x = [trái, tâm, phải, phải − trái] ∈ R^4096. Diễn giải: «D» của script = 4 × 1024 ⇒ đầu ≈ 270 K tham số (script ghi ~65 K cho D = 1024).
- **score_base** = `oof_ft_w6b2m3` (TB logit 3 seed — đúng thành viên `ft` đang vào cột xoá). Đầu: s = α·score_base + MLP(x), LayerNorm → Dropout 0,4 → 4096→64 → GELU → Dropout 0,4 → 64→1 (đúng `BottleneckTailHead`).
- **Học trong fold** (fold người nói của bảng): đầu fold k học trên hàng fold ≠ k, chấm hàng fold k. Một đầu / fold / ngôn ngữ, dùng chung cho 3 nền (đầu vào không phụ thuộc nền).
  - Dương: mọi hàng `y = 1` (không VSS), trọng số 2 nếu cross-fade > 5 ms, 1 nếu không.
  - Âm đuôi: tệp thật không VSS của các fold học; file-max theo `score_base`; lấy **top 15 %** (tối thiểu 40) — theo văn bản PHAN_TICH + đề giao (script gốc để 20 %: ghi lệch, theo 15 %).
  - Không học trên hàng VSS (cả dương lẫn âm); hàng VSS vẫn được chấm.
  - Siêu tham số nguyên script: 80 epoch toàn lô, AdamW lr 1e-3 wd 1e-2, Mixup Beta(0,4; 0,4) + nhiễu N(0; 0,05) trên âm đuôi (đã chuẩn hoá theo tập học), loss LSE cặp margin 1, temp 0,5, clip 1, seed 42. Không early stopping (script không có; PHAN_TICH nhắc nhưng cần tách val trong fold — không làm).
- **Ghép vào điểm xoá: THAY** thành viên `ft` (= TB logit LoRA 3 seed) của cột xoá vi bằng s (s đã chứa α·logit LoRA qua kết nối dư ⇒ không cộng thêm logit LoRA lần nữa). Mọi bước sau giữ nguyên chuỗi nền W45: `h6ft8` (z theo fold, TB với a2z / x1x / x1g, λ 1,0, CASC 0) → MULCQG (`cuc_bo` + `luoi_du.dung`) → bound `gt_p4_w6b2m3mulcqgw4_g2c<T>_<s>_ns005` (cột ghép = `w4g0_<s>`, như W4) → A1R học lại → records f03 0,5 % → LEN (vi LEN7V-R1, en LEN2; `pb` cho phân loại LEN: cột 0 = pb nền như W45, cột 1 = pb của bound mới) → MK1 vi ((W, m) theo fold như W45). **en = nền** (ft = m3, không đổi); đầu en chỉ báo kèm (thước script), không vào bản.
- Tái lập nền trước: cùng chuỗi với `ft` = m3 (tag `g2cnen`) phải trùng bảng W45 (Δ 0 mọi chỉ tiêu vi / en, 3 nền). Không trùng ⇒ dừng, tìm lỗi.

## M4 — cách đo từng vế (TB 3 nền vft4v / vft4vs1 / vft4vs2, thước cuối natvi không VSS / naten)
1. **Loss đuôi train > 0,05 lúc hội tụ** := giá trị loss của bước học CUỐI (epoch 80, chế độ train: có Mixup + dropout — đúng đại lượng `final_train_tail_loss` của script), TB 5 fold đầu vi. Báo kèm (không cổng): từng fold, đường loss mỗi 10 epoch, loss chế độ eval không Mixup trên cặp học.
2. **7b vi ≥ +0,015**: 7b vi TB 3 nền của bản ≥ 7b vi TB 3 nền nền tái lập + 0,015 (nền W45 0,5691 ⇒ ≥ 0,5841). «≥ +18 mối ròng ở 0,5 %» = số mối xoá vi bắt được (hr xoá theo `req_check`, cột 8 của `chac.vec`) tăng TB 3 nền — báo kèm, vế 7b là vế quyết định (ngoặc trong #600 là quy đổi).
3. **Tệp 01 ≤ nền + 1**: tệp thật bị báo TB 3 nền, vi ≤ nền + 1 (en không đổi do en = nền).
- Báo kèm (không cổng): thước nhanh của script (`eval_p0_05pct`: ngưỡng q99,5 file-max tệp thật fold khác, trên điểm `ft` thô), 7a / 10P4 / 11P4, P(Δ > 0) bootstrap 500.

Qua ⇒ G1–G4 (#581; G2 nhánh xoá: 7b vi ≥ 0,5788; G3 so nền W45) rồi bộ thực tế: trích embedding + chạy đầu cho đề cử tệp bộ thực tế (chỉ chấm), đường chấm `tt_cur` / `tt_wg` nền `wgw45`, cổng: không bộ nào tăng tệp thật > 1, không ô bắt nào tụt > 1 tệp. Trượt ⇒ đóng.

## Câu hỏi 4 (PHAN_TICH §4) — đo, không cổng
- Tập = đúng tập PP7 vòng 1 (`cache/n1211_gem_c/pp7/ds.json`, phần có bản VoIP): mỗi ngôn ngữ 50 tệp thay (`ghep_thay*`, mốc ghép), 50 tệp xoá (`xoa_loi*`), 50 tệp thật — OOF natvi không VSS / naten, cfg gốc, không host chỉ chấm. Không dùng bộ điều kiện kênh / bộ thực tế.
- Hệ thống = đúng PP7: snapshot gói 1.2.0 (`n1211/gem/c/goi/score.py`, `bo = mep, w6_1, w4, g6`), `score_file(fold người nói)`, fuse1 P0 = OOF bản sạch (⇒ cận trên). τ (ngôn ngữ, cột) = τ của PP7 (phân vị 98 % max-tệp trên tệp thật SẠCH cùng đường chấm). Điểm bản sạch = `pp7/cot_*.pkl` (`|c`), không chấm lại.
- Mỗi biến đổi chạy RIÊNG trên âm sạch 16 kHz:
  - (a) **khử ồn**: máy không có trọng số RNNoise (.rnnn) hay DeepFilterNet offline (chỉ có gói không trọng số trong env người khác) ⇒ thay bằng khử ồn PHỔ ffmpeg `afftdn=nr=20:nf=-40:tn=1` (không phải mạng thần kinh — ghi rõ khi đọc số).
  - (b) **băng hẹp**: `highpass=f=300,lowpass=f=3400` → 8 kHz → G.711 μ-law (máy không có bộ mã AMR-NB) → giải mã, đổi lại 16 kHz.
  - (c) **RIR + AGC mạnh**: chập RIR `cache/rir_bank_day.npz` (chỉ số md5(id) mod 2 000; cắt từ đỉnh |h|, chuẩn đỉnh về đỉnh bản khô như hàm `vang` luồng Y) → `dynaudnorm=f=100:g=5:m=30,acompressor=threshold=-30dB:ratio=8:attack=5:release=50:makeup=4`.
  - Kiểm trễ (xcorr 40 tệp đầu như PP7); trễ ≠ 0 thì cắt cho thẳng hàng.
  - (12/12 10:50, thử khói 1 tệp 8 s, TRƯỚC mọi số tỉ số) trễ a 0 / b −4 / c −2 mẫu (≤ 0,25 ms ≪ khung 20 ms) ⇒ không cắt; vẫn ghi trễ 40 tệp đầu vào log.
- Số: bắt mốc = max cột (ghép cho thay, xoá cho xoá) trong ±0,5 s ≥ τ; tỉ số giữ vết = bắt qua T / bắt sạch, thay / xoá, vi / en riêng và gộp; tệp thật bị báo qua T (50 / ngôn ngữ). Đặt cạnh PP7 VoIP (thay 1,020 / xoá 0,796; xoá vi 0,450).
- (12/12 11:10, TRƯỚC mọi số tỉ số — chỉ đã thấy tốc độ chấm ≈ 40 s / lượt ⇒ 900 lượt ≈ 5 h trên 2 luồng cuda1) BỎ 100 tệp thật khỏi phần chấm qua biến đổi: chỉ đo tỉ số giữ vết thay / xoá (600 lượt); không đo «tệp thật bị báo qua T». τ không đổi (từ tệp thật SẠCH của PP7).

---

# RA — tăng cường RIR + AGC cho mối thay vi (CONTEXT #604 B); viết 12/12 ≈ 13:10, TRƯỚC mọi số của RA

Cổng = #604 (B) nguyên văn, không đổi. Số đã thấy trước: câu 4 (RIR + AGC: thay vi 0,750, bắt sạch 64 / 100 mốc, τ ghép vi 0,994), log học `bg` cũ (`9b_13_hoc_ghep`: AUC khối ghép fold 0–4 sạch 0,941–0,960 / tăng cường 0,853–0,886), README gói (bg học lại fold 0 tương quan 0,988 với bản gốc ⇒ học lại KHÔNG trùng bit). Chưa thấy số nào của bản RA.

## Bản
- **Công thức hiện hành** = thành viên ghép `bg` (LoRA w2v-BERT 2.0 r16 tầng 13–18, đoạn 3,015 s quanh đỉnh, đầu `ssl_lon.dau`): `experts/P4/n1116/ket_hop/ft_ben_s.py hoc --cot ghep` (bản có `FT_SEED`; seed 0 ≡ `ft_ben.py` của `m_bg_f*`), mặc định ep 2, bs 32, lr 3e-4, paug 0,5, lap_moi 2, OneCycle; cùng 3 khối hàng (bảng ghép `n1116_ssl_ghep/tam.pkl` 31 641 hàng — trong đó **10 844 hàng VSS, giữ như cũ**; âm ngẫu nhiên khối xoá 22 624; `moi` 6 123), cùng fold người nói, cùng số bước (2 epoch). Nền dùng 3 seed theo nền: vft4v ← `bg` (seed 0), vft4vs1 ← `bg_s1`, vft4vs2 ← `bg_s2` ⇒ bản RA: `ra` / `ra_s1` / `ra_s2` (FT_SEED 0 / 1 / 2).
- **Nhánh thêm (chỉ khối bảng ghép, cả dương lẫn âm cùng xác suất)**: mỗi bước, mỗi hàng: p 0,5 sạch (như cũ); còn lại chia đôi: 0,25 tăng cường cũ (`au_ghep`), **0,25 bản RA**. Khối âm xoá / `moi` giữ nguyên 0,5 / 0,5. Lý do chỉ khối ghép: quota nhóm còn ≈ 77 GiB (đặc trưng hs[12] RA cho khối ghép 9,7 GB + âm 3 GB; cả ba khối ≈ 24 GB).
- **Bản RA của một hàng** (cố định theo hàng, rng([14, hàng])): cửa sổ âm sạch [s0 − 1 s, s0 + L + 0,25 s] (như `tang`) → chập RIR `rir_bank_day.npz` (chọn ngẫu nhiên trong các RIR KHÔNG thuộc tập chỉ số md5(id) mod 2 000 của 300 tệp q4 — tránh trùng RIR với bộ đo bước 0), cắt từ đỉnh |h|, chuẩn đỉnh về đỉnh bản khô (như q4) → `/usr/bin/ffmpeg` (4.2.7, như q4) `dynaudnorm=f=100:g=5:m=30,acompressor=threshold=-30dB:ratio=8:attack=5:release=50:makeup=4` → cắt lại đúng đoạn L.
- OOF: mỗi fold chấm hàng fold đó bản SẠCH (như `kh.oof_ft`) ⇒ `oof_ft_ra*.npy`.

## Bước 0 (seed 0, đủ 5 fold — vì hằng số z `hs_bg` fold k lấy từ OOF các fold khác và tập q4 rải cả 5 fold; 1 fold không đủ chấm)
- Hệ thống = snapshot gói 1.2.0 của câu 4 (`n1211/gem/c/goi/score.py`, `bo = mep, w6_1, w4, g6`, fold người nói, fuse1 P0 sạch), chỉ thay: LoRA bg fold k → `m_ra_f{k}.pt`; hằng số `hs_bg` vi fold k → `kh.hang_so(oof_ft_ra)` (đúng hàm dựng `hs_bg.json` của build.py); en giữ.
- Tập = 50 tệp thay vi của q4 (100 mốc ghép), bản sạch + bản RIR + AGC (`q4/c/<id>.wav` đã dựng ở câu 4), và 150 tệp thật vi SẠCH để đặt τ (phân vị 98 %, «higher», như PP7 — τ tính lại vì thành viên ghép đổi).
- Cổng (nguyên văn #604 B): tỉ số giữ vết thay vi (bắt qua RIR + AGC / bắt sạch) **≥ 0,80** (nền 0,750) VÀ bắt thay vi sạch **≥ 64 − 1 = 63**. Trượt ⇒ đóng (không học seed 1–2).
- Báo kèm: tệp thật vi sạch bị báo (ghép) ở τ mới; tương quan / AUC OOF `ra` vs `bg` trên bảng ghép (sạch, tăng cường cũ, RA).

## Cổng nhận (chỉ khi qua bước 0)
- Seed 1, 2 học như trên. Chuỗi W45 với thành viên `w2b` vi = `oof_ft_ra*` theo nền: `w4b.py dung --g 0` (cột 0 vi natvi = gộp wh + zf + w2b, g 0, MEPD; en + tệp khác = `fbgme3`, tức en giữ `bg` cũ) → bound `gt_p4_w6b2m3mulcqgw4_g2cra_<s>_ns005` (cột xoá `h6w6b2m3mulcqg`) → A1R học lại → records → LEN (vi R1, en R0; pb LEN = pb nền như W45) → MK1 vi. TB 3 nền.
- G1 tệp thật ≤ nền + 1 mỗi ngôn ngữ (TB 3 nền) VÀ không nền nào > nền + 2; G2 10P4 vi ≥ 0,6746 (nền W45 + 0,000) VÀ 7a vi ≥ nền − 0,005; G3 7a / 10P4 / 11P4 vi ≥ nền − 0,005; G4 en 7b / 10P4 / 11P4 ≥ nền − 0,005. Bộ thực tế (chỉ chấm, nền `wgw45`): không bộ nào tăng tệp thật > 1, không ô bắt nào tụt > 1 tệp; báo kèm ô `app_zalo` thay vi (×0,58 ở wgw45) và mọi ô kênh app.
- (12/12 16:40, vẫn TRƯỚC số RA) Bộ thực tế = đúng đường `9i_w_30_tt_w45` (nền `wgw45`, chỉ nền vft4v): thay ba thứ của thành viên bg vi bằng bản `ra` seed 0 — OOF natvi `wgfbg0_vft4v` → `wgra0_vft4v` (g 0, không MEPD), hằng số z = `kh.hang_so(oof_ft_ra)`, điểm dày LoRA trên tệp vi của bộ = `m_ra_f<k>` (`kh.py day`); A1R = bound g2cra vft4v. en không đổi. So bằng `du.py bang` cũ (wgw45) → RA.
- Hạ tầng (không đổi kết quả): job học 10 đầu nạp 69 GB đặc trưng mất 1 100 s CPU nhân hệ thống (nén trang lớn THP do numpy madvise) ⇒ huỷ, chạy lại `9k_c2_10b` với `NUMPY_MADVISE_HUGEPAGE=0` (nạp 93 s). Seed 1–2 + dày + chuỗi W45 + bộ thực tế đã xếp hàng với DEP = «`buoc0_ra.md` có `BUOC 0: QUA`»; trượt ⇒ gỡ các job đó.
