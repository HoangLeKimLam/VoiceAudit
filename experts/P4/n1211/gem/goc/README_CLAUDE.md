# Bộ Script Kiểm Toán OOF & Bước 0 (Lane P4 — 11/12)

Thư mục này chứa bộ script Python độc lập tương ứng với báo cáo phân tích tại `../PHAN_TICH_DE_XUAT_P4_1112.md`.
Mọi script đều chạy hoàn toàn trên OOF 5-fold (không chạm tập đánh giá) và có `--help` cho tham số dòng lệnh.

## Thứ tự chạy đề nghị cho Claude

### 0. Kiểm toán OOF hiện tại (trả lời 5 câu hỏi đo đạc)
- `audit_oof_p4.py`: Đo độ phủ đỉnh Tầng 1, tham số trần vật lý $\alpha$ kênh app, giải phẫu `FP xoá` / 80 ca sai loại / 60 ca lệch mép > 500ms, và phân rã `Req 4` (`LEN` hậu giải mã vs `rút lặng` `01`).

### Chặng A — Chỉ chạy CPU trên điểm & đặc trưng OOF sẵn có (0 GPU)
1. `step0_pp3_len_tail_stabilizer.py` (**Phương pháp 3**): Nội tuyến hoá `LEN` vào cột `xoa(t)` trước phân vị P0 + nén đuôi lõm `concave_soft_clamp` từng nguồn.
   - *Cổng qua:* `Req 4` giảm $\ge 2$ tệp thật/nền ($P(\le 3\%) \ge 0,85$), không chỉ tiêu nào tụt $> 0,003$.
2. `step0_pp1_cross_channel_router.py` (**Phương pháp 1**): Định tuyến logit liên kênh trước giải mã bằng kiểm định tô-pô đảo ngoại lai ba miền $(L, M, R)$.
   - *Cổng qua:* `7b vi` $\ge +0,012$, `Req 10 vi` $\ge +0,010$, FP `01` $\le$ nền + 0, tập thuần xoá rớt **0 tệp**.
3. `step0_pp2_a1r_500ms_ssm.py` (**Phương pháp 2**): Tái huấn luyện HGB `A1R` theo cổng cứng 500 ms + ma trận tự tương đồng kênh toàn tệp (SSM) & vân chéo Copy-Move.
   - *Cổng qua:* `Req 10 vi` $\ge +0,012$, `Req 11` tụt $\le 0,005$, FP `01` = +0.

### Chặng B — Cắt RTF & Mở điểm mù Tầng 1 (CPU cho Bước 0)
4. `step0_pp5_rtf_cascade_goertzel.py` (**Phương pháp 5**): Bộ dò pha lưới Goertzel 16 kHz (`~0,004 RTF`), `merge_lora_soup` 3-về-1, `LadderSideAdapter` đọc trực tiếp tensor XLS-R P0, và `select_cascade_windows` (2,8 s).
   - *Cổng qua:* RTF cụm `w2v-BERT + Lưới` giảm $\ge 6\times$ ngay Bước 0, `7b vi` tụt $\le 0,004$.
5. `step0_pp4_micro_dsp_16k.py` (**Phương pháp 4**): Trích 24 đặc trưng vi mô 16 kHz (Bilateral LPC, trượt pha STFT, cắt cụt đuôi vang RIR) chuẩn hoá vành khuyên $\pm 150\text{ ms}$.
   - *Cổng qua:* AUC độc lập trên mối xoá không lưới $\ge 0,76$; ghép hệ thống tăng `7b vi` $\ge +0,012$.

### Chặng C — Mở trần Recall Xoá Việt, Sửa Tay & Kênh App
6. `step0_pp6_split_silence_prosody.py` (**Phương pháp 6**): Tách Đầu $B$ (`03 xoá` vs `01 rút lặng`) neo vào hai đảo tiếng nói $(S_L, G, S_R)$ + 16 đặc trưng thanh điệu/ngữ điệu + `crossfade_splice_16k` 5–40 ms.
   - *Cổng qua:* AUC Đầu $B$ tách `03 xoá trong nghỉ` vs `01 rút lặng` $\ge 0,78$, nhân vào `xoa` tăng `7b vi` $\ge +0,012$.
7. `step0_pp7_voip_app_invariance.py` (**Phương pháp 7**): Mô phỏng `simulate_voip_chain_numpy` (HPF + WebRTC NS/CNG + PLC + Opus-SILK/AMR-WB), 8 đặc trưng `extract_voiced_only_rir_features` cho mối thay Zalo, và `clean_voip_consistency_loss`.
   - *Cổng qua:* Tỷ số giữ vết trên val OOF qua VoIP tăng $\ge +0,08$ (`thay`) và $\ge +0,12$ (`xoá`), kênh gốc tụt $\le 0,003$.
8. `step0_pp8_hf_phoneme_residual.py` (**Phương pháp 8**): Phần dư dải cao 5,0–7,9 kHz bù ngữ âm XLS-R tầng 12 bằng hồi quy Ridge.
   - *Cổng qua:* Bắt mới ròng $\ge 15$ thao tác trên 1 749 tệp không lưới ở FP `01` $\le$ nền + 0.
