# k01_whisper — S7: whisper-small L4 W06 quanh ứng viên vào verify (vi), nền vft4v

Agent k01, 10/11/2026 22:00. Mọi số ở §1–§3 là **bằng chứng có sẵn** (CONTEXT #104, #119, #121, h03b, NGHIEN_CUU_0911) hoặc **[smoke]**; số mới của khoá do job tự ghi vào `experts/P4/dem/N1011_K01_WHISPER.md`.

## 1. Chẩn đoán
- 7a vi (b) @ 0,4 %: **0,698** ở cả hai seed FT-4v (vft4v / vft4vs1) so với đích 0,80 ⇒ thiếu ~0,10. 7b vi 0,347 / 0,285 so với 0,65.
- Lỗ ghép vi nằm ở **đuôi**: ~15/24 điểm recall vi mất vì ngưỡng 0,4 % do ~10 tệp thật YouTube (celeb / vox / vsasv) giữ ở 0,86, so với 0,66 ở en (NGHIEN_CUU_0911 §0.3). Ngưỡng là điểm max của tệp thật ⇒ muốn nâng 7a phải **hạ điểm các đỉnh giả lớn nhất trên tệp thật vi**, không chỉ nâng AUC thân.
- Verify hiện tại (44 cột: mức, MFCC, F0, VAD, sàn nhiễu, khung XLS-R ±10, fuse1) không có biểu diễn ngữ âm tiếng Việt quanh mốc. Âm khó nhất là chỗ ngừng tự nhiên khớp nguồn + độ dài ngừng + mức (âm M của h03b) — đúng loại đỉnh giả giữ ngưỡng.

## 2. Ý tưởng, xếp hạng
1. **(chạy) Cột whisper-small L4 W06 vào HGB verify, chỉ vi**, en thay bằng vft4v (en giữ nguyên). 3 biến thể chọn bằng dải đuôi 2 seed: `p8`, `p16` (StandardScaler + PCA trên vector 768 chiều, học trên ứng viên vi fold ≠ f), `lr` (1 cột logit probe đúng như h03b: Scaler + PCA32 + LR C 0,05, theo kênh, hàng học lấy OOF trong 4 fold học).
2. (để ngỏ, không xếp) Cửa sổ ±1,2 s hoặc L8: h03b không đo ±1,2 s; L8 kém L4 ở vi.
3. (để ngỏ) PhoWhisper-small W06: +0,058…+0,077 ở khớp xoá, yếu hơn whisper-small ⇒ không xếp.

## 3. Cơ chế và bằng chứng
- **h03b (khớp ghép)**: wh_small L4 W06 AUC 0,782 vs XLS-R khung hệ thống 0,730, Δ +0,052 (SE 0,022) với âm M; en hoà (−0,018).
- **h05x (khớp xoá, #121)**: Δ +0,094 (M), +0,097 (MB), +0,092 (R), +0,039 (B); z ≈ 3,0–3,6. Lặp lại cùng ô ⇒ tín hiệu vi là thật **ở mức probe** (LR trên vector, âm khớp).
- Chưa biết: (a) lãi probe có còn khi đã có 44 cột + p6 FT-4v trong HGB không (thông tin trùng); (b) lãi thân có chuyển ra đuôi không — h10: «ensemble nâng thân, không nâng đuôi ghép». Đây là rủi ro chính, cổng đo đúng chỗ này.
- Đặc trưng = `|mean Z[k−5:k] − mean Z[k+1:k+6]|`, Z = trạng thái ẩn tầng 4 của cửa sổ 1,2 s quanh khung k (đúng `diffv` của h05x). **[smoke]** encoder cắt 4 tầng + bỏ layer_norm cuối cho đúng `hidden_states[4]` của encoder đủ (lệch 0,0); tập khung ứng viên của `wh.ung_vien` khớp `arm_verify.file_feats` trên 8 tệp (catlang_B, tepdai_dev_vi).

## 4. Khác gì các hướng đã đóng
- S3 (học thêm ứng viên vang), vfd4, kcombo, E6 (âm cứng): đều thêm **dữ liệu** cho cùng 44 cột. k01 thêm **thông tin mới** (biểu diễn ngữ âm Apache-2.0 không có trong XLS-R Gustking), đã có bằng chứng probe độc lập ở 2 tập khớp.
- h02 (đặc trưng wav cho xoá góp ≤ 0,003 AUC): đó là đặc trưng tay; whisper là biểu diễn học sẵn.
- Không đổi đề cử, không đổi FT, không đổi ngưỡng ⇒ RTF chỉ cộng phần encoder 4 tầng.

## 5. Kế hoạch: job, cổng, ETA, VRAM
Mã: `experts/P4/n1011/k01_whisper/` — `wh.py` (trích), `cham_wh.py` (bản chép `cham_bo_moi.main` + cột whisper, dùng lại hàm gốc, không sửa tệp gốc), `duoi.py` (dải đuôi), `kiem_ung_vien.py` (smoke), `run_cong.sh`, `run_du.sh`, `run_cham.sh`, `bo.sh`.

| job | việc | ETA | GPU |
|---|---|---|---|
| `00_k01_whisper_smoke` | selftest 3 tệp, ứng viên khớp file_feats, trích 43 tệp GPU, RTF 10 s — **XANH 22:05** | 2 ph | 2,5 GB |
| `10_k01_whisper_trich` | trích vector cho mọi ứng viên vi: nat (hợp nền ft4v + ft4vs1) + 10 bộ chấm (nền ft4v) — **XANH 22:34** | 9 ph | 2,5 GB (0,15 GPU-h) |
| `10_k01_whisper_rtf` | RTF CPU 1 luồng 3 / 10 / 60 / 300 s + số ứng viên thật / giây — **XANH 22:52** | 3 ph | 0 |
| `10_k01_whisper_cong` | 2 seed × {none, p8, p16, lr} → dải đuôi → ghep_thu @ 0,4 % cho v\* | ~60 ph | 0 |
| `50_k01_whisper_du` (cổng tự xếp) | cham_wh nền ft4v, v\*, mọi bộ | ~90 ph | 0 |
| `30_k01_whisper_cham` (cổng tự xếp, DEP du.xong) | T4.5 dieukien / kenh, bộ báo, RTF → `N1011_K01_WHISPER.md` + CONTEXT | ~40 ph | 0 |

Tổng GPU ≈ 0,2 GPU-giờ (≪ 8). Cổng phải chờ khoá chung `run_serial` (22:49 đang bị S6 `vft4vsp` giữ từ 22:09) ⇒ ETA thực của cổng phụ thuộc hàng khoá.

**Cổng (đặt trước khi xem số):**
- Bước 1: v\* = argmax trung bình Δ dải đuôi **ghép vi** (so với `none` = vft4v tái lập) qua 2 seed. Đạt nếu Δ > 0 ở **cả hai** seed và trung bình ≥ +0,015. Kênh xoá dùng whisper (`--wh-kenh 01`) chỉ khi Δ dải đuôi xoá vi > 0 ở cả hai seed, ngược lại `--wh-kenh 0` (xoá giữ vft4v).
- Bước 2 (thước chính thức @ 0,4 %): 7a vi (b) trung bình 2 seed ≥ nền − 0,01 **và** vu oan vi (b) mỗi seed ≤ nền + 1.
- Trượt ⇒ job tự ghi lý do vào `N1011_K01_WHISPER.md` + CONTEXT rồi dừng. Đạt ⇒ tự xếp 50_ + 30_.
- Thiên lệch chọn: v\* chọn trong 3 biến thể trên cùng 2 seed ⇒ Δ của v\* lạc quan; ngưỡng +0,015 ≈ 0,5–0,75 SD hiệu cặp dải đuôi (2–3 điểm, h10).

**Cho k05_xoa_vi (dùng chung):**
- Cache: `experts/P4/cache/n1011_k01_whisper/wh_<bo>.pkl` (`wh_nat.pkl` = natvi / naten goc; bộ: `wh_p4_dieukien.pkl` …) = `{id: {"t": int32 (n,), "W": float16 (n, 768)}}`, khoá theo **khung t (20 ms), không theo kênh** ⇒ dùng được cho mọi ứng viên ghép hay xoá trùng khung. Chỉ có tệp vi.
- Ứng viên có sẵn: đỉnh p6 cột 0 + 1 của nền ft4v (nat: hợp ft4v + ft4vs1), k = 8 / 16 s / kênh.
- Thêm khung khác (vd `nominate_z` của `--de-cu-xoa z`): `python -m experts.P4.n1011.k01_whisper.wh them --bo nat --ts <tệp {id: [t, …]}.pkl> --dev cuda` (job GPU ~1,6 GB); hàm `wh.vecs(Enc("cuda"), x, ts)` cho mảng âm thanh bất kỳ.
- Gắn vào ứng viên: `cham_wh.gan_w(o, W[id])` (thiếu → NaN); biến đổi theo fold: `cham_wh.bien_doi("p8" | "lr", …)`.
- Đặc trưng 44 cột nền ft4v / ft4vs1 đã tính: `feat_<base>_nat.pkl`, `feat_ft4v_<bo>.pkl` (sau job 50_).

## 6. Ước lượng tăng điểm và rủi ro
- Ước (suy đoán): 7a vi +0,00…+0,04 (h03 A ước +0,01…+0,04). Không tới 0,80 một mình. 7b vi: nếu kênh xoá qua cổng, +0,00…+0,05 (probe xoá mạnh hơn, nhưng h02: HGB xoá khó khai thác tín hiệu mới).
- Rủi ro 1 (chính): lãi probe là thân phân bố, đuôi do tệp thật YouTube giữ (lệch miền, nhạc nền) — whisper có thể không hạ các đỉnh đó.
- Rủi ro 2: trùng thông tin với FT-4v trong p6 ⇒ HGB không dùng cột mới.
- **Rủi ro 3 — RTF**: [smoke, 1 luồng, máy tải 43] 0,0102 cpu-s/s cho mỗi ứng viên trên 10 s âm (≈ 0,10 cpu-s / ứng viên). 8 ứng viên / 10 s: 0,082; 16: 0,158 cpu-s/s. Trên 4 nhân (song song lý tưởng) ≈ 0,02 / 0,04 ≤ 0,06. **Tệp 3 s là điểm yếu** (cùng ~8–16 ứng viên trên 3 s ⇒ ~0,3–0,5 cpu-s/s, > 0,06 kể cả chia 4). Đường hạ: chỉ kênh ghép (`--wh-kenh 0` ⇒ chỉ cần ứng viên kênh 0), hoặc với tệp ngắn chạy encoder một lần cả tệp (biểu diễn khác W06 — phải đo lại). Số thật: `cache/n1011_k01_whisper/rtf.txt` (job 10_rtf).
- **[đo, job 10_rtf, 1 luồng, máy tải 40–55]** cpu-s/s với ứng viên rải đều 8 / 16 mỗi 16 s: 3 s 0,261 / 0,492; 10 s 0,073 / 0,147; 60 s 0,048 / 0,099; 300 s 0,049 / 0,099. **Ứng viên thật ít hơn nhiều**: natvi goc (5 200 tệp, TB 9,8 s) chỉ có TB **2,8** khung ứng viên duy nhất / tệp (p90 7; đỉnh < 0,02 bị bỏ) ⇒ ước **TB 0,029, p90 0,062 cpu-s/s 1 luồng** ⇒ ≈ 0,007–0,016 trên 4 nhân, trong ngân sách 0,06. Tệp 3 s mang đủ 16 ứng viên vẫn là ca xấu nhất (0,49 1 luồng ≈ 0,12 trên 4 nhân).
- Trích GPU: 5 200 tệp nat vi / 21 388 vector trong 136 s; cả 10 bộ (7 900 tệp vi) 9 phút, 84 MB (job 10_trich 22:25–22:34).
- Giấy phép: openai/whisper-small Apache-2.0 (thẻ HF), đã kiểm ở h03b.

## 7. Kết quả cổng (cập nhật trong khi chạy)
- **Tái lập:** `none` = vft4v, max |lệch| 2,4e-4 trên 9 010 tệp (làm tròn float16) ⇒ đường chép `cham_wh` đúng.
- **Dải đuôi vi, nền ft4v (seed 0)** [đo, proxy h10, bootstrap 300 lần theo người nói]:

| kênh | none | p8 | p16 | lr |
|---|---|---|---|---|
| ghép | 0,659 | +0,010 (SE 0,023) | **+0,014** (SE 0,023, P 0,74) | −0,015 (SE 0,009) |
| xoá | 0,262 | +0,003 | +0,005 | −0,009 |

  Đọc: lãi ở thân (probe +0,05…+0,09 AUC) chỉ ra đuôi khoảng +1 điểm, < 1 SE. Cột logit probe (`lr`) **hại**.
- **Seed 1 (nền ft4vs1):** ghép p8 / p16 / lr −0,011 / −0,006 / −0,011; xoá **+0,012 / +0,015 (SE 0,012, P 0,89)** / +0,004.
- **Thước 0,4 % (v\* = p16, cả 2 kênh)** vi (b): 7a 0,705 / 0,688 (nền 0,698 / 0,698); 7b 0,351 / 0,324 (nền 0,347 / 0,285); vu oan 6 / 7 (nền 6 / 8). en giữ nguyên (y hệt nền).
- **CỔNG TRƯỢT (luật đặt trước):** bước 1 Δ ghép +0,014 / −0,006 (cần > 0 cả 2 seed, TB ≥ 0,015). Bước 2 đạt (7a TB 0,696 vs 0,698, vu oan không tăng). Không xếp 50_ / 30_. Job tự ghi CONTEXT (§32 k01_whisper cổng TRƯỢT).

## 8. Kết luận
- **Kênh ghép: whisper L4 W06 trong verify = NULL** (Δ dải đuôi +0,014 / −0,006; 7a @ 0,4 % +0,007 / −0,010). Tín hiệu probe ở khớp ghép (+0,052 AUC) không chuyển ra đuôi khi đã có p6 FT-4v + 44 cột. Đóng S7 cho 7a vi.
- **Kênh xoá: dương nhỏ nhưng nhất quán** — dải đuôi +0,005 / +0,015, 7b @ 0,4 % +0,004 / +0,039, cả 2 seed cùng dấu. Chưa phân biệt được với nhiễu (≈ 0,5–1,2 SE), lại có thiên lệch chọn (p16 chọn theo ghép, không theo xoá ⇒ thiên lệch với xoá nhỏ). **Chuyển k05_xoa_vi**: thử p16 chỉ cột xoá (`cham_wh --wh p16 --wh-kenh 1` ⇒ `oof/k01_whisper_<base>_p16_x.pkl`: xoá whisper, ghép giữ nền) trên seed thứ 3 (vd soup `ft4vsp`) trước khi nhận. Mã + cache sẵn (§5), đặc trưng 44 cột `feat_ft4v_nat.pkl` / `feat_ft4vs1_nat.pkl` đã tính.
- RTF đạt nếu dùng: TB 0,029 cpu-s/s 1 luồng trên natvi thật.
