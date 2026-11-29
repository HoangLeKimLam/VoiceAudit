# q06_rtf — ngân sách RTF lane P4 ≤ 0,06 (CPU 4 nhân) · 11/11/2026 23:10

**Nguồn:**
- Mã thăm dò: `scratchpad/n1111b/q06_rtf/`, gồm `gate.py`, `rate.py`, `overlap.py`, `wh_int8.py`, `xlsr_mini.py`, `rtf_probe.py`.
- Job `00_q06_rtf_do`, chạy 22:42 → xong. Log: `experts/P4/dem/hang/log/00_q06_rtf_do.log`. Bản sao: `xlsr.txt`, `wh.txt`, `zf.txt` trong scratchpad.

**Quy ước số đo:**
- RTF tính bằng cpu-s / s âm, **1 luồng**, `taskset 33-39 nice 19`. Máy tải 34–45 trên 40 nhân, nên số tuyệt đối có thể cao hơn máy rảnh khoảng 1,5–2 lần. Tỉ lệ giữa các phương án vẫn dùng được.
- «/4» là quy ra 4 nhân lý tưởng, như m01 đã làm. Ứng viên = đỉnh cột 0 của nền, p > 2e-4, như `a1.dinh`.

## 0. Kết luận

| # | phát hiện | số |
|---|---|---|
| 1 | **Nền vft4v không có RTF +0.** FT-4v là LoRA trên **12 tầng 0–11** (đọc khoá `ft_ft4v_f0.pt`); FT-2 chỉ có tầng 6–11. Vì vậy nhánh FT-4v phải chạy từ `hidden_states[0]`, song song thân XLS-R. | int8 1 luồng: thân 0,504 · FT-2 0,095 · **FT-4v 0,185** cpu-s/s. Quy 4 nhân: FT-4v **+0,046** nếu nhánh FT-2 còn phục vụ lane khác; **+0,0225** nếu FT-4v thay FT-2 cho mọi lane. |
| 2 | **Mã sản phẩm hiện tại chạy FT-4v SAI.** `Product` chỉ giữ bản sao tầng 6–11 (`self._l6`, `pipeline.py:192`). `FTHead` khi đó ghép LoRA của tầng 0–5 vào trọng số tầng 6–11 rồi đưa vào `hs[0]`. | Cột ghép so với bản dựng đúng: corr −0,15 … +0,09 trên 5/5 tệp (vô nghĩa). Bản dựng đúng (12 tầng, fp32) khớp OOF: corr 0,88–1,00, max\|Δp\| ≤ 0,024. |
| 3 | **Cổng thành viên «p nền ≥ 0,1»** | Bỏ 59–60 % ứng viên vi; trên tệp thật bỏ 79 %. Trên 4 tổ hợp nền × seed, **0** ứng viên bị bỏ có điểm gộp chạm ngưỡng FPR tệp 2 %. Logit gộp lớn nhất bị bỏ ≤ 1,38, ngưỡng 2,49–3,24. 0 GPU. |
| 4 | **int8 động** | whisper A1 nhanh ×2,4, Δ logit gộp p99 0,40 (cần cổng); Zipformer chỉ nhanh ×1,2. |
| 5 | **STACK hiện tại, nếu giữ FT-2, đã ≈ 0,060**: chạm trần, chưa có chỗ cho Zipformer. Nếu FT-4v thay FT-2 và áp cổng 0,1, STACK + Zipformer ≈ 0,037, còn ≈ 0,023 cho thành viên 3–4. | §5 |

**Việc quyết định cho Long / P0, không phải cho P4:** FT-4v thay FT-2 cho **mọi lane** (sửa `Product` để giữ 12 tầng, rồi chạy `ghep_thu` kiểm các lane khác), hay chạy nhánh riêng? Mọi con số ngân sách của P4 phụ thuộc câu trả lời này.

## 1. RTF thật của nền (job, 5 tệp natvi `nguyen_ban` thật, 1 tệp / fold, 9–18 s, tổng 75 s; không VSS, không lockbox)

| phần | int8 (như sản phẩm) | fp32 | /4 nhân (int8) | thuộc |
|---|---|---|---|---|
| thân XLS-R 16 tầng (L8 / 12 / 16 cho TCN, đầu, PCA) | 0,504 (trong đó đầu CNN 0,261) | 0,825 | 0,126 | chung hệ thống |
| nhánh FT-2 (LoRA tầng 6–11, từ `hs[6]`) + TCN | 0,095 | — | 0,024 | chung (fuse1 / p6) |
| **nhánh FT-4v (LoRA tầng 0–11, từ `hs[0]`) + TCN** | **0,185** | 0,442 | **0,046** | P4 (vft4v) |
| verify_v1 (`do_rtf.py`, CONTEXT) | | | 0,0025 | P4 |
| A2 cặp đỉnh, giải mã A1 | ≈ 0 | | ≈ 0 | P4 |

**Kiểm bản dựng.**
- FT-4v fp32 dựng đúng 12 tầng khớp OOF `boundary_oof_ft4v_f{k}`: corr 1,000 / 1,000 / 0,999 / 0,904 / 0,879, max|Δp| ≤ 0,024. Hai tệp lệch là tệp có max p < 0,035; phần lệch là do OOF tính fp16 trên GPU.
- **int8 so với fp32 của FT-4v:** max|Δp| 0,106 ở đỉnh p 0,27; corr 0,68–0,98.
  - Đây là cảnh báo chung cho hệ thống, không riêng P4: **mọi OOF đang tính fp16 / fp32, còn sản phẩm chạy int8**, kể cả FT-2.
  - 7a / vu oan ở int8 chưa bao giờ được đo.
  - Ghi thành câu hỏi cho P0.

**Ba kịch bản cho FT-4v:**

| kịch bản | phần thêm của P4 cho nền (4 nhân) | điều kiện |
|---|---|---|
| S-a: giữ FT-2 cho lane khác, FT-4v là nhánh riêng | **0,046 + 0,0025 = 0,049** | sửa `Product` để giữ tầng 0–11 (bộ nhớ thêm ≈ 6 tầng fp16 ≈ 150 MB) |
| S-b: FT-4v thay FT-2 cho mọi lane | 0,0225 + 0,0025 = **0,025** | P0 quyết; các cột den / voi / spl / ttsr của lane khác đổi theo, nên phải chạy `ghep_thu` |
| S-c: học lại «FT-4v6», cùng công thức chưng cất nhưng `--layers 6`, thay FT-2 | **0,0025** (bằng chi phí FT-2) | GPU; rủi ro mất phần vang, xem §4 D4 |

Bản «+0» trong #104 / #149 dựa trên ghi chú I1 «RTF +0 (nếu thay FT-2)». Ghi chú đó đúng cho một FT 6 tầng, nhưng FT-4v được học với `--layers 12`.

## 2. Cổng «chỉ chạy thành viên khi p nền nằm trong dải có thể đổi quyết định» (`gate.py`, OOF có sẵn, 0 GPU)

**Cách tính.**
- Gộp như `a1.gop`: s = logit(p_nền) + 0,5·sc·(z − trung vị).
- Bỏ thành viên với ứng viên p_nền < g, giữ nguyên logit nền.
- Ngưỡng là phân vị max điểm gộp theo tệp trên 266–277 tệp **thật vi không VSS**, tại FPR tệp 0,2 / 0,5 / 1 / 2 %.
- Đây là proxy cấp ứng viên / tệp, chưa phải `ghep_thu`.

**Kết quả** (nền vft4v / vft4vs1 / vft4vs2, thành viên A1; thêm vft4v với A1 seed 1):

| g | % ứng viên chạy | ứng viên bị bỏ có gộp ≥ ngưỡng 2 % (dương / âm), 4 tổ hợp | ≥ ngưỡng 0,5 % | logit gộp lớn nhất bị bỏ |
|---|---|---|---|---|
| 0,05 | 48–49 % | 0 / 0 | 0 | 0,21–0,68 |
| **0,1** | **40 %** | **0 / 0** | 0 | 0,81–1,38 |
| 0,2 | 33 % | 0 / 0 | 0 | 1,98–2,31 |
| 0,3 | 29–30 % | 0 / 1 | 0 | 2,32–2,72 |
| 0,5 | 23–25 % | 2–27 / 0–15 | 0 | 3,4–3,6 |

- Ngưỡng logit gộp tại FPR tệp 2 % là 2,49–3,24, tại 0,5 % là 3,67–4,49. Δ gộp lớn nhất mà A1 tạo ra trên ứng viên bị bỏ là 3,6–3,9 logit.
- **Chọn g = 0,1.** Biên an toàn còn ≥ 1,1 logit dưới ngưỡng 2 %, đủ cho lệch phân phối do điều kiện. g = 0,2 là bản mạnh tay.

**Số ứng viên / giây theo tệp** (`rate.py`, vi, nền vft4v, **1 mô hình như khi nộp**):

| | TB | p90 |
|---|---|---|
| mọi tệp vi (3 934) | 0,342 → **0,153** (g = 0,1) | 0,690 → 0,415 |
| tệp thật không VSS (330) | 0,228 → **0,047** (×0,21) | 0,498 → 0,173 |

**Đính chính m01.** RTF A1 0,0197 của m01 đếm hợp ứng viên của **3 seed** (5,0 ứng viên / tệp). Với 1 nền khi nộp, A1 fp32 = 0,342 × 0,134 / 4 ≈ **0,0115**.

## 3. int8 động cho thành viên (job, fold 0 vi, mô hình fold 0; điểm fp32 khớp pred OOF, max|Δ| ≤ 1e-4)

Δ gộp = |Δ thành viên| × hệ số gộp 0,5·sc (whisper 0,186; Zipformer 0,203).

| thành viên | quần thể | N (dương) | fp32 → int8 cpu-s / ứng viên | Δ logit gộp TB / p99 / max | AUC fp32 → int8 |
|---|---|---|---|---|---|
| whisper A1 (Linear các tầng encoder) | mọi ứng viên | 500 (93) | 0,135 → 0,056 (**×2,41**) | 0,083 / 0,42 / 0,72 | 0,846 → 0,838 |
| whisper A1 | p nền ≥ 0,1 | 500 (255) | 0,133 → 0,056 (×2,37) | 0,085 / 0,40 / 0,62 | 0,760 → 0,760 |
| Zipformer A2 (211 Linear) | mọi ứng viên | 300 (50) | 0,172 → 0,139 (×1,24) | 0,031 / 0,16 / 0,31 | 0,843 → 0,842 |
| Zipformer A2 | p nền ≥ 0,1 | 300 (161) | 0,168 → 0,139 (×1,21) | 0,038 / 0,21 / 0,43 | 0,739 → 0,740 |

Hai biến thể whisper khác, đo trực tiếp với N = 96:
- chỉ lượng tử FFN: ×1,62, |Δ| nhỏ hơn khoảng 28 %;
- lượng tử theo kênh: không tốt hơn.

**Đọc kết quả:**
- Δ p99 của whisper (0,40) xấp xỉ khoảng cách ngưỡng 0,5 % ↔ 1 % (0,25–0,55 logit, 4 tổ hợp). Vì vậy **int8 whisper chưa được coi là miễn phí**: phải qua cổng ghep_thu (§6, G2).
- Zipformer int8 lãi ít (×1,2), vì phần lớn chi phí nằm ngoài nn.Linear (conv, các mô-đun Scaled* riêng).
- ONNX Runtime chưa có trong `.venv`. Bản int8 sherpa-onnx được tài liệu cộng đồng báo nhanh 2–5× với WER tăng < 1 % (không có bảng đối chứng sạch). Muốn dùng phải thêm phụ thuộc (Apache-2.0), đổi lại được thêm khoảng ×1,5–2 cho Zipformer. Chưa đáng làm trước G1.
- Tham khảo whisper-small int8 động trên CPU: [arXiv 2511.08093](https://arxiv.org/abs/2511.08093) (2025, CC BY) báo đây là cấu hình CPU nhanh nhất, độ chính xác giảm nhỏ. Bài đo ASR WER, không đo điểm phân loại như bài của ta.

## 4. Các đòn bẩy khác (đo hoặc ước)

| đòn bẩy | số | kết luận |
|---|---|---|
| D1. Dùng chung tiền xử lý | mel whisper 0,0008 cpu-s / ứng viên (0,6 % A1); fbank Zipformer tương tự; đầu CNN XLS-R (0,261 cpu-s/s) đã dùng chung giữa thân và nhánh FT | **không có gì để cắt** |
| D2. Gộp cửa sổ chồng nhau trong tệp (`overlap.py`) | A1 ±0,6 s: tổng cửa sổ 0,419 → 0,267 s/s âm (×0,64); sau cổng 0,169 → 0,112 (×0,66). Zipformer ±1,0 s: ×0,56–0,60 | phải học lại, vì ngữ cảnh attention đổi; lãi tuyệt đối sau cổng ≈ 0,002, **để sau** |
| D3. Cắt tầng whisper 6 → 4 / cửa sổ 1,2 → 0,8 s | chi phí ×0,67 (tuyến tính theo tầng / khung); h03b: L4 W06 qua cổng encoder | học lại 5 fold (≈ 1 GPU-giờ); lãi ≈ 0,001 sau cổng, **không đáng** |
| D4. FT-4v6: chưng cất FT-4v với `--layers 6` (nhánh từ `hs[6]`) | chi phí = FT-2 ⇒ S-c 0,0025 | đòn bẩy duy nhất lấy lại 0,02–0,046 mà không cần P0 đổi hệ thống. Rủi ro: lý do của I1 là vang cần các tầng nông. FT-4 6 tầng (khác mất mát) chỉ đạt vi 7a 0,594, so với FT-4v 0,698, nên chưa tách được phần đóng góp của số tầng |
| D5. Cổng theo dải ngưỡng (§2) | ×0,45 natvi, ×0,21 tệp thật | **làm ngay** |

## 5. Bảng ngân sách (4 nhân, TB tệp vi natvi; p90 theo tệp trong ngoặc)

Thành viên:
- A1 fp32: 0,0115 (p90 0,023).
- A1 + cổng: 0,0051 (0,014).
- A1 + cổng + int8: 0,0022 (0,006).
- Zipformer fp32: 0,0145 (0,029).
- Zipformer + cổng: 0,0065 (0,018).
- Zipformer + cổng + int8: 0,0053.

| cấu hình | S-a (giữ FT-2) | S-b (FT-4v thay FT-2) | S-c (FT-4v6) |
|---|---|---|---|
| nền (FT-4v + verify) | 0,049 | 0,025 | 0,0025 |
| STACK = nền + A1 fp32 | **0,060** (chạm trần) | 0,036 | 0,014 |
| STACK + Zipformer, không cổng | **0,075 VƯỢT** | 0,051 | 0,029 |
| STACK + Zipformer, cổng 0,1 | 0,061 VƯỢT nhẹ | **0,037** | 0,014 |
| STACK + Zipformer, cổng + int8 whisper | 0,058 (còn 0,002) | 0,034 | 0,011 |
| **chỗ cho thành viên 3–4 (≈ 0,005–0,0065 mỗi cái sau cổng)** | **0** | **≈ 0,023 ⇒ 3–4 cái** | ≈ 0,045 |

**Rủi ro thước:**
- «/4» là song song lý tưởng; torch 4 luồng trên lô cửa sổ nhỏ thường chỉ đạt ×3–3,5. Có thể chia ứng viên ra nhiều tiến trình, nhưng thực tế nên nhân 1,15–1,3.
- Mọi số đo trên máy tải 34–45, nên lệch về phía bi quan.

## 6. Đề xuất + cổng đặt trước

**G1 — cổng p nền ≥ 0,1 cho mọi thành viên gộp muộn (0 GPU, CPU vài phút, xác suất qua ≈ 90 %).**
- Cơ chế: thành viên chỉ đổi logit trong dải ±3,9. Ứng viên có p nền < 0,1 không thể vượt ngưỡng 2 % (đo ở §2).
- Làm: bản `gop` có cổng (cùng pred, chỉ thay `p` bằng nền khi p_nền < 0,1) → `ghep_thu` @ 0,5 %, 3 seed vft4v / s1 / s2.
- Cổng: 7a vi, Req 10 ghép vi, vu oan (b) **bằng hệt** bản không cổng. Nếu chỉ lệch Req 10 do A2 cặp đỉnh dưới ngưỡng, thì |Δ| ≤ 0,005 mọi seed.
- RTF: A1 0,0115 → 0,0051; Zipformer 0,0145 → 0,0065.

**G2 — int8 cho whisper A1 (0 GPU, CPU ≈ 25 cpu-phút để đoán lại 26 k ứng viên × 5 fold, chia 2 job 00_; xác suất qua ≈ 60 %).**
- Cổng: @ 0,5 %, 3 seed nền, 7a vi TB ≥ bản fp32 − 0,005, không seed nào tụt > 0,01, vu oan (b) ≤ fp32 + 1 tổng 3 seed. Kèm dải đuôi 0,2–2 %.
- Lãi: 0,0051 → 0,0022 (sau cổng). Chỉ đáng làm nếu rơi vào S-a.

**G3 — câu hỏi cho P0 (ghi `lanes/DE_XUAT/`, Long quyết):**
1. FT-4v thay FT-2 cho mọi lane (S-b) hay nhánh riêng (S-a)? Cả hai đều phải sửa `Product`: giữ tầng 0–11 thay cho `_l6`, và kiểm `FTHead.first`.
2. OOF fp16 / fp32 so với sản phẩm int8: đo lại 7a / vu oan ở int8 trên ít nhất tệp thật vi + một tập con tệp sửa. Cảnh báo áp cho cả FT-2.
- Chi phí: 0 GPU, CPU ≈ (0,504 + 0,185) × số giây âm. 570 tệp thật ≈ 1,5 cpu-giờ.

**G4 — FT-4v6 (chỉ khi P0 chọn S-a; 5 fold × 2 seed ≈ 6 GPU-giờ; xác suất qua ≈ 30–35 %).**
- `ft4.py --thay ft3d --layers 6 --rank 16`, giữ `FT4_BANK=rir_bank_day.npz` như FT-4v.
- Cổng @ 0,5 %, so đúng seed: 7a vi ≥ vft4v − 0,01 trên 2/2 seed; vang03 ghép vi không tụt quá ×0,05; vu oan (b) ≤ nền + 1.
- RTF: nền 0,049 → 0,0025.

**Không đề xuất:** D2 / D3 (học lại để được ≈ 0,001–0,002) và ONNX (thêm phụ thuộc để được ≈ 0,002) chừng nào chưa có G1 + G3.

## 7. Ghi chú về mã đã kiểm

**Lỗi im lặng ở `he_thong_p1/v6/product/fthead.py:50–55` + `pipeline.py:192`:**
- `src = layers_fp32[first - (N_LAYERS - len(layers_fp32)):]` với first = 0 và 6 tầng cho ra `[-6:]`, tức là cả 6 tầng 6–11.
- Không có assert nào chặn.
- Mọi gói nộp dùng FT-4v (vft4v, STACK) qua `Product` hiện tại sẽ cho điểm vô nghĩa.

**Thăm dò này không sửa tệp nào.** Bản dựng đúng trong `rtf_probe.py` gọi `FTHead(ckpt, L12, ln)` với đủ 12 tầng.

## 8. Đo chính thức ở int8 — đã xếp 11/11 ≈ 23:50 (theo yêu cầu điều phối)

**Mã** (tệp mới, không sửa mã có sẵn): `experts/P4/n1111/q06_rtf/`.
- `int8_ft4v.py`: thân int8 → `hs[0]` → FT-4v 12 tầng int8, khúc 32 s như `Product.encode`.
- `thanh_vien.py`: gộp muộn + G1 cổng p ≥ 0,1 + G2 whisper int8.
- `bao.py`: gom kết quả.

**Chuỗi job** (hàng đợi `hang_doi_1111k.sh`, 1 luồng mỗi job):

| bước | job | việc |
|---|---|---|
| 1 | `00_q06_i8_a_smoke` | 3 tệp so OOF fp; kiểm bản gộp trùng `m01_nen_vi_vft4v` |
| 2 | `00_q06_i8_b_w0..4` | whisper int8 theo fold |
| 3 | `00_q06_i8_f{0..4}_s{00..15}` | 80 phần trích FT-4v int8 |
| 4 | `30_q06_c1_verify` | `boundary_oof_ft4vq_f*` → `ft3_ghep` → `cham_bo_moi --ban vft4vq` |
| 5 | `30_q06_c2_gop` | gộp: q06_A1g_vft4v, q06_A1qg_vft4v, q06_A1_vft4vq, q06_A1qg_vft4vq, q06_ZAqg_vft4vq (nếu Zipformer đủ 5 fold) |
| 6 | `30_q06_c3_*` | `ghep_thu` @ 0,5 % qua `run_serial` + 3 dòng + `kenh_cap_dai` (A2 ≤ 20 s) |
| 7 | `30_q06_c9_bao` | ghi `experts/P4/dem/N1111_Q06_INT8.md` và tự ghi CONTEXT |

**Cổng đặt trước:** nằm ở `bao.py: CONG`.
- I8 nền / STACK: 7a ≥ −0,01; 7b ≥ −0,02; vu oan ≤ +1; Req 10 ≥ −0,01.
- G1: |Δ 7a vi| ≤ 0,002, vu oan bằng, |Δ Req 10| ≤ 0,005.
- G2: Δ logit gộp p99 ≤ 0,5 / max ≤ 1,0; 7a vi ≥ −0,005; vu oan ≤ +1.

**Giới hạn:**
- Chỉ đo seed 0.
- Chỉ nhánh FT-4v chạy int8. TCN-reg, khung z và đầu cả tệp vẫn dùng khung fp32 có sẵn.
- verify_v1 học lại trên p6 int8.
