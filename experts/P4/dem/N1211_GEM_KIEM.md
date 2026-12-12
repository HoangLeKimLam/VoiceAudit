# N1211 GEM — kiểm toán OOF (PHAN_TICH_DE_XUAT_P4_1112 §3), nền MULCQG + LEN, 11/12 23:30

Mã: `experts/P4/n1211/gem/a/kiem.py` (nối dữ liệu kho vào manifest của Gemini rồi gọi NGUYÊN `goc/audit_oof_p4.audit_oof`; cạnh đó đếm theo định nghĩa P0 `req_check`), `gt.py tran` (trần 24 đề cử). Số thô: `n1211/gem/a/out/{kiem.json, kiem.log, tran_*.log}`. Job `9j_a_01b_kiem`, `9j_a_03_kiem_a1r` (0 lỗi).
Nền: records cuối `cache/n1210_chac/rec_{vi_f5_R1|en_f5_R0}_<s>` (A2X + A1R + LEN), trước LEN `VA_i8du n1206_bac1/rec_mulcqg_<s>`, trước MULCQG `rec_nen_<s>`; vi = natvi (b) 3 180 tệp (521 thật), en = naten 3 810 tệp (639 thật). Số «a / b / c» = vft4v / vft4vs1 / vft4vs2.

**Diễn giải khi nối** (script Gemini giả định đầu vào):
- «cửa sổ 6 s» = ±3 s quanh mỗi đề cử của bảng H6 (`n1113_h6i8/ung.pkl`: LoRA W6B2 chấm đoạn 6 s có đỉnh ở giữa; MULCQG xét ±0,5 s quanh đề cử). Điểm w2v-BERT chỉ có TẠI đề cử (không có dãy theo khung) ⇒ phân vị so với phân phối điểm tại đề cử của tệp thật, không phải mọi khung.
- Nhãn xoá trong kho có `start`/`end` = mốc ± 0,25 s (nhân tạo) ⇒ hàm lặng Gemini áp trên [start − 60 ms, end + 60 ms] luôn ra 0 %; số P0 dưới đây dùng mốc ± 60 ms.
- `is_copy_move` = `donor_where == 'cung_ban_ghi'`: **mọi 907 thao tác ghép natvi (và gần hết naten) đều lấy từ chính bản ghi** ⇒ «ghép nội tệp» không phải một nhóm con, mà là toàn bộ phân phối ghép của OOF.
- Không có nhãn «rút lặng» trong natvi / naten (chỉ ở catlang_B / bản sinh B2); không tệp nào > 2 phút (dài nhất 28 s).

## Q1 — độ phủ đề cử tầng 1 cột xoá (vi; en kèm)
| | vi | en |
|---|---|---|
| mối xoá thật | 537 | 594 |
| trong cửa sổ 6 s của ≥ 1 đề cử | 476 (88,6 %) | 552 (92,9 %) |
| có đề cử trong ±0,5 s (được w2v-BERT / MULCQG chấm đúng chỗ) | 420 (78,2 %) | 532 (89,6 %) |
| bỏ sót (P0 seg_match) | 277 / 278 / 275 | 203 / 197 / 210 |
| … trong cửa sổ 6 s | 233 / 234 / 231 (84 %) | 169 / 163 / 176 (83 %) |
| … có đề cử ±0,5 s | 183 / 186 / 181 (66 %) | 149 / 143 / 156 (73 %) |
| … KHÔNG có đề cử ±0,5 s (lỗi tầng 1 XLS-R + Zipformer) | 94 / 92 / 94 (34 %) | 54 / 54 / 54 (27 %) |

Điểm LoRA w2v-BERT (TB logit 3 seed) của mối bỏ sót có đề cử, xếp hạng so với điểm tại đề cử của tệp thật cùng ngôn ngữ (vi p50 −7,83, p90 −4,33, p98 −0,95, p99,5 +1,32): **trung vị hạng 0,977–0,984 (vi), 0,979 (en)**; vượt p90: vi 77–79 %, en 92–93 %; vượt p98: vi 49–52 %, en 47–49 %; vượt p99,5: vi 30–34 %, en 36–38 %.
⇒ Trong ~280 mối xoá vi bỏ sót: ~⅓ lỗi tầng 1 (không có đỉnh để chấm), ~⅔ có đỉnh và w2v-BERT chấm cao (nửa số > p98 điểm đề cử tệp thật) nhưng vẫn dưới ngưỡng cấp tệp 0,5 % — tầng 2 phân biệt được, ngưỡng đuôi chặn.

## Q2 — trần α mối xoá (cắt trong lặng, phụ thuộc lưới, cross-fade)
| | vi | en |
|---|---|---|
| mối xoá bắt được (P0) | 260 / 259 / 262 | 391 / 397 / 384 |
| … đã bắt TRƯỚC MULCQG + LEN (rec_nen) | 179 / 164 / 166 | 330 / 341 / 323 |
| … chỉ bắt nhờ MULCQG hoặc LEN | 81 / 95 / 96 (31–37 %) | 61 / 56 / 61 (14–16 %, toàn LEN) |
| … trong đó chỉ nhờ LEN (không có ở records trước LEN) | 32 / 35 / 30 (12–13 %) | 61 / 56 / 61 |
| mốc nằm trong lặng (±60 ms đều lặng, hàm Gemini): bắt / sót | 1 / 1 | 13 / 14 |
| cross-fade > 5 ms: trong bắt / trong sót | 78 / 69 / 71 (≈ 28 %) · 139 / 148 / 146 (≈ 52 %) | 136 / 137 / 131 (≈ 35 %) · 106 / 105 / 111 (≈ 52 %) |
| nối cứng 0 ms: trong bắt / trong sót | 130–136 (≈ 51 %) · 83–89 (≈ 31 %) | 153–158 (≈ 40 %) · 64–69 (≈ 32 %) |
| tỉ lệ nhãn có cross-fade > 5 ms (toàn OOF) | 40,4 % | 40,7 % |

⇒ Ở natvi kênh gốc, mốc xoá gần như không bao giờ rơi trọn trong lặng (vi 2 / 537, en 27 / 594) ⇒ tỉ lệ (a) của Gemini ≈ 0 trên OOF, không ước được α từ đây. Một phần ba mối bắt được ở vi chỉ có nhờ lưới codec (MULCQG / LEN) — đúng phần sẽ mất qua kênh app (lưới bị ghi đè). Cross-fade > 5 ms gần như gấp đôi tỉ lệ trong nhóm sót.

## Q3 — giải phẫu lỗi (vi; en kèm)
**FP dòng xoá (7b; dòng xoá không seg_match mối xoá thật):** vi 151 / 148 / 160, en 170 / 180 / 159.
| vi (TB) | số | % |
|---|---|---|
| tâm ≤ 250 ms một mép ghép thật | 100 | 66 % |
| trong lòng đoạn ghép thật | 3 | 2 % |
| trên tệp nhãn 02 | 2 | 1 % |
| trên tệp thật 01 | 3,7 | 2 % |
| lơ lửng trong tệp 03 khác | 44,3 | 29 % |
| (kèm) dòng do LEN thêm | 29,3 | 19 % |
en: 66 % / 0 / 1 / 6 / 8 … mép ghép chiếm 91 % (155 / 164 / 144).
Số của hàm Gemini (khớp 1–1 tham lam, khác định nghĩa P0): mép ghép 106 / 102 / 114, 02: 2, khác 44–46.

**Req 10 P4 vi không đạt** (định nghĩa W5): ghép 240 / 259 / 253 sai = lệch mép 57 / 60 / 55, sai loại (ghép → dòng xoá) 46 / 48 / 50, bỏ sót 137 / 151 / 148; xoá 277 / 278 / 275 sai = lệch 3 / 3 / 2, sai loại (xoá → dòng ghép) 35 / 34 / 27, bỏ sót 239 / 241 / 246.
- «80 ca sai loại» ≈ 81–84 / nền: **ghép → xoá 46–50 (≈ 58 %), xoá → ghép 27–35 (≈ 42 %)**. Ghép copy-move trong nhóm ghép → xoá: 46 / 48 / 50 = 100 % (vì mọi ghép OOF là cùng bản ghi).
- «60 ca lệch mép»: 55–60 / nền (ghép). Trần 24 đề cử (`gt.py tran`, mọi dòng ghép cổng có nhãn, vi không VSS): A1R hiện hành trúng cả hai mép 456 / 446 / 465 trên 505 / 496 / 506 dòng; **tồn tại đề cử trúng 498 / 488 / 497** ⇒ **42 / 42 / 32 dòng A1R xếp sai mà đề cử đúng đã có sẵn** (en 43 / 49 / 43). Cận trên nếu chọn hoàn hảo ≈ +36–42 mép ghép / 1 444 thao tác P4 vi ≈ **+0,025–0,029 Req 10 P4 vi** (cận lỏng: chưa trừ bộ lọc chồng dòng `khac` của A1R). v3 (không A1R) 452 / 439 / 449.

## Q4 — tệp thật 01 bị báo (Req 4), theo nguồn dòng
| nguồn (records cuối) | vi | en |
|---|---|---|
| tổng tệp thật bị báo | 13 / 12 / 16 (TB 13,7) | 18 / 16 / 18 (TB 17,3) |
| (a) chỉ dòng ghép P4 | 3 / 3 / 6 | 5 / 4 / 5 |
| (b) chỉ dòng xoá P4 trước LEN | 3 / 2 / 3 | 3 / 3 / 3 |
| (c) chỉ dòng LEN thêm sau giải mã | 1 / 1 / 1 | 1 / 2 / 2 |
| (d) giao (LEN + xoá / LEN + ghép) | 0 | 2 / 1 / 1 |
| không dòng P4 (kênh 02 lane khác) | 6 / 6 / 6 | 7 / 6 / 7 |
Nguồn tệp: vi celeb 10 / vox 2–4 / vsasv 0–2; en edacc 9–10 / voxp 7–8. Rút lặng / > 2 phút: 0 (không có trong OOF).
⇒ **LEN sau giải mã chỉ góp 1 tệp thật vi / nền và 1–3 tệp en / nền** (tính cả giao). Gần một nửa Req 4 (6 vi, 6–7 en) đến từ kênh 02 của lane khác, ngoài tầm P4. Giả thuyết «+4–6 tệp lố do LEN» của Gemini §1.5 không khớp: P4 (ghép + xoá + LEN) chiếm 7 / 6 / 10 tệp vi — đúng tầm 2 × 0,5 % × 521 ≈ 5,2 cộng trượt phân vị.

## Q5 — giao diện P0 và LoRA (từ tài liệu kho)
- `experts/P4/p4_ghep_xoa_v1/score.py` (1.2.0) nhận từ P0 qua `ctx`: `fuse1` (T, 6) bắt buộc, `lang`, tuỳ chọn `hidden_states` / `hs0_khuc` = **chỉ hs[0] của thân XLS-R int8 chung** (đầu vào tầng 1), và `luoi` (lưới codec đã tính). README đã ghi hướng «nhận `hidden_states` / FT-2 / z dùng chung từ thân P0 qua ctx» nhưng **hợp đồng hiện không có tensor 12 tầng** — muốn tầng 1–4 phải xin P0.
- RTF: `lanes/CHUNG.md` dòng 93 chỉ tiêu 15 «RTF CPU 4 nhân ≤ 0,6» cả hệ (P0 hiện tệp 1–10 phút 0,32, tệp ngắn 0,5–0,6 do chi phí cố định); dòng 162 ngân sách lane P4 ≤ 0,06 «khi nộp»; `card.json` đo «RTF 300 s» (một tệp 5 phút), không phải trung bình tập. Đo của gói: tệp vi 302 s RTF 1,88–3,01.
- LoRA xoá (`n1116/vong_1118/ssl_ft8.py`, cấu hình W6B2: FT8_K 6, đoạn 6 s): **3 seed dùng chung một thân `facebook/w2v-bert-2.0 @ da985ba`** (6 tầng đầu đóng băng chạy trực tuyến, 12 tầng 7–18 bọc LoRA), **cùng vị trí LoRA** (8 lớp tuyến tính mỗi tầng: q, k, v, out, ffn1/ffn2 intermediate + output; r 16, α 32, dropout 0,1). Khác nhau: seed khởi tạo đầu `dau(4, 1024)` (LayerNorm + Linear + 2 Conv1d + attention pooling, học toàn phần, không phải LoRA) và thứ tự lô; mỗi fold một bộ (5 fold × 3 seed = 15). ⇒ gộp ΔW = ⅓ Σ B_s A_s làm được về cấu trúc, nhưng ba đầu phi tuyến khác nhau phải gộp riêng (hoặc giữ 3 đầu trên một thân đã gộp) — không còn tương đương TB logit 3 seed.
