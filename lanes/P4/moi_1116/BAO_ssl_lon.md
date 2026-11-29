# BAO ssl_lon — backbone SSL lớn đóng băng cho mối XOÁ (7b / 10x)

Agent `ssl_lon`, 16/11. Mã: `experts/P4/n1116/ssl_lon/ssl_lon.py`. Cache: `experts/P4/cache/n1116_ssl_lon/`.

## 0. Cổng — đặt TRƯỚC khi xem số (ghi lúc 16/11, trước job GPU đầu tiên)

Thước: OOF 5 fold theo người (`it["fold"]`), 1 seed, cùng một đầu nhỏ, cùng bảng tâm cho mọi backbone. Đối chứng nền = XLS-R 300M Gustking đóng băng qua CÙNG giao thức (`gust`).
Âm khi chấm AUC = tâm trên tệp thật, bỏ VSS ở vi (như `x1.cong`). Dương = cách mốc xoá ≤ 0,1 s ((a)) hoặc chính mốc xoá ((b)).

- **G1 (chấm lại ứng viên, cột 1 kiểu H6):** AUC (a) vi ≥ AUC (a) vi của `gust` + 0,05 **và** z-TB(probe, logit H6) trên (a) vi ≥ AUC H6 + 0,02 (tín hiệu phải bổ sung cho H6, không chỉ mạnh riêng).
- **G2 (đề cử dày cho nhóm không ứng viên):** AUC (b) vi trên nhóm không ứng viên (H6 max ±0,5 s < 0,02) ≥ 0,80.
- Qua G1 hoặc G2 → Bước 2 (ghép + `ghep_thu` + `tc.py` 3 seed, cổng BRIEF). Không qua cả hai → dừng; chỉ cân nhắc tinh chỉnh (LoRA) nếu backbone tốt nhất hụt cổng ≤ 0,03.
- Độc lập: báo Pearson(probe, logit H6) trên (a); không đặt ngưỡng cứng, nhưng corr > 0,6 coi là «không độc lập» khi diễn giải.

## 1. Bước 1 — probe đóng băng (OOF 5 fold theo người, 1 seed)

**Bảng tâm** (`tam.pkl`): (a) 8 107 ứng viên của `ung.pkl` (nhãn `yx` của `x1/lab_x.npz`, ±0,1 s; dương 1 731, vi 962); (b) dày: 1 498 mốc xoá thật (vi 904, en 594) + âm ngẫu nhiên **5 / tệp thật, 2 / tệp sửa** (cách mọi mốc sửa ≥ 1 s; ít hơn gợi ý 10/5 để cache ≤ 60 GB), 24 122 tâm, 8 949 tệp. Nhóm không ứng viên tái lập đúng 32,6 % (295 / 904 mốc vi).

**Đặc trưng**: cả tệp qua backbone (fp16), giữ 4 tầng, cắt ±25 khung 50 fps quanh tâm → (N, 4, 51, D). Tầng: w2v-BERT 2.0 {6, 10, 14, 18} / 24; XLS-R 1B {10, 18, 26, 34} / 48; Gustking 300M {6, 9, 12, 16} / 24.
**Đầu**: softmax trộn tầng → LN → Linear 128 → 2 × Conv1d k5 → [attention pool ‖ TB 5 khung giữa] → logit; AdamW 1e-3 (trọng số tầng 2e-2), OneCycle, 6 epoch, bs 256; học trên (a) ∪ (b) các fold khác.

| tập | n+ / n− | **w2v-BERT 2.0** | XLS-R 1B | Gustking 300M | TB w2v-BERT + XLS-R 1B | X1 | H6 |
|---|---|---|---|---|---|---|---|
| vi (a) tất cả | 962 / 531 | **0,905** | 0,875 | 0,768 | 0,923 | 0,779 | 0,812 |
| vi (a) xoa_loi_ky | 158 / 531 | **0,861** | 0,834 | 0,667 | | 0,735 | 0,785 |
| vi (a) fade ≥ 20 ms | 337 / 531 | **0,886** | 0,853 | 0,720 | | 0,772 | 0,788 |
| vi (b) tất cả | 904 / 2 905 | **0,978** | 0,967 | 0,944 | 0,986 | — | 0,848 (max ±0,5 s) |
| vi (b) không ứng viên | 295 / 2 905 | **0,956** | 0,929 | 0,891 | | — | 0,546 |
| vi (b) xoa_loi_ky | 200 / 2 905 | **0,968** | 0,954 | 0,917 | | — | 0,779 |
| vi (b) fade ≥ 20 ms | 387 / 2 905 | **0,969** | 0,954 | 0,920 | | — | 0,796 |
| en (a) tất cả | 769 / 339 | **0,948** | 0,939 | 0,856 | 0,965 | 0,600 | 0,813 |
| en (a) xoa_loi_ky | 84 / 339 | **0,923** | 0,918 | 0,808 | | 0,595 | 0,780 |
| en (a) fade ≥ 20 ms | 299 / 339 | **0,945** | 0,932 | 0,819 | | 0,590 | 0,793 |
| en (b) tất cả | 594 / 3 395 | 0,992 | **0,994** | 0,986 | 0,997 | — | 0,916 |
| en (b) không ứng viên | 107 / 3 395 | 0,969 | **0,975** | 0,952 | | — | 0,546 |

XLS-R 1B: Pearson với logit H6 trên (a) vi 0,447 (trong dương 0,250 / âm 0,174); z-TB với H6 0,867. Tương quan w2v-BERT ↔ XLS-R 1B trên (a) vi 0,71.

**Độc lập với H6** trên (a): w2v-BERT vi Pearson(probe, logit H6) 0,433 (Spearman 0,478); **trong dương 0,196, trong âm 0,143**; en 0,450 (0,223 / 0,154). z-TB(probe, logit H6) cùng trọng số: vi 0,812 → 0,882, en 0,813 → 0,913 (thấp hơn probe một mình → H6 kéo xuống; trọng số bằng nhau không tối ưu).

**Kiểm lối tắt mức tệp** ((b), âm lấy trong CÙNG loại tệp): w2v-BERT vi AUC dương vs âm trên tệp thật 0,978 / trên mọi tệp sửa 0,979 / **trên chính tệp xoa_loi 0,975** (en 0,992 / 0,992 / 0,989) → tín hiệu khu trú tại mối, không phải «tệp này đã qua xử lý».

**Cổng**: G1 QUA (0,905 ≥ 0,768 + 0,05; z-TB 0,882 ≥ 0,812 + 0,02). G2 QUA (0,956 ≥ 0,80) — nhưng **chính đối chứng Gustking cũng qua G2 (0,891)**: AUC với âm ngẫu nhiên không đo được sức đề cử ở ngưỡng mức tệp; phép đo đúng là tỉ lệ bắt ở τ = phân vị 0,995 của max trên tệp thật (mục 2b).

### Bước 2 — đặt trước khi chạy ghep_thu
- **W2B (chính)**: bản sao `h6w2b.py` của `h6i8.py` (tái lập h6i8f_vft4v sai khác 0,0 khi không thêm thành viên); cột xoá vi: z-TB của (a2z, x1x, x1g, **w2b**), λ 1,0 như H6; en giữ nguyên → en phải trùng TR3. Cột ghép = h32tr3_<s>.
- **W2BE (phụ)**: như W2B + en: z = z(w2b) trên đỉnh cột 1 của q06i8d_<s>.
- Cổng: như BRIEF (7b vi TB ≥ +0,02, không seed nào giảm > 0,01; vu oan ≤ +1; 7a vi không giảm > 0,005).

## 2. Bước 2 — w2v-BERT 2.0 làm thành viên cột xoá (chấm lại ứng viên `ung.pkl`, fold đúng)

OOF probe trên (a) = điểm ứng viên (đầu fold f chấm tệp fold f). `h6w2b.py` là bản sao `h6i8.py` (không sửa gốc); chạy không thêm thành viên tái lập `h6i8f_vft4v` sai khác 0,0. Cột ghép = `h32tr3_<s>` cho mọi bản. Thước cuối (`tc.py --thuoc cuoi`), 3 seed.

| bản | cột xoá vi | cột xoá en | 7a vi | **7b vi** | 10x vi | vg vi | v03 vi | 7a en | **7b en** | 10x en | v03 en |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TR3 | H6 (z-TB a2z, x1x, x1g) | X0 int8 | 0,8029 | 0,4245 | 0,2988 | 10 | 18 | 0,8587 | 0,5091 | 0,3869 | 28 |
| W2B (chính, đặt trước) | z-TB(a2z, x1x, x1g, **w2b**) | như TR3 | 0,8033 | 0,4446 | 0,3161 | 10 | 19 | 0,8587 | 0,5091 | 0,3869 | 28 |
| W2BE (phụ, đặt trước) | như W2B | + z(w2b) | 0,8033 | 0,4446 | 0,3161 | 10 | 19 | 0,8611 | **0,6215** | **0,5206** | 29 |
| W2BA (chọn SAU khi xem AUC (a)) | z-TB(H6) **+ z(w2b)** | + z(w2b) | 0,8033 | **0,4777** | **0,3559** | 10 | **23** | 0,8611 | 0,6215 | 0,5206 | 29 |
| W2BAN | W2BA, nén đơn điệu p > 0,5: σ(logit / 3) | như W2BA (nén) | 0,8031 | 0,4714 | 0,3473 | 10 | 21 | 0,8607 | 0,6146 | 0,5096 | 29 |
| **WXA** (chọn sau) | z-TB(H6) + z(TB logit w2v-BERT, XLS-R 1B) | + z(TB w2v-BERT, XLS-R 1B) | 0,8033 | **0,4921** | **0,3738** | 10 | 20 | 0,8600 | 0,5715 | 0,4658 | 29 |
| WXAN | WXA + nén σ(logit / 3) | như WXA (nén) | 0,8031 | 0,4870 | 0,3672 | 10 | 19 | 0,8592 | 0,5595 | 0,4479 | 29 |

7b vi theo seed (vft4v / s1 / s2): TR3 0,4167 / 0,4243 / 0,4324; W2B 0,4280 / 0,4401 / 0,4658 (+0,011 / +0,016 / +0,033, TB **+0,0201**); W2BA 0,4736 / 0,4734 / 0,4861 (+0,057 / +0,049 / +0,054, TB **+0,053**); W2BAN 0,4592 / 0,4704 / 0,4847; **WXA 0,4866 / 0,4896 / 0,5000 (+0,070 / +0,065 / +0,068, TB +0,068)**; WXAN 0,4819 / 0,4816 / 0,4974. «vg» = tổng 3 seed tệp thật (b) có dòng ghép; «v03» = tổng 3 seed tệp thật có BẤT KỲ dòng 03 (ghép + xoá).

- **W2B qua cổng BRIEF sát nút**: 7b vi +0,0201 (cổng +0,02), không seed giảm, vg +0 / v03 +1, 7a vi +0,0004. en trùng TR3 (đúng thiết kế).
- **W2BA** mạnh hơn nhiều (+0,053, cả 3 seed +0,05), vg +0, 7a vi không giảm — nhưng **v03 vi 18 → 23**. Chọn sau khi nhìn AUC (a) giữa 3 cách gộp (TB 4 thành viên 0,931 / H6 + z(w2b) 0,948 / H6 + 2 z(w2b) 0,944 trên ứng viên vi có đỉnh nền ≥ 0,02; H6 0,920) → có thiên lệch chọn nhẹ (1 vô hướng, 3 điểm).
- Nguyên nhân một phần của v03 tăng: W2BA cộng thêm làm điểm **bão hoà 1,0 ở fp16** (tệp thật vi VSS có max ≥ τ: 5 → 10 ở vft4v) → hoà ngưỡng. W2BAN (nén đơn điệu, không dùng nhãn) giảm v03 về 21 nhưng mất 0,006 7b. Phần còn lại: τ kênh xoá tính trên tập thật có VSS, probe đổi cân bằng VSS / không VSS (p90 max tệp thật không VSS 0,305 → 0,488).
- Nếu «vu oan ≤ +1» của cổng hiểu là vg (cột vu oan ghép của bảng TR3) thì W2BA qua; nếu là v03 thì chỉ W2B qua. **P0 quyết.**
- en: probe w2v-BERT cho kênh xoá en +0,11 7b en, +0,13 10x en (v03 en +1).

## 2b. Đề cử dày (nhóm không ứng viên) — đo ở ngưỡng mức TỆP

Chấm dày mọi tệp gốc natvi / naten (9 010 tệp, 24 h) bằng w2v-BERT + đầu của fold CHÍNH tệp đó (cửa sổ ±0,5 s, bước 40 ms) → `day_w2vbert_m.pkl`. τ = phân vị 0,995 «higher» của max trên tệp thật (vi bỏ VSS: τ H6 tái lập đúng 0,983 / 28,8 %). «hợp» = max(ECDF H6, ECDF probe) theo max tệp thật, ngưỡng lại ở 0,995.

| | bắt (vi, 904) | không ứng viên vi (295) | xoa_loi_ky vi (200) | bắt (en, 594) | không ứng viên en (107) |
|---|---|---|---|---|---|
| H6 | 0,288 | 0,000 | 0,095 | 0,342 | 0,000 |
| w2v-BERT dày | 0,093 | 0,041 | 0,020 | 0,052 | 0,009 |
| hợp | 0,281 | 0,031 | 0,065 | 0,327 | 0,000 |

**AUC 0,956 với âm ngẫu nhiên KHÔNG chuyển thành sức đề cử**: τ probe (logit 4,9 vi / 6,5 en) đặt bởi đỉnh cao nhất trong ~500 khung của mỗi tệp thật; cần FPR mỗi cửa sổ ~1e-4, vùng mà 5 âm ngẫu nhiên / tệp không dạy được. Đây đúng là chỗ G2 (AUC (b)) bị thổi phồng — đối chứng Gustking cũng «qua». Thử một vòng âm khó (mục 2c).

## 2c. Một vòng âm khó (1 seed)

Âm khó = ≤ 3 đỉnh cao nhất / tệp của chấm dày OOF (cách nhau ≥ 0,3 s, cách mọi mốc sửa ≥ 1 s): 26 099 tâm (4 854 trên tệp thật) → `tam_hn.pkl` (nhóm «c»), trích thêm `f_w2vbert_c.npy`, học lại đầu trên a + b + c (`oof_w2vbert_hn.npy`, `m_w2vbert_hn_f*.pt`), chấm dày lại (`day_w2vbert_hn.pkl`).
Lưu ý: âm khó của fold f lấy từ điểm OOF của tệp fold khác (do đầu fold khác chấm) — không dùng nhãn fold f.

| | AUC (a) vi | AUC (b) vi | (b) không ứng viên vi | AUC (a) en |
|---|---|---|---|---|
| w2v-BERT | 0,905 | 0,978 | 0,956 | 0,948 |
| w2v-BERT + âm khó | 0,912 | 0,958 | 0,910 | 0,953 |

AUC với âm ngẫu nhiên giảm (đúng dự kiến: đầu dồn sức vào vùng đỉnh), còn ở ngưỡng mức tệp:

| bắt ở τ tệp thật | vi (904) | không ứng viên vi (295) | xoa_loi_ky vi (200) | en (594) | không ứng viên en (107) | xoa_loi_ky en (80) |
|---|---|---|---|---|---|---|
| H6 | 0,288 | 0,000 | 0,095 | 0,342 | 0,000 | 0,113 |
| w2v-BERT dày (trước) | 0,093 | 0,041 | 0,020 | 0,052 | 0,009 | 0,025 |
| **w2v-BERT dày + âm khó** | 0,174 | 0,068 | 0,045 | 0,337 | **0,150** | 0,175 |
| hợp (H6, âm khó) | **0,330** | 0,068 | 0,090 | 0,323 | 0,000 | 0,113 |

Một vòng âm khó gấp đôi sức đề cử vi (9 → 17 %) và en (5 → 34 %, ngang H6), nhưng nhóm không ứng viên vi chỉ còn bắt được **6,8 %** — xa mức cần. «Hợp» chia ngân sách cho hai cột nên en mất những gì probe bắt riêng (ước lượng thô: ECDF trên 679 tệp, hoà ở đuôi).

## 2d. Ghép đề cử dày vào cột xoá (WXAD)

`ssl_lon.py gop_day`: cột xoá vi = max(WXA, g(probe dày âm khó)); g = nội suy logit theo phân vị max tệp thật không VSS của FOLD KHÁC, dưới trung vị → 0. en giữ WXA.

| bản | 7a vi | 7b vi | 10x vi | vg vi | v03 vi | 7b vi theo seed |
|---|---|---|---|---|---|---|
| TR3 | 0,8029 | 0,4245 | 0,2988 | 10 | 18 | 0,4167 / 0,4243 / 0,4324 |
| WXA | 0,8033 | 0,4921 | 0,3738 | 10 | 20 | 0,4866 / 0,4896 / 0,5000 |
| WXAD | 0,8033 | 0,4961 | **0,4137** | 10 | 24 | 0,4952 / 0,4889 / 0,5042 |

Đề cử dày thêm +0,004 7b vi nhưng **+0,040 10x vi** (mốc đúng hơn), đổi lại v03 vi +4 so WXA (+6 so TR3).

## 3. Kết luận

**Verdict: backbone lớn CÓ ích — w2v-BERT 2.0 là tín hiệu độc lập mạnh nhất cho mối xoá P4 từng có, nhưng KHÔNG đủ để 7b vi đạt 0,65.**

1. Probe đóng băng w2v-BERT 2.0 trên ứng viên: AUC (a) vi **0,905** (Gustking 300M cùng giao thức 0,768, X1 0,779, H6 0,812); xoa_loi_ky 0,861; fade ≥ 20 ms 0,886. Tương quan với H6 thấp (0,43 tổng, 0,14–0,20 trong mỗi lớp) → độc lập thật. XLS-R 1B xếp thứ hai (0,875); TB hai backbone 0,923. Chưa tới mức q04 (AUC độc lập ≈ 0,94).
2. Chấm lại ứng viên (cổng BRIEF, thước cuối, 3 seed):
   - **W2B** (đặt trước): 7b vi +0,020 (qua sát nút), vg +0, v03 +1, 7a không giảm → **QUA**.
   - **WXA** (chọn sau, xem thiên lệch chọn): 7b vi **0,4245 → 0,4921** (+0,065…+0,070 cả 3 seed), 10x vi 0,299 → 0,374, vg +0, 7a vi +0,0004; nhưng v03 vi 18 → 20.
   - en: W2BE / W2BA 7b en **0,509 → 0,622**, 10x en 0,387 → 0,521 (v03 en +1). Với en dùng w2v-BERT một mình tốt hơn TB 2 backbone (0,6215 vs 0,5715).
3. Đề cử dày cho nhóm không ứng viên (33 % mối vi) **chưa giải được**: ở τ mức tệp, probe dày chỉ bắt 4 % (6,8 % sau 1 vòng âm khó) của nhóm này. AUC với âm ngẫu nhiên (0,956) là thước sai cho đề cử. Ghép dày vào cột (WXAD) chủ yếu lợi 10x vi (+0,04), 7b gần như không, v03 tăng.
4. Đề xuất cho P0 / bước tiếp: nhận cột xoá **WXA cho vi + W2BA cho en** (hoặc W2B nếu muốn bản đặt trước, sạch thiên lệch); P0 quyết «vu oan» trong cổng là vg hay v03. Đòn bẩy còn lại cho nhóm không ứng viên: tinh chỉnh (LoRA) w2v-BERT với âm khó lặp nhiều vòng (agent `ssl_ft` đang làm, dùng chung `tam.pkl` / `tam_hn.pkl`).

## 4. Chỗ yếu / chưa đo

- 1 seed cho đầu probe; mọi biến thể sau W2B / W2BE (W2BA, WXA, WXAD, nén) được chọn SAU khi xem AUC (a) hoặc thước cuối — 7 lượt ghep_thu trên cùng dữ liệu → số tốt nhất có thiên lệch chọn. Bản sạch là W2B (+0,020).
- (a) vi chỉ 531 âm (tệp thật không VSS) → CI AUC rộng (~±0,02).
- Đầu học trên (a) ∪ (b), trong đó (a) dùng ứng viên do chính nền H6 / int8 đề cử; không học trên tệp sửa tay (natvi / naten không có cờ `giu_kin`).
- v03 (tệp thật có bất kỳ dòng 03) tăng +1…+6 tuỳ bản dù vg không đổi: τ kênh xoá tính trên tập thật có VSS, probe đổi cân bằng VSS / không VSS; bão hoà fp16 góp một phần (W2BA 23 → W2BAN 21).
- Chưa đo: điều kiện (vang / nén / ồn), tệp dài, tập sửa tay, Req 11; chưa thử w2v-BERT cho cột ghép (agent `ssl_ghep`); WavLM-Large bỏ vì thẻ HF không ghi giấy phép (repo gốc unilm MIT) và chủ yếu tiếng Anh.
- Âm ngẫu nhiên (b) 5 / tệp thật, 2 / tệp sửa (ít hơn gợi ý 10 / 5) để giữ cache ≤ 60 GB.

## 5. Mô hình — giấy phép, kích thước, tốc độ (2080 Ti, fp16, cả tệp, 1 luồng CPU, gồm đọc NAS + trích đặc trưng)

| backbone | giấy phép | tham số | tệp trọng số | VRAM đỉnh (allocated / reserved) | RTF trích (24 h âm) | RTF chấm dày + đầu |
|---|---|---|---|---|---|---|
| facebook/w2v-bert-2.0 | MIT | 580 M | 2,2 GB safetensors | 1 755 / 1 890 MiB | 0,027 (lần 2: 0,018) | 0,018 |
| facebook/wav2vec2-xls-r-1b | Apache-2.0 | 962 M | 3,6 GB | 2 305 / 2 768 MiB | 0,016 | — |
| Gustking XLS-R 300M (đối chứng) | Apache-2.0 | 315 M | — | 970 / 1 188 MiB | 0,012 | — |
| đầu probe | — | ~0,3 M | 1,2 MB / fold | 939 MiB khi học | 5 fold ≈ 8 phút (đã nạp RAM) | — |

w2v-BERT tốn thêm CPU cho fbank (SeamlessM4TFeatureExtractor, numpy). Cache `experts/P4/cache/n1116_ssl_lon/` 51 GB (f_gust 13, f_w2vbert 13, f_xlsr1b 16, f_w2vbert_c 11 GB).

## 6. Tệp

- Mã: `experts/P4/n1116/ssl_lon/ssl_lon.py` (tam, tam_hn, trich, hoc, day, bao, bao_day, gop_day, selftest), `experts/P4/n1116/ssl_lon/h6w2b.py` (bản sao h6i8.py + `--vi/--them/--en/--enm/--nen`).
- OOF cột xoá: `experts/P4/oof/h6{w2b,w2be,w2ba,w2ban,wxa,wxan,wxad}_<s>.pkl` (cột 0 = h32f3b như h6i8; ghep_thu lấy cột ghép từ h32tr3).
- Thước cuối: `experts/P4/dem/N1116_SSL_{W2B,W2BA,W2BAN,WXA,WXAD}.md`; job `experts/P4/dem/hang/xong/9[1-8]_ssl_*.job`.
- Tái lập W2B: `Q03_CD`/`Q03X1_CD` mặc định trong h6w2b.py; `python experts/P4/n1116/ssl_lon/h6w2b.py --ra h6w2b --vi a2z,x1x,x1g,w2b`; WXA: `--ra h6wxa --them wx --en --enm wx`; W2BA: `--ra h6w2ba --them w2b --en`.
