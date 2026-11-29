# q07_dieukien — «không nhóm điều kiện nào < 60 % mức gốc» (11/11/2026 tối, n1111b)

> Chỉ nghiên cứu + thăm dò CPU (suy luận, không học, không GPU). Không học / chọn trên `p4_dieukien` / `p4_dieukien_kenh` / `m08_dieukien2`: các bộ này chỉ dùng để **đo**, mọi hằng số gộp lấy y nguyên từ `a1.gop` (tệp thật natvi gốc, fold khác).
> Mã + số thô: scratchpad `n1111b/q07_dieukien/` (`q07.py diem|diemz|tong|tongz|tong_zip`, `ungvien.py`, `out/*.md`, `out_*.log`). Job `00_q07_dieukien_{a…m}` (CPU 1 luồng, 0,21–0,22 s / cửa sổ).
> Ngưỡng = `do_dieu_kien.nguong` @ 0,5 %/kênh trên tệp thật natvi / naten gốc fold khác, **riêng cho từng bản** (vft* hoặc A1 đã gộp). × = bắt dưới điều kiện / bắt ở gốc cùng nguồn.

## 0. Kết luận ngắn

1. **Câu hỏi chính: KHÔNG.** Thành viên whisper-small có tinh chỉnh (m01 A1) giữ tín hiệu dưới vang03 / Zalo / gọi **kém hơn** XLS-R FT-4v, đo ở mức ứng viên trên cả 3 nền. Dưới ồn 10 dB (cả MUSAN-60 lẫn ồn mới `on10b`) thì giữ được, nhưng vẫn mất nhiều hơn FT-4v một chút.
   - Lý do khả dĩ: A1 chỉ học trên tệp **gốc sạch** (`a1.ung`: `cfg == "goc"`). Tiền huấn luyện đa điều kiện của whisper không truyền sang dấu mối mà nó học sau tinh chỉnh.
   - **Zipformer-vi (A2) thì CÓ, nhưng chỉ ở kênh app.** Dưới Zalo / gọi, AUC ứng viên **không đổi** (0,879 → 0,880 / 0,879). TPR ở ngưỡng chung giữ 69–83 %, so với vft4v 62–71 % và whisper 16–21 %.
     - Dưới vang03, Zipformer không bền hơn vft4v (AUC −0,085, TPR giữ 33 % so với 38 %; whisper 5 %).
     - Số này là fold 0: 550 tệp nguồn × 4 điều kiện, 1 seed Zipformer.
2. **T4.5 khi gộp Zipformer** (đủ 5 fold, cập nhật 12/11 00:05, §3b), bộ mới m08, gộp 3 nền:
   - zalo vi thay 0,51 → **0,61**, chèn 0,58 → **0,63**;
   - gọi vi thay 0,55 → **0,63**, chèn 0,59 → **0,69**;
   - on10b vi thay 0,61 → **0,70**;
   - vu oan không đổi.
   - Trên bộ cũ `p4_dieukien_kenh` vẫn 0,46–0,60. Mới có 1 seed Zipformer.
3. **Lần đầu đo STACK (phần A1) trên T4.5.** A1 chỉ đổi cột ghép vi. Tỉ lệ × gộp 3 nền:
   - ồn: **+0,03…+0,07** (on10b chèn 0,65 → **0,72**, thay 0,61 → 0,65);
   - Zalo / gọi: +0,01…+0,03, vẫn ở mức **0,42–0,50**;
   - **vang03: −0,04…−0,05** (0,17 → 0,12–0,13), vì A1 nâng gốc mà gần như không bắt thêm được gì dưới vang;
   - vu oan tệp thật trong mọi điều kiện: không đổi (±1).
4. **Danh sách ô hụt sau m08** (3 nền gộp, ồn mới, n gấp đôi): xem §1. **Phần lớn ô hụt là cột XOÁ** (vi + en, dưới ồn / app / aac_24). Ở đó A1 và A2 (Zipformer) không đụng tới, vì cả hai chỉ gộp cột ghép vi.
5. **Đề bài theo «nhóm» là chắc trượt.** Nhóm vang (vang03 / 06 / 10 / chong) gộp ở mức ×0,0–0,2. Trần oracle m07 khi biết điều kiện ≤ ×0,45 ở vang06+, nên dù cách đọc nào thì nhóm vang vẫn < 0,6. **P(đạt toàn bộ đề bài điều kiện) ≈ 0 %** trong khung (một FT XLS-R + thành viên nhỏ, ngưỡng chung, RTF 0,06).
6. **Còn với tới được:**
   - **ô ghép vi dưới ồn 10 dB**: m08 Ý2 + A1 / Zipformer, P ≈ 70–75 %;
   - **ô ghép vi dưới Zalo / gọi**: Zipformer, P ≈ 45–55 % (bộ mới đạt, bộ cũ chưa; 1 seed).
   - Các ô xoá (vi 0,37–0,56, en 0,43–0,54) thì không với tới.
7. **Đề xuất (§4):**
   - **Ý 0:** đo T4.5 đủ 5 fold cho bản STACK có Zipformer. Job `00_q07_dieukien_{i1,i2,j,k,l,m}` đã xếp, nhưng đang nằm sau ~85 job q06.
   - **Ý 1:** «A2 / A1-đk», học lại thành viên khác nền có tăng cường điều kiện, ≈ 0,5–1 GPU-giờ, RTF +0.

## 1. Bảng ô hụt (m08 `N1111_M08_KENH.md`, gộp vft4v + s1 + s2, KTC bootstrap nguồn; vang lấy từ `p4_dieukien` / m07)

| nhóm | ô < 0,6 (× gộp) | ô sát (0,56–0,62) | ghi chú |
|---|---|---|---|
| vang | **mọi ô**: vang03 ghép vi 0,13–0,20 / en 0,28–0,39; xoá 0–0,1; vang06 / 10 / chong ≤ 0,18 | — | trần oracle biết điều kiện: vang03 ghép ×0,66, vang06+ ≤ 0,45 (m07 §1.3–1.4) |
| ồn 10 dB (ồn mới b + c) | vi xoá 0,50; en xoá 0,49; on10 (nguồn mới) vi chèn 0,56, vi xoá 0,46, en xoá 0,48 | **vi thay on10bc 0,59** (on10c 0,56), vi chèn 0,62 | MUSAN-60 «đã học» chỉ lạc quan +0–0,16 ở ô xoá, ô ghép như nhau |
| kênh app (zalo / gọi; VoLTE chờ P0) | zalo vi thay 0,51 / chèn 0,58 / xoá 0,42, en xoá 0,43; gọi vi thay 0,55 / chèn 0,59 / xoá 0,40, en xoá 0,48; VoLTE vi thay 0,56, xoá 0,37, en xoá 0,54 | gọi / zalo vi chèn 0,58–0,59 | bộ `p4_dieukien_kenh` cũ còn thấp hơn (vi ghép 0,40–0,49); khác nguồn là phương sai n = 120 |
| nén ≥ 24 | aac_24 vi xoá 0,56 | aac_32 vi xoá 0,62, aac_24 en xoá 0,61 | ghép đạt hết |

⇒ Ngoài vang có **14 ô xoá** (vi + en) và **8 ô ghép vi** (zalo 2, gọi 2, VoLTE 1, ồn 3) dưới 0,6. Ô ghép vi đều nằm ở kênh app và ồn 10 dB.

## 2. Thăm dò A — mức ứng viên: thành viên tinh chỉnh khác nền có giữ tín hiệu không? (`ungvien.py`, OOF theo `person_fold`)

**Cách đo:**
- Ứng viên = đỉnh cột 0 (> 2e-4) của nền, tệp vi.
- Nhãn: cách mốc ghép ≤ 100 ms.
- Gốc = ứng viên OOF của **cùng các tệp nguồn** trong `ung.pkl` của m01.
- Cột «dk» = cùng nguồn sau điều kiện; điểm whisper chạy lại trên CPU bằng `m_f<fold>.pt`, đúng fold của người nói.
- z trung vị dương = (trung vị dương − trung vị âm tệp thật gốc) / (p99 − trung vị) âm tệp thật gốc.
  - Đây là «mức còn lại» trên **thước của tệp gốc**, tức đúng thứ ngưỡng chung nhìn thấy.
- «gộp» = logit nền + 0,5·sc·(whisper − mn), hằng số y như `a1.gop`.

Nền vft4v, cột «s1 / s2» ghi khoảng của 2 nền kia (cùng mô hình A1 s0):

| dk | n dương gốc / dk | AUC vft4v gốc → dk | AUC **whisper A1** gốc → dk | z dương vft4v | z dương **whisper** | TPR @ p99 âm tệp thật gốc: vft → gộp (gốc 0,49 → 0,50) |
|---|---|---|---|---|---|---|
| vang03 | 514 / 315 | 0,917 → 0,815 (−0,10) | 0,874 → **0,686 (−0,19)** | 0,93 → 0,40 | 0,79 → **0,02** | 0,14 → **0,09** (s1 / s2: 0,14 → 0,08; 0,18 → 0,12) |
| vang06 | 514 / 243 | 0,915 → 0,726 | 0,873 → 0,639 | 0,93 → 0,16 | 0,79 → −0,04 | 0,03 → 0,02 |
| on10 (MUSAN-60) | 521 / 350 | 0,912 → 0,888 (−0,02) | 0,872 → 0,853 (−0,02) | 0,93 → 0,89 | 0,78 → 0,66 | 0,44 → 0,44 |
| **on10b** (ồn mới) | 1 039 / 710 | 0,918 → 0,891 (−0,03) | 0,872 → 0,854 (−0,02) | 0,95 → 0,96 | 0,79 → 0,63 | 0,46 → 0,48 (s1 0,41 → 0,44; s2 0,52 → 0,53) |
| zalo | 517 / 351 | 0,913 → 0,835 (−0,08) | 0,871 → **0,775 (−0,10)** | 0,93 → 0,65 | 0,78 → **0,31** | 0,30 → 0,29 |
| gọi ghi lại | 518 / 346 | 0,912 → 0,862 (−0,05) | 0,871 → **0,774 (−0,10)** | 0,93 → 0,80 | 0,78 → **0,44** | 0,38 → 0,36 |

Đọc:
- **Vang:** whisper A1 sập cả thứ hạng lẫn mức (z dương 0,79 → 0,02, tức bằng mức âm). Gộp kéo TPR ở ngưỡng chung **xuống** (0,14 → 0,09).
  - FT-4v (học vang 70 % mẫu) còn giữ một nửa mức.
  - Đúng với m07 V4 (whisper đóng băng: AUC 0,682 → 0,610) và k01: tiền huấn luyện đa điều kiện của whisper **không** mang dấu mối qua vang.
- **Kênh NS + AGC:** whisper mất mức nhiều gấp ~2 lần FT-4v (z 0,78 → 0,31 so với 0,93 → 0,65).
  - FT-4v đã học 46 % mẫu qua 4 cấu hình app (k04 §1), A1 thì chưa thấy mẫu nào.
  - Đây là bằng chứng gián tiếp rằng **tăng cường có ích về MỨC**, nhưng ở FT-4v cũng chỉ giữ được 0,65.
- **Ồn:** whisper giữ thứ hạng (−0,02) và phần lớn mức. Đây là ô duy nhất mà «whisper vốn bền ồn» thể hiện ra.
  - Khớp tài liệu: nền Whisper-Large-v3 bền với ồn nền ([XMAD-Bench, arXiv 2506.00462](https://arxiv.org/pdf/2506.00462), 2025).
  - Bài gốc dùng whisper cho deepfake ([Kawa+ Interspeech 2023, arXiv 2306.01428](https://arxiv.org/abs/2306.01428)) **không** thử vang / codec.
- **AUC sau gộp** dưới điều kiện tăng +0,015…+0,02 so với vft (zalo 0,835 → 0,856, vang03 0,815 → 0,829). Nhưng ở **ngưỡng chung** thì TPR không tăng.
  - Lý do: phần lãi nằm ở vùng giữa, không phải ở đuôi trên. Vu oan tệp thật lại do đuôi gốc quyết định.

### 2b. Zipformer-vi (A2) cùng cách đo (`q07.py tongz`, fold 0, 1 seed, ứng viên trên đỉnh vft4v)

| dk | n dương gốc / dk | AUC gốc → dk: vft4v · whisper · **Zipformer** | TPR @ p99 âm tệp thật gốc, gốc → dk: vft4v · whisper · **Zipformer** | AUC gộp vft + zip, gốc → dk |
|---|---|---|---|---|
| vang03 | 323 / 189 | 0,909 → 0,811 · 0,880 → 0,687 · **0,885 → 0,800** | 0,53 → 0,20 · 0,19 → 0,01 · 0,43 → 0,14 | 0,930 → 0,861 |
| on10 | 327 / 217 | 0,903 → 0,880 · 0,875 → 0,855 · **0,879 → 0,869** | 0,52 → 0,49 · 0,19 → 0,15 · 0,43 → 0,37 | 0,923 → 0,914 |
| zalo | 325 / 218 | 0,905 → 0,825 · 0,875 → 0,764 · **0,879 → 0,880** | 0,53 → 0,33 · 0,19 → 0,03 · **0,42 → 0,29** | 0,924 → 0,882 |
| gọi ghi lại | 326 / 215 | 0,904 → 0,857 · 0,872 → 0,774 · **0,879 → 0,879** | 0,52 → 0,37 · 0,18 → 0,04 · **0,42 → 0,35** | 0,923 → 0,905 |

Đọc:
- **Kênh NS + AGC:** Zipformer giữ nguyên thứ hạng (ΔAUC 0,000) và 69–83 % TPR. Đây là thành viên đầu tiên mà kênh app **không** phá thứ hạng (so với m08 D3).
- **Cơ chế (suy đoán, chưa đo):**
  - VietASR học SSL trên 70 k giờ tiếng Việt, nhiều nguồn YouTube / điện thoại, nên đã thấy NS / AGC / codec ngoài đời.
  - Đầu vào fbank kaldi, khung ra 40 ms: dựa ít hơn vào chi tiết sàn nền mịn, tức đúng thứ NS xoá (m08 D1).
  - whisper thì log-mel bị kẹp «max − 8» và tinh chỉnh khung 20 ms, bám sàn nền như XLS-R.
- **Vang:** Zipformer không bền hơn (TPR giữ 33 % so với vft 38 %). Vang vẫn là giới hạn chung.

## 3. Thăm dò B — T4.5 với A1 gộp (cách chấm `do_dieu_kien`, ngưỡng riêng từng bản; `out/tong.md`)

Ghép vi, «bắt dk / bắt gốc ×» với nền → nền + A1 (s0), gộp 3 nền:

| dk (bộ, n / thao tác / nền) | vi thay: nền → +A1 | vi chèn: nền → +A1 | vi xoá | vu oan tệp thật dk (3 nền) |
|---|---|---|---|---|
| vang03 (`p4_dieukien`, 120) | 30/181 = **0,17 → 0,12** (24/207) | 35/203 = **0,17 → 0,13** (30/226) | không đổi (0,0–0,1) | 0 → 0 |
| vang06 | 0,03 → 0,02 | 0,05 → 0,04 | 0 | 0 → 0 |
| on10 MUSAN-60 (`p4_dieukien`, 120) | 0,63 → **0,69** | 0,67 → 0,68 | không đổi | 11 → 11 |
| on10b ồn mới (`m08_dieukien2`, 240) | 0,61 → **0,65** (242/394 → 281/434) | 0,65 → **0,72** (265/411 → 323/452) | không đổi (0,51) | 12 → 13 |
| zalo (`p4_dieukien_kenh`, 120) | 0,41 → 0,42 | 0,42 → 0,43 | không đổi | 9 → 9 |
| gọi ghi lại | 0,46 → 0,49 | 0,48 → 0,50 | không đổi | 9 → 9 |

- Theo từng nền: on10b thay 0,61 / 0,65 / 0,59 → 0,66 / 0,63 / 0,65; chèn 0,65 / 0,66 / 0,62 → 0,73 / 0,70 / 0,71.
  - Tức 3/3 nền chèn tăng, 2/3 nền thay tăng.
  - n nhỏ: 1 tệp ≈ 0,7 điểm ×; lãi chèn +0,07 ≈ 2 SE gộp.
- Gốc ghép vi tăng +8…+14 tệp / nền (giống lãi 7a vi của A1). Vì × lấy gốc làm mẫu số, **A1 hạ × ở mọi điều kiện mà whisper chết** (vang).
- **Seed thứ hai của A1** (`m_s1`, mức ứng viên, nền vft4v) lặp y hệt:
  - vang03: AUC 0,865 → 0,704, z 0,78 → 0,02;
  - zalo: z 0,76 → 0,33; gọi: z 0,76 → 0,45; on10: z 0,78 → 0,63.
  - T4.5 của s1 sẽ do job `m` tính (`out_m_tong.log`).

### 3b. T4.5 khi gộp Zipformer — ĐỦ 5 fold (`q07.py tong_zip`, job `00_q07_dieukien_m` 12/11 00:05; `a2z.gop` y nguyên; ngưỡng riêng từng bản)

Gộp 3 nền, «nền → +zip / → +zip + whisper (zipwh)»:

| dk | vi thay | vi chèn | vu oan tệp thật dk (3 nền): nền → zip / zipwh |
|---|---|---|---|
| **zalo, bộ mới m08** (n 120 / thao tác) | 0,51 → **0,61** / 0,58 | 0,58 → **0,63** / 0,61 | 6 → 5 / 5 |
| **gọi, bộ mới m08** | 0,55 → **0,63** / 0,60 | 0,59 → **0,69** / 0,70 | 5 → 6 / 5 |
| zalo, bộ cũ `p4_dieukien_kenh` | 0,40 → 0,46 / 0,46 | 0,42 → 0,49 / 0,51 | 9 → 11 / 9 |
| gọi, bộ cũ | 0,45 → 0,52 / 0,55 | 0,48 → **0,60** / 0,62 | 15 → 15 / 15 |
| on10b (ồn mới) | 0,61 → **0,70** / 0,71 | 0,65 → **0,73** / 0,75 | 12 → 12 / 14 |
| on10 MUSAN-60 | 0,63 → 0,68 / 0,70 | 0,67 → 0,70 / 0,72 | 11 → 12 / 11 |
| vang03 | 0,17 → 0,18 / 0,14 | 0,17 → 0,23 / 0,19 | 0 → 0 |

Theo từng nền, bản zip trên bộ m08:
- zalo thay 0,66 / 0,62 / 0,55; chèn 0,62 / 0,61 / 0,64;
- gọi thay 0,67 / 0,61 / 0,60; chèn 0,68 / 0,69 / 0,68.

Đọc:
- Trên bộ **mới** của m08, gộp Zipformer đưa **cả 4 ô ghép vi của app lên ≥ 0,6** ở mức gộp 3 nền. Có 1/12 ô theo nền (zalo thay, vft4vs2: 0,55) còn hụt.
  - Bộ **cũ** (khác nguồn) vẫn 0,46–0,62. Chênh giữa hai bộ (≈ 0,1) lớn ngang lãi (≈ 0,1), nên kết luận «đạt» còn phụ thuộc mẫu nguồn. KTC bootstrap nguồn chưa tính cho bản zip.
- `zipwh` (thêm whisper) không hơn `zip` ở kênh app, vì whisper kéo mức xuống (§2). Riêng dưới ồn thì `zipwh` ≥ `zip`.
- vang03: Zipformer không cứu (0,17 → 0,18–0,23).
- Chỉ có 1 seed Zipformer. `40_m01_a2z_s1` đang học seed 2.

## 4. Ý tưởng (xếp hạng)

### Ý 0 — Đo T4.5 đủ cho bản nộp có Zipformer: STACK + A2Z (`zipwh`) (làm ngay; 0 GPU)
- **Cơ chế:** §2b / §3b. Zipformer là thành viên đầu tiên giữ thứ hạng dưới NS + AGC. Bản `zipwh` đang được m01 chấm 7a (`N1111_M01_A2Z.md`: 7a vi 0,757–0,804).
  - Nếu Long nhận A2Z vì 7a thì kết quả T4.5 đi kèm không tốn thêm gì.
- **Việc:** job `00_q07_dieukien_{i1, i2, j, k, l}` (CPU suy luận, ≈ 70 phút tổng) + `m` (gộp, có `# DEP`). Kết quả ở `out/tong_zip.md` + `out_m_tong.log`.
  - Thêm 1 dòng cho seed Zipformer 2 khi `40_m01_a2z_s1` xong: `q07.py diemz` với `Z.CD` trỏ cache s1.
- **Ước lượng:**
  - zalo / gọi vi ghép (bộ m08): 0,51–0,59 → 0,58–0,70; **P(cả 4 ô ≥ 0,6) ≈ 30–40 %**;
  - on10bc vi thay: 0,59 → 0,65–0,72; P ≈ 75 %;
  - vang03: không đổi; xoá: không đổi.
- **Cổng đặt trước (chỉ đo, không chọn λ / ngưỡng trên bộ điều kiện):**
  - λ = 0,5 / thành viên và ngưỡng 0,5 % tệp thật gốc **giữ nguyên** như `a2z.gop`;
  - báo × ghép vi zalo / gọi / VoLTE / on10bc gộp 3 nền kèm KTC bootstrap nguồn, với ≥ 2 seed Zipformer;
  - vu oan tệp thật dk không tăng > 2 / 360;
  - «đạt» = × ≥ 0,60 ở cả 2 seed Zipformer.

### Ý 1 — «A1-đk / A2-đk»: học lại thành viên khác nền với tăng cường điều kiện (đáng thử sau Ý 0; rẻ)
- **Cơ chế:** §2 cho thấy whisper mất **mức** dưới NS / AGC (z 0,31) nhiều gấp đôi FT-4v. FT-4v khác A1 chủ yếu ở chỗ đã học 46 % mẫu kênh app và 70 % mẫu vang.
  - Học A1 trên cửa sổ ứng viên đã qua: ồn `on/train` của m08 (MS-SNSD / DEMAND, không giao `on/test`); chuỗi NS 2 + AGC + codec (`channels.CONFIGS`, như FT-4v đã dùng); RIR `rir_bank_day`.
  - Mục tiêu: whisper giữ z ≈ mức FT-4v. Khi đó gộp muộn không còn kéo xuống ở vang, và cộng được ở kênh.
- **Khác các hướng đã đóng:**
  - k04 (chưng cất kênh trên FT-4v) và FT-4 / FT-4v (CE trên kênh): làm trên nền XLS-R. Ở đây là thành viên **khác nền** đã chứng minh lãi gốc (+0,045 7a vi).
  - Chỉ đổi dữ liệu học của A1, không đổi kiến trúc, gộp hay ngưỡng.
  - k02 K1 (FT-4v trên RIR họ bộ chấm) đã đóng: ý này **không** dùng `rir_k02`, để tránh học vẹt bộ chấm.
- **Cách làm:**
  - Chép `a1.py`; thêm bước `ung_dk`: mỗi ứng viên nat gốc thêm 1 bản điều kiện ngẫu nhiên. Nhãn giữ nguyên, vì điều kiện không dời mốc.
  - mel cache ×2 (CPU ≈ 3 phút, 1 GB).
  - Học như A1 (3 epoch, lr 2e-5); 5 fold × 2 seed ≈ 2,5 phút / fold ⇒ **≈ 0,4–0,5 GPU-giờ**. RTF không đổi (+0,02).
- **Ước lượng có căn cứ:**
  - Trần lạc quan: whisper dưới điều kiện giữ được như FT-4v. Khi đó TPR gộp ≈ TPR vft + phần lãi gốc tương đối: zalo 0,30 → ≈ 0,33, gọi 0,38 → ≈ 0,41, tức × +0,03…+0,06.
  - ⇒ zalo / gọi vi ghép ≈ 0,46–0,55: **không tới 0,6** (P ≈ 5 %).
  - vang03 về lại mức nền (×0,17, xoá phần −0,05). P(≥ 0,6) < 1 %.
  - Ồn: on10bc vi thay hiện 0,59 vft; A1 hiện tại đã cho +0,03…+0,05; A1-đk có thể thêm +0,0…+0,03. **P(ô ghép vi dưới ồn ≥ 0,6 ở ≥ 2/3 seed) ≈ 60–70 %**, so với ≈ 50 % với A1 hiện tại.
  - **P(thêm ≥ 1 ô qua 0,6 so với STACK) ≈ 15 %.**
- **Cổng đặt trước:**
  - *Cổng 0 (fold 0, CPU chấm lại như q07 `diem`):* trên **bộ dev riêng** sinh từ natvi fold 0 với ồn `on/dev` + NS 2 + AGC + RIR `rir_bank_day` (không dùng `p4_dieukien` / `m08_dieukien2` để chọn).
    - z dương whisper dưới NS ≥ 0,55 (A1 hiện tại 0,31 trên thước tương tự);
    - AUC ứng viên gốc ≥ A1 − 0,01;
    - cổng A-0 của m01 vẫn đạt.
  - *Cổng B (5 fold × 2 seed, so đúng seed nền):*
    - 7a vi (b) @ 0,2 / 0,5 / 1 % không dưới STACK − 0,01, vu oan (b) ≤ +1;
    - T4.5 chỉ ĐO (không chọn) trên `m08_dieukien2` + `p4_dieukien(_kenh)`: báo × ghép vi on10bc, zalo, gọi, vang03 kèm KTC.
- **Bản Zipformer (A2-đk):** Zipformer đã giữ thứ hạng dưới NS, nên phần còn thiếu ở nó là **mức** (TPR giữ 69–83 %).
  - Tăng cường kênh app có thể đẩy mức lên, như FT-4v đã làm được (z 0,65 so với whisper 0,31).
  - Chi phí: học Zipformer 17 phút / fold ⇒ 5 fold × 2 seed ≈ 3 GPU-giờ.
  - P(zalo / gọi vi ghép ≥ 0,6 | Ý 0 chưa đạt) ≈ 20 %. **Chỉ làm khi Ý 0 cho 0,52–0,59**, tức «sát mà hụt».
- **Rủi ro:** tăng cường làm mờ dấu gốc (đuôi độc lập với vft4v giảm, corr > 0,65), làm mất chính lãi 7a vi. Cổng A-0 corr phải đo lại.

### Ý 2 — Mở A1 / Zipformer cho cột XOÁ dưới điều kiện (thấp ở đây; thuộc q03)
- 14 / 22 ô hụt không phải vang là ô xoá. `ung.pkl` của m01 đã có nhãn `yx` (cách mốc xoá ≤ 100 ms).
- Nhưng 7b gốc chỉ 0,33 (vi). Trần m10: không tới 0,65 kể cả nới ngân sách ×10. Mẫu số × rất nhỏ: 32–44 lượt bắt vi xoá / nền, nên KTC ±0,15–0,25.
- Kể cả có cột xoá khác nền, × xoá dưới ồn / NS phụ thuộc vào cùng cơ chế sàn nền (m08 D1). P(mọi ô xoá ≥ 0,6) < 3 %.
- Chuyển cho q03; không đề xuất riêng.

### Ý 3 — m08 Ý2 (FT-4v với ngân hàng ồn rộng; job `10_m08_kenh_e_y2_cong` đang chờ) + A1: phối hợp, không thêm việc
- §3 cho thấy A1 cộng **thêm** vào nền dưới ồn (+0,03…+0,07), không chồng lấn. Nên khi đo Ý2 của m08 phải đo **cả** «Ý2 + A1».
  - Đề nghị: job chấm Ý2 thêm bước `q07.py diem` + `tong` trên `m08_dieukien2` on10b / c, ≈ 20 phút CPU / nền.
- Ước lượng gộp: vi ghép on10bc 0,59 → 0,65–0,70. P(mọi ô ghép dưới ồn ≥ 0,6, 2 seed) ≈ 70 %. Ô xoá dưới ồn không đổi.

## 5. Ô chắc ngoài tầm (đưa P0 như giới hạn, kèm số)

| ô | hiện tại (× gộp 3 nền) | trần đo được | căn cứ |
|---|---|---|---|
| vang06 / vang10 / chong (mọi thao tác, vi + en) | 0,00–0,18 | ≤ 0,45 kể cả biết điều kiện, ngưỡng in-sample | m07 §1.3; C50 1–5 dB, DRR −13…−16 dB |
| vang03 xoá (vi, en) | 0,0–0,1 | ≤ 0,48 oracle | m07 §1.3 |
| vang03 ghép vi / en | 0,17 / 0,28–0,39 | 0,66 / 0,66 chỉ khi định tuyến oracle; định tuyến thật r = 0,25 ⇒ ~0,3 / 0,46 | m07 K3b 0/3 seed |
| ~~zalo / gọi vi ghép~~ (gỡ khỏi danh sách: Zipformer +0,07…+0,12, §3b) | 0,41–0,50 (bộ cũ), 0,51–0,59 (bộ mới) | chờ Ý 0 | — |
| mọi ô **xoá** dưới app / ồn 10 dB (vi 0,37–0,53, en 0,43–0,54) | | 7b gốc chỉ 0,33 / 0,43; NS / ồn xoá sàn nền mà dấu xoá dựa vào | m08 D1, m10 |

⇒ Với P0: «không nhóm nào < ×0,6» **không đạt được** trong khung, do nhóm vang (giới hạn vật lý) và mọi ô xoá dưới app / ồn. Phần còn với tới là các ô **ghép vi**: dưới ồn 10 dB (STACK + m08 Ý2) và dưới Zalo / gọi (Zipformer, Ý 0).

## 6. Tóm tắt tỉ lệ × ước lượng cho bản nộp «STACK + Zipformer A2Z + m08 Ý2 (nếu qua)»

| nhóm | ghép vi | ghép en | xoá vi | xoá en |
|---|---|---|---|---|
| ồn 10 dB | 0,62–0,72 (P ≥ 0,6 ≈ 70 %) | 0,70–0,80 ✅ | 0,45–0,55 ✗ | 0,45–0,55 ✗ |
| nén ≥ 24 | 0,74–0,92 ✅ | ✅ | aac_24 0,56 (P ≈ 30 %) | 0,61–0,77 sát |
| app (zalo / gọi) | 0,61–0,69 bộ mới, 0,46–0,60 bộ cũ (P ≈ 45–55 %) | 0,66–0,72 ✅ | 0,40–0,45 ✗ | 0,43–0,48 ✗ |
| vang03 | 0,12–0,2 ✗ | 0,3–0,46 ✗ | ≈ 0 ✗ | ≈ 0,1 ✗ |
| vang06+ / chong | ≤ 0,1 ✗ | ≤ 0,2 ✗ | 0 ✗ | 0 ✗ |

(en / xoá không đổi vì A1 / A2 chỉ gộp cột ghép vi; số en lấy từ m08. VoLTE chờ P0 phán bitrate.)

## 7. Chi phí
- **Thăm dò này:** CPU ≈ 2,5 giờ-lõi (9 job `00_` đã chạy, 0,21–0,22 s / cửa sổ cho cả whisper lẫn Zipformer), 0 GPU.
- **Ý 0:** thêm ≈ 70 phút CPU (job i1 / i2 / j / k / l / m đã xếp).
- **Ý 1:** A1-đk ≈ 0,5 GPU-giờ; A2-đk ≈ 3 GPU-giờ; RTF +0 (thay thành viên).
- **Ý 3:** 20 phút CPU / nền, ghép vào job chấm Ý2 của m08.


## 8. PHA CHẠY Ý 1 (12/11 00:10, theo yêu cầu Long: xếp toàn bộ job GPU lên cuda0)

**Mã** `experts/P4/n1111/q07_dieukien/` (tệp mới):
- `aug.py`: các bước `sinh` / `tach` / `gop` / `cham_dk` / `t45` / `selftest`.
- `run_smoke.sh`, `run_hoc.sh`, `run_cham.sh`.
- Gọi lại `a1.hoc` / `a2z.hoc` **không sửa**, qua `M01_CD` / `M01Z_CD` trỏ vào bảng ứng viên nhân đôi.

**Bảng nhân đôi:**
- Hàng 0..N−1 là cache m01 nguyên bản.
- Hàng N..2N−1 là cùng ứng viên trên **một bản điều kiện / tệp**, chọn theo RNG crc32(id) ^ 7:
  - 50 % bản kênh app k04 có sẵn: NS 1 / 3 + AGC + AAC / opus / AMR-WB + mất gói, không có NS 2 của bộ chấm;
  - còn lại là ồn m08 `on/train` (MS-SNSD / DEMAND), SNR 5–20 dB.
- Không học / chọn trên bộ chấm. Học 2 epoch, tag `q07`.

**Job** (hàng đợi `hang_doi_1111k.sh`, chỉ GPU 0):

| job | việc | GPU MiB | ETA |
|---|---|---|---|
| `00_q07_dieukien_aug_smoke` | ✅ XANH 00:05 | 3 100 | 8 |
| `00_q07_dieukien_aug_kiem` / `kiem2` | kiểm mã gop + t45 (✅ 02:43; bản đầu lỗi vì dự đoán smoke toàn NaN). Các tệp `q07_*` và `t45.md` hiện có là bản kiểm, sẽ bị job 30_ ghi đè | 0 | 12 |
| `10_q07_dieukien_aug_sinh` | bảng nhân đôi + mel + fbank (≈ 2,7 GB) | 0 | 25 |
| `50_q07_dieukien_aug_a1_f0…4` | A1 whisper | 2 500 | 10 / fold |
| `50_q07_dieukien_aug_zip_f0…4` | A2 Zipformer | 3 100 | 30 / fold |
| `30_q07_dieukien_aug_cham` (DEP 10 fold) | tach → gop (`q07_{a1aug,zipaug,zipwhaug}_<nền>`) → `ghep_thu` @ 0,5 % 3 nền, so đúng seed với `m01_nen_vi` / `m01_a2z_zipwh` → `cham_dk` (GPU) + T4.5 trên 8 ô → cổng → `experts/P4/dem/N1111_Q07_AUG.md` + CONTEXT | 3 000 | 150 |

**Cổng đặt trước** (thêm vào §4 Ý 1), cho từng cặp «a1aug so a1» và «zipwhaug so zipwh»:
- 7a vi TB ≥ gốc − 0,01; không seed nào < gốc − 0,02; vu oan (b) ≤ gốc + 1.
- **Và** T4.5 ghép vi TB (thay + chèn, gộp 3 nền) trên on10b / on10c / zalo / gọi của `m08_dieukien2` ≥ gốc + 0,03; vang03 không tụt > 0,02.
- T4.5 chỉ đo, không chỉnh λ / ngưỡng.

**ETA (12/11 02:45, hàng đợi đông):** sinh ≈ 03:30 → 10 fold GPU ≈ 06:00 → chấm + T4.5 ≈ 08:30–09:00.
