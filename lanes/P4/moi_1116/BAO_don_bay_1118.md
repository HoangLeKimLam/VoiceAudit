# BAO don_bay_1118 — đòn bẩy 1 (đầu phân loại ghép ↔ xoá tại mối) + đòn bẩy 2 (đuôi tệp thật en ở cột xoá)

Agent `don_bay_1118`, 18/11. Ứng viên so sánh: **FBGME3_FTBE3** (gt `p4_ge_fbgme3f3_<s>_ns005`). Mã `experts/P4/n1116/don_bay_1118/`; cache `experts/P4/cache/n1118_don_bay/` (< 50 MB). OOF mới `experts/P4/oof/db{D,H,A}_<s>.pkl`.

## Trạng thái (cập nhật 18/11)

- 2a kiểm nhãn: **xong** — không có dấu hiệu nhãn sai trong metadata ⇒ không ghi đề xuất P0.
- 2b: **LoRA âm cứng không có gì mới để học** (đỉnh ngoại lai đã là âm cứng trong bảng học FTBE) ⇒ chỉ làm bản rẻ: dạng A của đầu nhỏ.
- **Sàng lọc 1 seed (vft4v): cả 3 dạng D / H / A TRƯỢT cổng đặt trước** (`experts/P4/dem/N1118_DB_SANG.md`). Theo luật trong job, `9q_02` và `9q_03` tự dừng vì không dạng nào qua; không có số 3 seed hay bộ thực tế cho cổng.
- D: 7b en +0,034 (0,613 → 0,647), 7a en +0,014, 11g vi / en +0,010 / +0,006 — nhưng **10g en −0,008** (cổng −0,005) và 7b vi −0,009.
- Chẩn đoán (không phải ứng viên): `9q_04` phân rã D theo cột, `9q_05` giải phẫu chuyển nhóm. **D chỉ cột 1 (= D1) trên vft4v qua mọi vế** (7b en +0,0335, 10g en +0,002, vg / v03 +0). Toàn bộ phần lỗ đến từ việc hạ cột 0.
- D1 sinh SAU khi xem số ⇒ chỉ được nhận nếu qua cổng trên 2 seed CHƯA XEM: `9q_06` (đang chờ hàng) → `9q_07` bộ thực tế.

## Cổng (đặt TRƯỚC khi xem số; so FBGME3_FTBE3, cùng seed nền)

Natvi (thước cuối `tc.py --thuoc cuoi`, A2X @ 0,5 %/kênh, vi = (b) không VSS):
- 7b en TB ≥ +0,02 **hoặc** 7b vi TB ≥ +0,02;
- 7a vi / en TB không giảm > 0,005; 10g, 11g vi / en TB không giảm > 0,005;
- vg ≤ +1, v03 ≤ +1 mỗi ngôn ngữ (tổng theo seed);
- không seed nào giảm 7b (vi hoặc en) > 0,01.

Bộ thực tế (`bao_kv.py`, τ vi bỏ VSS; bản nền harness = `FBGE_FTBE` của `vong_1118/v18.py`, seed vft4v, không MEPD):
- không ô nào tụt > 2 điểm % **và** > 1 tệp (với ô vu oan: tăng);
- vu oan trên tệp thật ngoài + tệp dài (vi + en) tăng ≤ 1 tệp.

Sàng lọc 1 seed (vft4v) dùng đúng cổng natvi trên 1 seed. Dạng nào qua thì chạy 3 seed thật (đầu nhỏ học lại trên OOF của từng seed). Dạng nào qua 3 seed thì chạy bộ thực tế.

## 2a — kiểm nguồn / nhãn 5 (+1) tệp thật en ngoại lai (chỉ METADATA, không nghe)

Nguồn: `data_labels/v6/naten/manifest.json`, `data/natural_v6/hosts_en/hosts.jsonl` (gồm word timing của ASR và câu tham chiếu của bộ gốc), OOF cột 1 của `h6ftbe3_<s>`.

| tệp | nguồn (host) | fold | dài tệp = dài host | đỉnh cột 1 (3 seed) | ở thời điểm đỉnh (word timing ASR vs câu tham chiếu) | cảnh báo k1 |
|---|---|---|---|---|---|---|
| `_0538` | VoxPopuli test, `voxp:96920`, phiên 2013-09-10 | 3 | 11,78 = 11,778 | 0,70 s · 1,0 / 0,9995 / 0,999 | ASR «first **lot** welsh **as**», tham chiếu «first **language** welsh **has**»: đỉnh rơi đúng đầu từ bị nhận sai (0,701 s) | không đo được ồn |
| `_0268` | VoxPopuli test, `voxp:4532` | 2 | 13,91 = 13,912 | 2,78–2,82 s · 0,9985–0,9995 | khoảng lặng 0,54 s giữa «the» (hết 2,32) và «statement» (bắt đầu 2,86); tham chiếu khác ASR quanh đó | SNR 10–15 dB |
| `_0423` | EdACC test, `EDACC-C52-A` | 3 | 4,93 = 4,93 | 1,56 s · 0,998–0,9995 | giữa từ «mitliks» (tham chiếu NETFLIX), giọng Jamaica, k1: 2 giọng | SNR 6,3 dB |
| `_0156` | EdACC test, `EDACC-C64-B` | 3 | 12,28 = 12,28 | 4,24 s · 0,994–0,999 | sau «donich» (tham chiếu «INDONES UH OH»): **từ bị bỏ dở rồi nói lại** | mất tín hiệu 8,55–8,82 s (không trùng đỉnh) |
| `_0145` | EdACC test, `EDACC-C64-B` (cùng người, host liền kề `00654`) | 3 | 11,71 = 11,71 | 6,80–6,86 s · 0,93–0,9995 | giữa «like» (hết 6,77) và «underneath» (6,93) | SNR 5,3 dB |
| `_0139` | VoxPopuli test, `voxp:28240` | 3 | 8,38 = 8,379 | 2,82 s · 0,9995 / 0,49 / 0 | giữa «is» (hết 2,77) và «to» (3,07) | — |

Kết luận 2a:
- **Không có dấu hiệu nhãn sai.** Mọi tệp đều là đoạn host nguyên vẹn của bộ test công khai: độ dài tệp bằng độ dài host đến 0,01 s; `edits = []`, `level2 = []`; orig_text = expected_text; không có cờ «đã ghép / cắt sẵn» nào trong manifest hay hosts.
- Đỉnh rơi vào **chỗ nói vấp tự nhiên**: từ bị bỏ dở rồi nói lại (`_0156`), từ bị nhận sai hoặc nói ngọng (`_0538`, `_0423`), ngắt giữa câu (`_0268`, `_0145`). Trong lời nói hội thoại (EdACC) và lời nói trước nghị viện (VoxPopuli), đây là «mối nối tự nhiên», trông giống mối xoá. Đó là âm cứng thật, không phải tệp bị biên tập.
- 4 / 6 tệp nằm ở fold 3 (`_0145` và `_0156` cùng người) ⇒ τ của mọi fold ≠ 3 đều bị chúng đẩy lên.
- Không ghi `lanes/DE_XUAT/…_P4_nhan_naten_ngoai_lai.md`, vì không có căn cứ nghi nhãn sai. Nếu P0 muốn chắc chắn, chỉ còn cách nghe 6 tệp này tại thời điểm trong bảng; lane này không được nghe.

## 2b — âm cứng đúng fold cho cột xoá en

- **Phát hiện:** bảng học của FTBE (`cache/n1116_ssl_lon/tam_hn.pkl`, nhóm a / c, y = 0) **đã chứa đúng các đỉnh này làm âm cứng**: `_0538` @0,71 / 0,77, `_0268` @2,79 / 2,81 / 2,83, `_0423` @1,57 / 1,61, `_0156` @4,25, `_0145` @6,81 / 6,85 / 6,87.
- Rộng hơn: top-10 / 30 / 100 tệp thật en theo max cột 1 đều có đỉnh cao nhất nằm trong `tam_hn` (±0,1 s): **10 / 10, 30 / 30, 100 / 100**.
- FTBE học 5 fold theo người trên bảng này ⇒ «học lại đầu xoá en với âm cứng từ tệp thật fold khác» **chính là FTBE**. Số OOF hiện tại đã là kết quả sau âm cứng: các đỉnh này vẫn lên 0,99–1,0 khi tệp nằm ngoài fold học.
- ⇒ **không chạy GPU cho 2b**: lặp lại FTBE sẽ không cho thông tin mới.
- Bản rẻ: **dạng A** của đầu nhỏ (dưới). Lớp «khác» gồm mọi đỉnh trên tệp thật goc (bỏ VSS) và mọi đỉnh cách mọi mốc > 1 s; học OOF đúng fold. Mỗi đỉnh cột 1 nhân với min(1, 2r), r = P(xoá) / (P(xoá) + P(khác)).

## Đòn bẩy 1 — đầu nhỏ tại đỉnh (`db.py`)

Thiết kế (khai trước, không quét):
- **Đỉnh:** mọi đỉnh cột 0 (`fbgme3_<s>`) và cột 1 (`h6ftbe3_<s>`), cao ≥ 0,02, cách ≥ 0,3 s, trên tệp natvi / naten goc; bỏ tệp thật VSS.
- **Nhãn:**
  - mốc ghép hoặc mối xoá gần nhất cách ≤ 0,5 s → loại tương ứng (ghép / xoá);
  - tệp thật, hoặc cách mọi mốc > 1 s → «khác»;
  - 0,5–1 s → bỏ.
- **Đặc trưng** (22 + cột nguồn):
  - z và điểm thô của 2 cột ứng viên, max ±0,5 s;
  - 2 cột TR3 (`h32tr3`, `h6i8f`) và hiệu ứng viên − TR3 (= phần bg / ft);
  - lệch khung giữa đỉnh hai cột;
  - mép ghép thứ hai trong 5 s (z, khoảng cách); đỉnh cột 1 khác trong 5 s;
  - max z, số đỉnh z ≥ 0,5 của tệp, z tương đối so với max tệp;
  - vị trí trong tệp, độ dài tệp, ngôn ngữ.
  - τ ước tính = phân vị 0,995 «higher» max tệp thật cùng ngôn ngữ fold khác (vi bỏ VSS).
- **Mô hình:** HistGradientBoosting 3 lớp (300 vòng, lr 0,05, cố định), OOF 5 fold theo `it["fold"]`. Mỗi seed học trên OOF của chính seed đó.
- **Điều chỉnh điểm** (không đổi giải mã):
  - **Cặp «cùng cao»:** đỉnh cột 0 và đỉnh cột 1 cách nhau ≤ 0,5 s, cả hai z ≥ 0,5, ghép cặp tham lam. q = P(xoá) / (P(xoá) + P(ghép)) tính tại đỉnh có z cao hơn.
  - **D (đổi loại):** E = max(z0, z1). Đỉnh cột 1 → E · min(1, 2q); đỉnh cột 0 → E · min(1, 2(1 − q)).
  - **H (chỉ hạ):** cột 1 × min(1, 2q); cột 0 × min(1, 2(1 − q)).
  - **A (đòn bẩy 2, rẻ):** mọi đỉnh cột 1 × min(1, 2r).
  - Phép nhân áp cho cửa sổ ±7 khung quanh đỉnh. Chỗ khác giữ nguyên.
- **Thứ tự ưu tiên khai trước:** đòn bẩy 1 dùng D làm chính, H làm phụ; đòn bẩy 2 dùng A. Gộp D + A chỉ xét khi cả hai qua riêng.

### Chẩn đoán đầu nhỏ (seed vft4v, OOF; `cache/n1118_don_bay/chan_vft4v.json`)

12 844 đỉnh: ghép 5 308, xoá 2 091, khác 5 445.

| | vi | en |
|---|---|---|
| AUC xoá vs ghép, mọi đỉnh tại mối: q / z1 − z0 (n) | 0,913 / 0,908 (4 213) | 0,948 / 0,908 (3 186) |
| **AUC xoá vs ghép, cặp «cùng cao»: q / z1 − z0 (n)** | **0,819 / 0,756** (931) | **0,858 / 0,723** (1 079) |
| AUC xoá vs khác, đỉnh cột 1: r / z1 (n) | 0,876 / 0,868 (2 044) | 0,962 / 0,953 (880) |

- Đầu nhỏ thêm thông tin thật đúng chỗ cần: tại cặp «cùng cao», AUC tăng +0,06 ở vi và +0,14 ở en so với chỉ so z hai cột.
- Phần «xoá vs khác» (dạng A) chỉ nhích +0,01. Điều này khớp với việc các đầu verify HGB trước đây đã đóng.

### Số natvi — sàng lọc 1 seed vft4v (thước cuối, A2X @ 0,5 %/kênh)

| bản | 7a vi | 7b vi | 10g vi | 10x vi | 11g vi | vg / v03 vi | 7a en | 7b en | 10g en | 10x en | 11g en | vg / v03 en |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FBGME3_FTBE3 | 0,8173 | 0,4704 | 0,7266 | 0,3406 | 0,8118 | 3 / 6 | 0,8662 | 0,6132 | 0,8358 | 0,5231 | 0,8590 | 4 / 8 |
| **DBD** (đổi loại) | 0,8183 | 0,4618 | 0,7232 | 0,3247 | **0,8214** | 3 / 6 | **0,8800** | **0,6467** | 0,8279 ❌ | 0,5397 | 0,8652 | 5 / 9 |
| DBH (chỉ hạ) | 0,8183 | 0,4600 ❌ | 0,7209 ❌ | 0,3207 | 0,8211 | 3 / 6 | 0,8742 | 0,6409 | 0,8269 ❌ | 0,5213 | 0,8688 | 4 / 8 |
| DBA (âm cứng rẻ) | 0,8168 | 0,4813 | 0,7277 | 0,3586 | 0,8133 | 3 / 7 | 0,8654 | 0,6150 | 0,8358 | 0,5213 | 0,8607 | 4 / 8 |

Cổng 1 seed:
- **DBD TRƯỢT** chỉ vì 10g en −0,0080 (> 0,005). Mọi vế khác qua: 7b en +0,0335; vg / v03 en +1 / +1, vừa đúng trần.
- **DBH TRƯỢT:** 10g vi −0,0056, 7b vi −0,0104, 10g en −0,0090.
- **DBA TRƯỢT:** vế chính không đạt (7b vi +0,011, en +0,002); mọi vế khác qua.

Đọc số:
- Đầu nhỏ **có đổi đúng loại ở en**: 7b en +0,03, 7a en +0,01, 11g tăng ở cả hai ngôn ngữ. Nhưng phần hạ cột 0 tại chỗ đầu nói «xoá» lấy mất một số mép ghép thật: 10g giảm ở cả hai ngôn ngữ, 10x vi giảm.
- Ở vi, phép đổi loại làm **mất mối xoá**: 7b vi −0,009, 10x vi −0,016, do cột 1 bị hạ nhầm tại mối xoá thật nằm gần mép ghép.
- Trần đúng loại 0,79 (en) của giải phẫu không với tới được với AUC 0,86 tại cặp «cùng cao»: mỗi ca sửa đúng đi kèm một ca làm hỏng.
- **Dạng A** (âm cứng rẻ, đòn bẩy 2) cho 7b vi +0,011 và gần như không động vào en. Đúng như dự kiến: các đỉnh ngoại lai en đã là âm cứng sẵn, nên đầu nhỏ dùng điểm không tách được chúng.

### Chẩn đoán sau sàng lọc (seed vft4v — KHÔNG phải số cổng)

**Phân rã D theo cột** (`9q_04`, `experts/P4/dem/N1118_DB_PHAN_RA.md`):

| bản | 7a vi | 7b vi | 10g vi | 11g vi | vg / v03 vi | 7a en | 7b en | 10g en | 11g en | vg / v03 en |
|---|---|---|---|---|---|---|---|---|---|---|
| FBGME3_FTBE3 | 0,8173 | 0,4704 | 0,7266 | 0,8118 | 3 / 6 | 0,8662 | 0,6132 | 0,8358 | 0,8590 | 4 / 8 |
| DBD | 0,8183 | 0,4618 | 0,7232 | 0,8214 | 3 / 6 | 0,8800 | 0,6467 | 0,8279 | 0,8652 | 5 / 9 |
| D chỉ cột 1 (= **D1**) | 0,8180 | 0,4624 | 0,7299 | 0,8145 | 3 / 6 | 0,8658 | **0,6467** | 0,8378 | 0,8612 | 4 / 8 |
| D chỉ cột 0 | 0,8187 | 0,4677 | 0,7220 | 0,8202 | 3 / 6 | 0,8813 | 0,6152 | 0,8279 | 0,8651 | 5 / 8 |

- Toàn bộ phần tăng 7b en (+0,0335) đến từ phía cột 1.
- Toàn bộ phần giảm 10g en (−0,008) và vg / v03 +1 đến từ phía cột 0. Hạ cột 0 tại chỗ đầu nói «xoá» biến 12 thao tác ghép en đang đạt thành «nhầm loại».
- D1 trên seed này qua mọi vế của cổng: 7b en +0,0335; 10g en +0,002; 10g vi +0,003; vg / v03 +0.

**Giải phẫu** (`9q_05`, `experts/P4/dem/N1118_DB_GP.md`, dùng `gp_nat.thu` của giai_phau_1118):
- **en, D1:** dòng xoá vu oan ở mép ghép 90 → 61 (−29); mối xoá bắt 283 → 292 (+9: dưới τ→bắt 14, nhầm loại→bắt 13, bắt→nhầm loại 17). Nhóm «không ứng viên» không đổi.
  - ⇒ Phần lãi chủ yếu là **độ chính xác**: bớt dòng xoá đặt trên mép ghép.
  - Phần đổi loại tại mối xoá là hai chiều (+13 / −17). Đầu nhỏ với AUC 0,86 còn hạ nhầm cột 1 tại mối xoá thật nằm sát mép ghép.
- **vi, D1:** vu oan mép ghép 48 → 34 (−14), nhưng bắt 171 → 163 (−8: bắt→nhầm loại 6, bắt→dưới τ 4) ⇒ 7b vi gần như hoà (−0,008).
- **vi, DBA:** bắt +9 (dưới τ→bắt 15, bắt→dưới τ 8), nhưng vu oan mép ghép +8; 29 mối «dưới τ» bị đẩy xuống dưới sàn ứng viên. ⇒ 7b vi +0,011, chưa tới +0,02.

**D1 là dạng sinh SAU khi xem số seed vft4v**, nên không được nhận trên seed đó. Đặt trước khi xem số của 2 seed còn lại:
- **Cổng xác nhận:** đúng cổng natvi ở trên, tính trên TB 2 seed **chưa xem** (vft4vs1, vft4vs2), đầu nhỏ học lại trên OOF của từng seed (`9q_06` → `N1118_DB_D1_XN.md`).
- Qua ⇒ bộ thực tế (`9q_07`).
- Bảng 3 seed (`N1118_DB_D1_3SEED.md`) chỉ để báo.

Smoke bộ thực tế (`tt_db.py`, DBD, chỉ `p4_vangtruoc`, thử ống dẫn): mức gốc natvi harness của DBD vi xoá 282 → 265 / 750, en xoá 304 → 309 / 540. Ô `vangtruoc` en chèn 19 → 17 / 24 tụt ⇒ cũng sẽ trượt cổng thực tế. Đây là số smoke, không phải số cổng.

## Chuỗi job (`experts/P4/dem/hang/cho/`, CPU, GPU 0)

| job | DEP | việc | ra |
|---|---|---|---|
| `9q_01_db_sang` | — | `db.py hoc --s vft4v` (bỏ qua nếu đã có `oof/dbA_vft4v.pkl`) → `ghep_thu` 3 dạng → `db.py cham` (= tc.py cuối, 1 seed) → `db.py bang` cổng 1 seed | `dem/N1118_DB_SANG.md`, `CONG_sang.json` |
| `9q_02_db_ba_seed` | xong 9q_01 | dạng qua sàng lọc: học s1 / s2 → ghep_thu → cham → cổng 3 seed. Không dạng nào qua ⇒ dừng, ghi `CONG_ba.json = {}` | `dem/N1118_DB_3SEED.md`, `CONG_ba.json` |
| `9q_03_db_tt` | xong 9q_02 | dạng qua 3 seed: `tt_db.py` (bộ thực tế, chồng lên `v18.tt_bang` bản FBGE_FTBE) → cổng thực tế. Không có ⇒ dừng | `dem/N1118_DB_THUC_TE.md`, `CONG_tt.json` |
| `9q_04_db_phan_ra` | — | CHẨN ĐOÁN: DBD chỉ cột 1 (cột 0 nền) / chỉ cột 0 (cột 1 nền), seed vft4v | `dem/N1118_DB_PHAN_RA.md` |
| `9q_06_db_d1_xn` | — | D1: học s1 / s2 → ghep_thu → cham → cổng xác nhận 2 seed chưa xem + bảng 3 seed | `dem/N1118_DB_D1_XN.md`, `CONG_xn.json`, `N1118_DB_D1_3SEED.md` |
| `9q_07_db_d1_tt` | xong 9q_06 | D1 qua xác nhận ⇒ `tt_db.py --dang D1` (bộ thực tế, 18 bộ) → cổng thực tế; không qua ⇒ dừng | `dem/N1118_DB_THUC_TE.md`, `CONG_tt.json` |
| `9q_05_db_gp` | xong 9q_04 | CHẨN ĐOÁN: `gp_db.py` (gọi `gp_nat.thu` của giai_phau_1118, cache của mình) nền / DBD / DBD chỉ cột 1 / DBA → bảng nhóm + chuyển nhóm | `dem/N1118_DB_GP.md` |

Trạng thái chuỗi lúc 13:13 18/11:
- `9q_01`–`9q_05` đã xong, rc 0. `9q_02` và `9q_03` dừng theo luật trong job.
- **`9q_06` và `9q_07` đang chờ trong `cho/`.** Hàng cuda0 đang kín 5 process: 4 job `9l_1x_cham` (ETA 600 phút từ 09:00) và `9v_30` (ETA 150 phút từ 13:04). `9q_06` không có DEP, nên được phát ngay khi có chỗ, dự kiến khoảng 15:30.
- Kết quả sẽ nằm ở `experts/P4/dem/N1118_DB_D1_XN.md` + `cache/n1118_don_bay/CONG_xn.json`. Nếu D1 qua, `9q_07` ghi `N1118_DB_THUC_TE.md` + `CONG_tt.json`.

Chạy tay D1:
```
$P $DB hoc --s vft4vs1 vft4vs2 --dang D1
bash .tmp_v6/wf/run_serial.sh $P -m v6.product.ghep_thu --name p4_dbD1_vft4vs1_ns005 --col ghep=experts/P4/oof/dbD1_vft4vs1.pkl:0 --col xoa=experts/P4/oof/dbD1_vft4vs1.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025   # (+ vft4vs2)
$P $DB cham --bound gt_p4_ge_fbgme3f3_vft4vs1_ns005 gt_p4_ge_fbgme3f3_vft4vs2_ns005 gt_p4_dbD1_vft4vs1_ns005 gt_p4_dbD1_vft4vs2_ns005
$P $DB bang --s vft4vs1 vft4vs2 --arms FBGME3_FTBE3=gt_p4_ge_fbgme3f3_{s}_ns005 DBD1=gt_p4_dbD1_{s}_ns005 --moi DBD1 --ref FBGME3_FTBE3 --tag xn --md experts/P4/dem/N1118_DB_D1_XN.md
$P experts/P4/n1116/don_bay_1118/tt_db.py --dang D1 --md experts/P4/dem/N1118_DB_THUC_TE.md --bo <18 bộ như 9q_07>
```

Chạy tay:
```
cd /GuestShare_NAS/WorkingSpace/Personal/longvnm/VoiceAudit_longvnm
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
P=".venv/bin/python -X utf8 -B -W ignore"; DB=experts/P4/n1116/don_bay_1118/db.py
$P $DB selftest
$P $DB hoc --s vft4v [--dang D H A]
bash .tmp_v6/wf/run_serial.sh $P -m v6.product.ghep_thu --name p4_dbD_vft4v_ns005 --col ghep=experts/P4/oof/dbD_vft4v.pkl:0 --col xoa=experts/P4/oof/dbD_vft4v.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025
$P $DB cham --bound gt_p4_ge_fbgme3f3_vft4v_ns005 gt_p4_dbD_vft4v_ns005
$P $DB bang --s vft4v --arms FBGME3_FTBE3=gt_p4_ge_fbgme3f3_{s}_ns005 DBD=gt_p4_dbD_{s}_ns005 --moi DBD --ref FBGME3_FTBE3 --tag x --md experts/P4/dem/X.md
```

## Chỗ yếu / chưa đo

- Đặc trưng chỉ lấy từ điểm (2 cột ứng viên + 2 cột TR3), **không có âm thanh** (năng lượng hai phía, tương đồng người nói / kênh). Chọn vậy để đầu nhỏ áp được nguyên vẹn lên bộ thực tế mà không phải chấm lại. Nếu D / H qua mà còn thiếu, bước sau là thêm đặc trưng âm thanh.
- Bộ thực tế dùng đầu học trên OOF có MEPD, nhưng áp lên bản harness không MEPD (FBGE_FTBE). Phân phối lệch nhẹ.
- τ trong đặc trưng là τ ước tính trên điểm trước khi điều chỉnh. Thước thật đặt lại τ trên điểm sau điều chỉnh, nên số cuối mới là số thật.
- Dạng D nâng cột thắng tại cặp «cùng cao» trên cả tệp thật ⇒ có thể đẩy τ lên. Cổng vg / v03 / vu oan sẽ bắt.
