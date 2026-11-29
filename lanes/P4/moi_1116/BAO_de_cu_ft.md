# BAO de_cu_ft — cột xoá «HOẶC» giữa FTBE3 và điểm DÀY LoRA FTBE (sửa đúng lỗi của DCDQ)

Agent `de_cu_ft`, 18/11. Mã: `experts/P4/n1116/de_cu_ft/dcf.py` (mã mới; chỉ import / monkeypatch mã cũ, không sửa). Cache: `experts/P4/cache/n1118_de_cu_ft/`. OOF: `experts/P4/oof/dcf<dạng><sd>_<s>.pkl`.

## 0. Khai trước (ghi 18/11 ~13:45, TRƯỚC khi có bất kỳ số `tc` nào)

**Ứng viên so:** FBGME3_FTBE3 (`gt_p4_ge_fbgme3f3_<s>_ns005`; cột 0 `oof/fbgme3_<s>`, cột 1 `oof/h6ftbe3_<s>`). Mọi bản mới chỉ thay CỘT 1 (`ghep_thu --col ghep=oof/fbgme3_<s>.pkl:0 --col xoa=oof/dcf…_<s>.pkl:1`).

**Hai lỗi của DCDQ và cách sửa ở đây:**
1. *Kẹp đuôi về 0,998:* ánh xạ phân vị làm trong miền **logit**; ngoài khoảng học thì **ngoại suy dốc 1** (logit), không kẹp.
2. *Bão hoà / hoà fp16 với τ:* cột 1 hiện tại được tính lại ở **float32** (chạy lại `h6ft.py`, bắt `save_oof` trước khi ép fp16; kiểm fp16(float) == `h6ftbe3` từng tệp), rồi nén đơn điệu **p > 0,5: σ(logit / 3)** (p ≤ 0,5 giữ nguyên) trước khi ghi fp16. c = 3 cố định trước (như `h6ft.py --nen`): logit 22,9 mới chạm mức fp16 cao nhất 0,99951; ở vùng τ (logit 4–8) độ phân giải ≈ 0,02 logit thay vì 0,1–0,5.

**Ánh xạ g_(lang, f)** (không dùng nhãn): trên tệp THẬT gốc natvi / naten (vi bỏ VSS) ở các fold ≠ f, cặp Q-Q giữa max logit điểm dày (LoRA FTBE, mô hình fold của tệp) và max logit cột 1 FTBE3 float; nội suy tuyến tính từng khúc; ngoài hai đầu ngoại suy dốc 1. Học riêng cho từng nền (vì cột 1 khác nhau theo nền).

**Dạng kết hợp (2 phép so, khai cả hai):**
- **o (chính)** — luật HOẶC như G2 của de_cu_day: L = max(L_cột1, g(L_dày)) ở MỌI khung.
- **k (phụ)** — như o nhưng chỉ ở khung cách mọi đỉnh cột 1 ≥ 0,02 hơn ±0,3 s (15 khung) («chỉ thêm đỉnh dày tại khung KHÔNG có ứng viên»).
- **n (đối chứng, không phải ứng viên)** — chỉ nén fp16, không điểm dày. Để tách tác dụng của phép nén khỏi tác dụng của điểm dày (nén làm đổi lề `margin` giữa cột ghép và cột xoá khi xếp 2 dòng / khúc, và đổi max(c0, c1) của kênh cặp en).
Tệp không có điểm dày giữ cột 1 cũ (đã nén).

**Phủ điểm dày:** `day_ft.pkl` của ssl_ft chỉ có tệp thật + tệp có mốc xoá (3 094 / 9 010 tệp gốc). 5 916 tệp chỉ có ghép / chèn / thay KHÔNG có điểm dày. Nếu giữ nguyên cột 1 ở các tệp đó thì 7a / 10g bị đo lạc quan (không có dòng xoá giả trên tệp ghép). ⇒ **Bước 1 chấm dày nốt 5 916 tệp** (seed 0, mô hình fold của tệp; job GPU), để MỌI tệp gốc natvi / naten có điểm dày.

**Cổng (đặt trước; thước cuối `tc.py --thuoc cuoi`, 3 nền, so FBGME3_FTBE3):**
- 7b vi TB ≥ +0,02 **hoặc** 7b en TB ≥ +0,02;
- không nền nào giảm 7b (vi và en) quá 0,01;
- 7a, 10g, 11g (vi và en) TB không giảm quá 0,005;
- vu oan vg và v03, mỗi ngôn ngữ, tổng 3 nền ≤ +1.

**Bộ thực tế** (harness `bao_kv.py` qua `v18.tt_bang`, τ vi bỏ VSS, nền vft4v, điểm dày seed 0 có sẵn ở `cache/n1116_thuc_te/ft/day_ft_<bộ>.pkl`; so FBGE_FTBE = FBGME3_FTBE3 phía harness):
- xoá tệp dài vi không giảm (số tệp bắt);
- không ô nào tụt > 2 điểm % và > 1 tệp (ô vu oan: tăng);
- vu oan tệp thật ngoài + tệp dài (vi + en) tăng ≤ 1 tệp.

**Trình tự và luật dừng (nằm trong job):**
1. Sàng lọc 1 seed: điểm dày seed 0 cho cả 3 nền (dạng o, k, n). Hai phép so (o, k) ⇒ nếu chỉ k qua thì ghi là manh mối yếu hơn.
2. Dạng nào qua cổng natvi ⇒ chấm dày seed 1 / 2 trên MỌI tệp gốc (`m_s1_f*`, `m_s2_f*`) ⇒ 3 seed thật (nền vft4vsk ↔ điểm dày seed k) ⇒ cổng natvi lại.
3. Dạng qua sàng lọc ⇒ bộ thực tế (song song với bước 2).
4. Không dạng nào qua ⇒ DỪNG (job sau tự thoát rc 0).
Không học gì; không chọn tham số nào sau khi xem số; không chạm tập chỉ chấm (sửa tay chỉ xuất hiện như một ô trong bảng thực tế).

## 1. Chuẩn bị (18/11, CPU, đã chạy)

- `dcf.py selftest` đạt (ngoại suy dốc 1 không kẹp; nén giữ thứ hạng, 5 mức logit 8–15 ra 5 giá trị fp16 khác nhau; dạng k không đụng khung ±15 quanh đỉnh ≥ 0,02).
- `dcf.py c1`: cột 1 float32 của FTBE3 ở cả 3 nền, **fp16(float) == `h6ftbe3_<s>` ở 9 010 / 9 010 tệp** (0 tệp lệch) → `cache/n1118_de_cu_ft/c1_<s>.pkl`.
- Smoke `nat` và `tt` (một bộ) chạy trọn. *Ghi chú trung thực:* smoke `tt` trên `p4_tepdai_dev_vi` với dạng k đã cho ra một số của cổng thực tế trước sàng lọc natvi (xoá tệp dài vi 7/50 → 3/50). Số đó không đổi khi chấm dày xong vì τ chỉ phụ thuộc tệp thật natvi (đã có điểm dày đủ) và điểm dày của bộ thực tế có sẵn. Không có lựa chọn nào được sửa sau khi thấy số này.

## 2. Chuỗi job (xếp 18/11 ~14:00)

| job | hàng | DEP | việc |
|---|---|---|---|
| `9u_01_dcf_day0` | cho1 (cuda1), GPU 2 400 | — | chấm dày seed 0 cho ~5 916 tệp gốc chưa có điểm → `day_s0.pkl` |
| `9u_02_dcf_sang` | cho, CPU | 9u_01 | `nat --sd 0` (o, k, n) → `ghep_thu` 9 bản → `tc.py` → `bang --tag sang` → `dem/N1118_DCF_SANG.md`, `CONG_sang.json`, `kiem_0.md` |
| `9u_03_dcf_tt` | cho, CPU | 9u_02 | bộ thực tế (o, k) → `dem/N1118_DCF_THUC_TE.md`, `CONG_tt.json` |
| `9u_04_dcf_day12` | cho1, GPU 2 400 | 9u_02 | chỉ khi có dạng qua sàng lọc: chấm dày seed 1, 2 mọi tệp gốc; không thì thoát rc 0 |
| `9u_05_dcf_xn3` | cho, CPU | 9u_04 | chỉ khi có dạng qua: `nat --sd 3` → `ghep_thu` → `tc` → `bang --tag xn3` → `dem/N1118_DCF_XN3.md` |

Lệnh chạy tay (từ KHO, `PY=".venv/bin/python -X utf8 -B -W ignore"`, `F=experts/P4/n1116/de_cu_ft/dcf.py`): `$PY $F day --seed 0` · `$PY $F nat --sd 0 --dang o k n` · `ghep_thu --name p4_dcf<d>0_<s>_ns005 --col ghep=experts/P4/oof/fbgme3_<s>.pkl:0 --col xoa=experts/P4/oof/dcf<d>0_<s>.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025` · `tc.py --arms FBGME3_FTBE3=gt_p4_ge_fbgme3f3_{s}_ns005 DCFo0=gt_p4_dcfo0_{s}_ns005 … --thuoc cuoi --md …` · `$PY $F bang --tag sang --arms DCFo0=… --khong_cong DCFn0 --md …` · `$PY $F tt --dang o k --md … --bo …`.

## 3. Bước 1: chấm dày phần thiếu (`9u_01`, xong 14:08)

5 916 tệp gốc (16,0 h âm), 1 287 s, RTF 0,022, VRAM torch đỉnh 1 107 MiB (reserved 1 626; khai 2 400) → `cache/n1118_de_cu_ft/day_s0.pkl` (6 MB).
**Kiểm phủ:** natvi 5 200 / 5 200 tệp gốc có điểm dày (tệp thật 939 / 939), naten 3 810 / 3 810 (tệp thật 679 / 679). Tệp thật tham chiếu ánh xạ: vi 581 (bỏ VSS), en 679.

## 4. Kiểm đuôi fp16 (label-free, `cache/n1118_de_cu_ft/kiem_0.md`)

τ = phân vị 0,995 «higher» của max tệp thật các fold khác (như `Ctx9.th`), trên giá trị fp16.

| cột (nền vft4v) | lang | τ fold 0–4 | tệp thật fold mình có max ≥ τ | max ≥ 0,99951 (đỉnh fp16) | giá trị khác nhau trong top 10 |
|---|---|---|---|---|---|
| FTBE3 gốc | vi | 0,964 / 0,964 / 0,964 / 0,980 / 0,980 | 3 (0,52 %) | 0 | 10 |
| FTBE3 gốc | en | 0,9995 / 0,9995 / 0,9990 / 0,9966 / 0,9995 | 4 (0,59 %) | **3** | 9 |
| n (chỉ nén) | en | 0,923 / 0,923 / 0,910 / 0,868 / 0,923 | 4 (0,59 %) | 0 | 10 |
| o | vi | 0,789 / 0,807 / 0,836 / 0,807 / 0,836 | 4 (0,69 %) | 0 | 10 |
| o | en | 0,934 / 0,934 / 0,925 / 0,909 / 0,934 | 5 (0,74 %) | 0 | 10 |

- Hai nền kia cùng dạng: số tệp thật ≥ τ 3–5 (0,44–0,74 %) ở mọi cột, **không tệp nào chạm đỉnh fp16 sau nén** (FTBE3 gốc en: 2–3 tệp chạm 0,99951 ở cả 3 nền). Không có hoà / bão hoà bất thường như DCDQ.
- Ánh xạ: max logit dày tệp thật vi trung vị −1,7, p99 2,7, max 3,3; max logit cột 1 trung vị −16 (nửa số tệp thật có cột 1 ≈ 0), p99 2,5–3,4, max 4,5–5,1 (en tới 10,1). **400–418 / 1 260 tệp thật có max do điểm dày quyết định** ở dạng o ⇒ τ tăng theo luật HOẶC (đúng dự kiến).

## 5. Sàng lọc 1 seed (`9u_02`, xong 14:25): TRƯỢT cả hai dạng

`experts/P4/dem/N1118_DCF_SANG.md` (`tc` thô: `N1118_DCF_SANG_tc.md`). TB 3 nền, điểm dày seed 0:

| bản | 7a vi | 7b vi | 10g vi | 10x vi | 11g vi | vg / v03 vi | 7a en | 7b en | 10g en | 10x en | 11g en | vg / v03 en |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FBGME3_FTBE3 | 0,8168 | 0,4614 | 0,7126 | 0,3353 | 0,8102 | 9 / 19 | 0,8598 | 0,6168 | 0,8318 | 0,5299 | 0,8532 | 15 / 24 |
| **DCFo0** (chính) | 0,8167 | 0,4676 | 0,7111 | **0,3645** | 0,8110 | 9 / 21 | 0,8597 | **0,5709** | 0,8342 | 0,4929 | 0,8549 | 15 / 26 |
| DCFk0 (phụ) | 0,8170 | 0,4135 | 0,7115 | 0,3021 | 0,8110 | 9 / 21 | 0,8596 | 0,5467 | 0,8342 | 0,4541 | 0,8550 | 15 / 26 |
| DCFn0 (chỉ nén) | 0,8168 | 0,4609 | 0,7126 | 0,3347 | 0,8102 | 9 / 19 | 0,8594 | 0,6093 | 0,8325 | 0,5163 | 0,8545 | 15 / 24 |

- **DCFo0:** 7b vi +0,006 (theo nền −0,012 / +0,002 / +0,028), 7b en **−0,046** (−0,032 / −0,046 / −0,060); 10x vi +0,029; v03 +2 ở cả vi và en. Trượt: cải thiện 7b, giảm theo nền, v03. 7a / 10g / 11g / vg giữ.
- **DCFk0:** 7b vi −0,048, en −0,070. Trượt.
- **Nén một mình (n)** gần như trung tính ở vi (7b −0,0005), en 7b −0,0075 (nền vs2 −0,014; phá hoà ở τ en ≈ 0,9995). ⇒ phần lớn mức tụt en của o (−0,046) là do điểm dày, không do nén.
- ⇒ Luật dừng: `9u_04` thoát rc 0 lúc 14:25 (không chấm dày seed 1 / 2), `9u_05` sẽ thoát rc 0. **Không có bước 3 seed.**

**Chẩn đoán (không chọn gì; `scratchpad`, OOF + nhãn, cửa sổ ±0,5 s, τ fp16 như trên):** số mối xoá có max ≥ τ, theo nhóm cột 1 gốc quanh mối.

| nền | lang | không ứng viên (cột 1 < 0,02): gốc / n / o / k | có ứng viên: gốc / n / o / k |
|---|---|---|---|
| vft4v | vi | 0 / 0 / **15** / 15 (trên 166) | 184 / 183 / 180 / 139 (trên 371) |
| vft4vs1 | vi | 0 / 0 / 12 / 12 (163) | 183 / 183 / 185 / 150 (374) |
| vft4vs2 | vi | 0 / 0 / 13 / 13 (157) | 185 / 185 / 204 / 175 (380) |
| vft4v | en | 0 / 0 / 12 / 12 (109) | 317 / 310 / 302 / 283 (485) |
| vft4vs1 | en | 0 / 0 / 5 / 5 (101) | 356 / 352 / 332 / 306 (493) |
| vft4vs2 | en | 0 / 0 / 12 / 12 (98) | 292 / 281 / 253 / 225 (496) |

- Điểm dày lần đầu chuyển được mối «không ứng viên» sang «vượt τ» (vi 12–15 / ~160 = 8 %, en 5–12 / ~100), so với 0 / 433 của FTBE. Nhưng τ tăng (một phần ba tệp thật có max do điểm dày) nên mối có ứng viên giữ nguyên (vi) hoặc mất 15–39 (en), và v03 +2.
- k thua o ở mọi nền: phần lợi của o nằm ở khung GẦN ứng viên (điểm dày nâng ứng viên mà H6 chấm thấp), còn đỉnh dày xa ứng viên không đủ bù cái giá τ.
- Ở en, τ cũ đã sát trần fp16 (0,9966–0,9995) và mối có ứng viên chiếm 83 % số mối, nên phần mất ở mối có ứng viên lớn hơn phần thêm ở mối không ứng viên. Giải thích này chưa kiểm riêng.

## 6. Bộ thực tế (`9u_03`, xong 14:40): TRƯỢT cả hai dạng

`experts/P4/dem/N1118_DCF_THUC_TE.md`, `cache/n1118_de_cu_ft/CONG_tt.json`. Nền vft4v, điểm dày seed 0, so FBGE_FTBE.

- **DCFo:** xoá tệp dài vi 7/50 → 8/50 ✅. **Vu oan tệp thật ngoài + tệp dài 20 → 28** ❌: tệp dài vi 6 → 9, vlsp2 / vlsp / fosd / datahive / icsi mỗi bộ +1. 10 ô tụt ❌: xoá theo kênh (amrwb_12 vi 9 → 4, volte vi 6 → 3, zalo en 8 → 5, …) và chèn tệp dài vi 31 → 29. Ô lên: catlang_B en xoá 5 → 8, tách kênh en xoá 154 → 170, sửa tay mô phỏng vi xoá 2 → 3 (tập chỉ chấm, chỉ báo).
- **DCFk:** xoá tệp dài vi 7 → 3 ❌, 15 ô tụt ❌ (xoá kênh, tách kênh, tệp dài en); vu oan 20 → 21 ✅.

## 7. Kết luận

**DỪNG.** Cả hai dạng khai trước đều trượt cổng natvi (sàng lọc 1 seed) và trượt cổng thực tế. FBGME3_FTBE3 vẫn là ứng viên. Không chấm dày seed 1 / 2 (luật dừng trong `9u_04`).

- **Hai lỗi cài đặt của DCDQ đã sửa và kiểm được:** không kẹp đuôi (ngoại suy dốc 1 trong logit); không bão hoà fp16 (sau nén σ(logit/3) 0 tệp thật chạm 0,99951, top 10 phân biệt đủ 10 giá trị, số tệp thật ≥ τ 0,44–0,74 % như cột gốc). DCFo không sụp như DCDQ (7b vi 0,224); nó ra 0,468.
- **Luật HOẶC chuyển được tín hiệu dày thành phát hiện ở mối không ứng viên** (vi 12–15 / ~160 mối mỗi nền, en 5–12 / ~100; FTBE: 0). Nhưng cái giá τ làm hoà vốn ở vi và lỗ ở en: một phần ba số tệp thật có max do điểm dày, nên τ tăng và mối có ứng viên bị mất (en −15…−39 mối mỗi nền). Ở tệp thật ngoài và tệp dài thì vu oan +8.
- Kết quả khớp với G2 của de_cu_day (+0,052 recall, «chia đôi ngân sách») ở phần thu, nhưng G2 không trả giá τ trên tệp thật ngoài và không đo F1.
- Ô còn mở: điểm dày cần đuôi tệp thật mỏng hơn (âm cứng tệp thật cho LoRA, hướng của `9l_*` / DD) trước khi luật HOẶC có lãi. Không có dạng kết hợp đơn điệu nào cứu được, vì τ do chính đuôi đó quyết định.

**Chỗ yếu / chưa đo:**
- Chỉ 1 seed điểm dày (seed 0) cho cả 3 nền. Nền vs1 / vs2 dùng cột 1 với ft seed 1 / 2 nhưng điểm dày seed 0. Trượt rõ (en −0,046 ở cả 3 nền) nên không làm 3 seed.
- Phép nén làm đổi lề dòng giữa cột ghép và cột xoá, và đổi max(c0, c1) của kênh cặp en. Đối chứng n: vi trung tính, en 7b −0,0075. Dạng o mang theo phần này.
- Bộ thực tế chỉ nền vft4v. Harness là FBGE_FTBE (không MEPD), không phải FBGME3 đầy đủ.
- Chẩn đoán «không ứng viên → vượt τ» dùng τ fp16 thô ±0,5 s, không qua giải mã A2X; chỉ để giải thích, không dùng chọn.
- Không thử c khác, ánh xạ khác hay ngân sách tách: đều là chọn sau khi xem số.

**Tệp:**
- Mã: `experts/P4/n1116/de_cu_ft/dcf.py` (`selftest` đạt).
- Cache (~60 MB): `experts/P4/cache/n1118_de_cu_ft/` gồm `c1_<s>.pkl` (cột 1 float), `day_s0.pkl` (điểm dày 5 916 tệp bổ sung, dùng được cho nhánh khác: hợp với `n1116_ssl_ft/day_ft.pkl` = đủ 9 010 tệp gốc), `kiem_0.md`, `CONG_sang.json`, `CONG_tt.json`, `tt_rows_dcf.json`, `tmp/` (symlink mô hình).
- OOF: `experts/P4/oof/dcf{o,k,n}0_<s>.pkl` (cột 0 = 0, chỉ dùng cột 1).
- Bound `ghep_thu`: `.tmp_v6/cache/boundary_oof_gt_p4_dcf{o,k,n}0_<s>_ns005.pkl` (9 × 83 MB).
- Bảng: `experts/P4/dem/N1118_DCF_SANG{,_tc}.md`, `N1118_DCF_THUC_TE.md`.
- Job (`experts/P4/dem/hang/xong/`, log ở `log/`): `9u_01_dcf_day0` (rc 0), `9u_02_dcf_sang` (rc 0), `9u_03_dcf_tt` (rc 0), `9u_04_dcf_day12` (rc 0, dừng theo luật), `9u_05_dcf_xn3` (rc 0, dừng theo luật). **Không còn job nào của agent này trong hàng đợi.**
