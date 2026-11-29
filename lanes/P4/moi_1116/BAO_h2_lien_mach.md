# BAO H2 — bộ kiểm chứng «liền mạch» tự giám sát trên tiếng thật cào (18/11)

Agent P4 / H2 (`lanes/P4/NGHIEN_CUU_1811.md` §2 H2, `lanes/P4/moi_1116/BRIEF_1811_3H.md`). Mã: `experts/P4/n1118/h2_lien_mach/h2.py` (một tệp, `selftest` CPU đạt). Cache: `experts/P4/cache/n1118_h2/` (ước < 1 GB: mô hình LoRA + đầu vài chục MB / seed, điểm tại đỉnh, `day_ft_*` nhỏ). Job: `experts/P4/dem/hang/{cho,cho1}/9w2_*.job`, log `experts/P4/dem/hang/log/9w2_*.log`.

**Giả thuyết.** Cột xoá hiện tại (FTBE3) học dấu vết của bộ sinh: cắt trong dòng lời, vết seam. Vì vậy nó hụt ở tập sửa tay vi (xoá 19 %) và ở tệp dài, trong khi người sửa thật cắt 84–97 % trong lặng (NGHIEN_CUU_0711 §0.4). Có thể học thẳng câu hỏi «đoạn phải có phải phần tiếp nối liền ngay sau đoạn trái trong cùng bản ghi không», trên tiếng thật cào và với điểm cắt theo phân bố của người sửa. Một mô hình như thế mang thông tin khác FTBE3.

**Khác h13 (A|B|A, đặc trưng tay, AUC 0,69; NGHIEN_CUU_0711 §6).** H2 là mô hình HỌC, quy mô ~60 h, và điểm cắt đặt theo đúng phân bố của người sửa. Mối nối bị cắt bỏ ±50 ms nên mô hình không thể dựa vào vết seam.

---

## 0. Thiết kế (chốt 18/11 ~20:00, TRƯỚC job học đầu tiên)

### 0.1 Mô hình

- **Siamese trên w2v-BERT 2.0** (MIT, `facebook/w2v-bert-2.0`, đã có trong HF_HOME; không dùng mô hình NC).
  - LoRA r 16, α 32, dropout 0,1, đặt trên attention và 2 FFN của tầng 13–18. Tầng 1–12 đóng băng. Hàm `lora_wrap` lấy từ `ssl_ft8.py`, chỉ import, không sửa.
  - Thân chạy ở chế độ `eval` (không layerdrop). Chỉ dropout của LoRA bật khi học.
- **Hai cửa mã hoá riêng.** Cửa TRÁI 1,5 s kết thúc ở t − 50 ms; cửa PHẢI 1,5 s bắt đầu ở t′ + 50 ms. Với âm thì t′ = t; với dương thì t′ = t + k.
  - Vùng ±50 ms quanh mối bị **bỏ** khỏi cả hai cửa.
  - Cửa có độ dài thay đổi (gần mép tệp, hoặc cắt ngẫu nhiên khi học) được xử lý bằng `attention_mask` của feature extractor. Pool có mặt nạ.
- **Biểu diễn mỗi cửa.** Trộn softmax 4 tầng {12, 14, 16, 18} → LayerNorm. Ba phần được nối rồi chiếu Linear 3072 → 256:
  - trung bình theo khung;
  - độ lệch chuẩn theo khung;
  - trung bình **10 khung (200 ms) sát mối**: cuối cửa trái, đầu cửa phải.
- **Đầu so sánh.** [|eL − eR|, eL ⊙ eR, cos(eL, eR)] → MLP 513 → 256 → 1, ra logit «KHÔNG liền mạch».

### 0.2 Dữ liệu học

**Chỉ** dùng tệp `nguyen_ban` cào: đọc online từ RAM, sinh mẫu online, không ghi gì ra đĩa. Danh sách tệp do `h2.py ds` dựng (§1).

**Một nhóm mẫu** = một vị trí cắt (a, b) trên cùng một tệp, với b − a = k ∈ [0,2; 3] s.
- **85 %** số nhóm: a và b đều nằm **trong khoảng lặng**. Khoảng lặng = chuỗi khung 10 ms dưới `e2_sua_thuoc.nguong_lang`, dài ≥ 0,1 s. Đây là cùng ngưỡng mà bộ «cắt giữa lặng» catlang dùng. Khoảng k từ 0,2 đến 3 s phủ các kiểu xoá «ừm / thở / lặng + 1–3 từ» đến cả cụm.
- **15 %** số nhóm: a, b bất kỳ, tức cắt trong dòng lời, như phần ngoài lặng của người sửa thật.

Mỗi nhóm cho 4 cửa {L_a, R_a, L_b, R_b} và 3 cặp:
- **dương** (L_a, R_b);
- **âm sinh đôi** (L_a, R_a): cùng chỗ ngắt, không cắt;
- **âm sinh đôi** (L_b, R_b): cùng chỗ ngắt, không cắt.

Mọi cửa đơn của cặp dương đều xuất hiện trong một cặp âm. Vì vậy thuộc tính riêng của một cửa (lặng ở mép, mức, phòng) không phân biệt được hai lớp; chỉ **quan hệ giữa hai cửa** phân biệt được.

**Học.** BCE với pos_weight 2 (1 dương : 2 âm). AdamW: LoRA 3e-4, đầu 1e-3, wd 0,01. OneCycle 10 %, fp16 autocast, clip 1. **8 000 bước × 16 nhóm** (48 cặp / bước, ≈ 384 k cặp). Cân vi : en = 1 : 1. Trong mỗi ngôn ngữ, tệp được chọn theo trọng số độ dài. 10 % số cửa bị cắt ngắn ngẫu nhiên còn 0,5–1,5 s, để quen với cửa gần mép tệp. Checkpoint mỗi 500 bước (tạm rồi đổi tên); tiếp tục được sau khi job chết.

**Val nội bộ** (chỉ để theo dõi, không chọn gì): người có crc32 % 12 == 0, ≈ 8 %. Đo AUC dương vs âm, tách theo từng loại sinh đôi.

**Một mô hình duy nhất, không 5 fold.** H2 không học trên natvi / naten hay bất kỳ tập chấm nào, và người / kênh / bản ghi / wav không trùng (§1). Vì vậy điểm H2 trên natvi / naten là OOF hợp lệ.

### 0.3 Điều chỉnh so với đề xuất của điều phối (ghi TRƯỚC khi chạy)

1. **Không ghép sóng thật.** Bám qua 0 và fade 0–30 ms chỉ tác động trong ±30 ms quanh mối, mà vùng ±50 ms đã bị bỏ khỏi cả hai cửa. Ghép thật hay chỉ lấy cặp cửa (L_a, R_b) cho ra cùng một đầu vào. Phân bố điểm cắt (85 % trong lặng, k 0,2–3 s) được giữ.
2. **Chấm TẠI ĐỈNH, không chấm dày.** Gộp muộn kiểu bg chỉ đổi cột 1 tại đỉnh có p nền ≥ 0,1 (cùng hai khung kề, theo `score.gop`). Vì vậy chỉ cần điểm H2 tại các đỉnh đó. Kết quả giống hệt chấm dày rồi lấy mẫu tại đỉnh, chi phí nhỏ hơn hàng trăm lần.
   - Danh sách đỉnh = hợp của: `h6ftbe3_<s>` (3 nền) + `h6ftbe_vft4v` (cột 1 nền vft4v của harness bao_kv) trên natvi / naten, và cột 1 FTBE của mọi bộ thực tế (`bao_kv.bo_diem("FTBE", bo)`).
   - Job `9w2_01_diem` dựng danh sách này, không phụ thuộc mô hình.
3. **Hằng số z** = công thức bg (`score.zs`): z = sv · (h − trung vị) / (p99 − trung vị), sv = p99 − trung vị của logit cột 1. Lấy trên **đỉnh ≥ 0,1 của tệp THẬT** natvi / naten gốc, cùng ngôn ngữ (vi bỏ VSS), **fold khác** fold của tệp. Khác bg ở một điểm: tập tham chiếu là đỉnh ≥ 0,1 (nơi phép gộp có tác dụng) thay vì mọi ứng viên > 2e-4, vì chỉ đỉnh ≥ 0,1 có điểm H2. Trọng số 0,5 và cổng p nền ≥ 0,1 **cố định, không dò**.
4. **Bộ học, theo từng bộ:**
   - **GIỮ**: `p4_dd_tepdai_vi`, `p4_dd_tepdai_en`, `p4_dd_tepdai_en_earn` (kiem_bo ĐẠT); `p4_cao_vi_dai`; `p4_cao_vi_hoithoai{,_dz,_ngoaile,_ngoaile_dz}`; `p4_cao_en_dai{,_d5}` (README: «bộ phát triển, không phải tập chấm»); `p4_hoc_tepdai_vi` (cào, đã loại kênh của tập chấm longvi / longen / tepdai_dev).
   - **BỎ `p4_hn_vi`**: đây là bộ gộp của chính các tập chấm `p4_that_ngoai_{cvvi,datahive,yodas2,vlsp,fosd,vlsp2,fosd2}`. README của nó nói: học trên nó thì không còn dùng các tập đó đo vu oan ngoài đời được nữa, mà cổng thực tế của H2 cần đúng phép đo ấy.
   - **BỎ** `p4_hoc_{kenh,bien,r4,khop,ft3,vangsau}`: sinh từ tệp natvi / naten, nên phá OOF.
   - **BỎ** `p4_hoc_am_mien` (EDACC / VoxPopuli = cùng kho và kênh với naten) và `p4_hoc_am_ngoai` (CV / FOSD / VLSP = cùng kho với tập chấm `that_ngoai`).
   - Mọi bộ còn lại không có `nguyen_ban` dùng được.
5. **Trần 30 h / ngôn ngữ.** Tệp được xoay vòng theo người: tệp thứ 1 của mọi người trước, rồi tệp thứ 2, … RAM âm thanh ≈ 7 GB fp16.
6. **Bước 0 cần thêm điểm ft trên catlang_A / suatay_*.** Hai bộ này chưa có điểm ft dày. Job cổng 0 chấm ft dày (LoRA FTBE seed 0, `n1116_ssl_ft/m_f<fold>.pt`, mô hình chọn theo fold người) bằng `ssl_ft.day`, mô hình được symlink sang cache riêng. Không ghi vào cache lane khác.

### 0.4 Rủi ro đã biết (không chặn)

- **Luật «không dùng nội dung lời».** Tầng 12–18 của w2v-BERT mang thông tin ngữ âm / từ. Một đầu so sánh «có phải tiếp nối không» có thể học một phần liên tục ngữ nghĩa / cú pháp. Đầu ra chỉ là một điểm chồng lên cột xoá (không giải mã lời), nhưng P0 cần biết điều này nếu H2 qua cổng. Đo được bằng phép thử đảo: cùng cặp cửa đã khử nội dung, ví dụ lọc thông thấp < 300 Hz. Việc này chưa làm.
- **Bão hoà fp16.** Cột 1 được ghi fp16 như bản tham chiếu `h6ftbe3`. Cộng logit có thể đẩy vài đỉnh lên 1,0 và gây hoà ở đuôi (bài học de_cu_ft). Không nén thêm, để giữ so sánh 1-1 với tham chiếu.
- **Trùng thông tin với FTBE.** Chính bước 0 đo điều này (ρ).

---

## 1. Dữ liệu học (`9w2_00_ds` → `cache/n1118_h2/ds_kiem.md`)

Job chạy xong 18/11 ~20:05, rc 0.

**Kiểm trùng.** Đối chiếu với 27 tập CHỈ CHẤM / natvi / naten: amilong, naten, natvi, p4_catlang_A/B, p4_dieukien{,_kenh,_loc,_smoke}, p4_hn_vi, p4_suatay_{claude,mophong,mp}, p4_tachkenh, p4_tepdai_dev_{vi,en}, p4_that_ngoai_* (9), p4_vangtruoc, p4_xoakhop_mophong.
- **Khoá so:** `person`, `speaker`, `channel_id`, `recording`, `url`, `nhom_nguoi`, `nhom_kenh`, cộng realpath của wav.
- **Luật:** tệp trùng ở bất kỳ khoá nào thì BỎ tệp đó, không bỏ cả bộ.
- **Bỏ thêm:** lockbox (`v6.common.is_lockbox`, gồm người en crc32 lẻ) và `meta.tam_loai`.

| bộ | nguyen_ban | lockbox | tam_loai | trùng khoá | trùng wav | giữ | giờ | người / kênh |
|---|---|---|---|---|---|---|---|---|
| p4_dd_tepdai_vi | 214 | 0 | 0 | 0 | 0 | 214 | 17,96 | 88 |
| p4_dd_tepdai_en | 266 | 139 | 0 | 0 | 0 | 127 | 11,78 | 48 |
| p4_dd_tepdai_en_earn | 42 | 10 | 0 | 0 | 0 | 32 | 4,03 | 11 |
| p4_cao_vi_dai | 94 | 0 | 40 | **49** | 0 | 5 | 0,45 | 5 |
| p4_cao_vi_hoithoai | 51 | 0 | 15 | 10 | 0 | 26 | 1,09 | 15 |
| p4_cao_vi_hoithoai_dz | 50 | 0 | 5 | 9 | 0 | 36 | 1,68 | 17 |
| p4_cao_vi_hoithoai_ngoaile | 62 | 0 | 10 | 0 | 0 | 52 | 2,83 | 25 |
| p4_cao_vi_hoithoai_ngoaile_dz | 72 | 0 | 12 | 0 | 0 | 60 | 3,15 | 28 |
| p4_hoc_tepdai_vi | 60 | 0 | 0 | 0 | 0 | 60 | 1,11 | 8 |
| p4_cao_en_dai | 606 | 316 | 5 | 43 | 0 | 242 | 19,55 | 242 |
| p4_cao_en_dai_d5 | 54 | 23 | 28 | 0 | 0 | 3 | 0,23 | 3 |

Sau trần 30 h / ngôn ngữ (xoay vòng theo người), chia val nội bộ theo người (crc32 % 12 == 0):
- **vi:** học 425 tệp / **26,33 h / 142 kênh**; val 28 tệp / 1,95 h / 10 kênh. Tổng 28,3 h, chưa chạm trần.
- **en:** học 299 tệp / **26,08 h / 257 người**; val 51 tệp / 3,99 h / 47 người. Tổng 30,1 h, đã cắt ở trần.

Kết quả: không tệp học nào trùng người / kênh / bản ghi / wav với natvi, naten hay tập chấm, nên điểm H2 trên các bộ đó là OOF. 111 tệp trùng khoá (49 của `p4_cao_vi_dai`, 19 của `hoithoai`, 43 của `p4_cao_en_dai`) đã bị bỏ.

Chi tiết: `experts/P4/cache/n1118_h2/ds_kiem.md`; danh sách tệp: `ds.json`.

---

## 2. Cổng 0 (đặt TRƯỚC, job `9w2_11_cong0`)

**Điểm chấm** (một mô hình H2 seed 0):
- **dương** = mốc xoá thật (`joints2(meta)[1]`) của tệp có xoá;
- **âm** = tâm khoảng lặng ≥ 0,1 s **cùng tệp**, cách mọi biên sửa (start / end / joint) ≥ 1 s và cách mép tệp ≥ 0,6 s.

Chấm trên các bộ: `p4_catlang_A` (dev, chỉ chấm; bỏ lockbox) · natvi / naten gốc có mốc xoá (OOF) · `p4_suatay_{claude,mophong,mp}` (chỉ chấm, chỉ báo).

**ρ** = Spearman(H2, ft) trên các mốc xoá, với ft = max ±2 khung của điểm dày LoRA FTBE seed 0 (OOF theo fold người).

**QUA** nếu ở ÍT NHẤT MỘT bộ vi trong {`p4_catlang_A` vi, natvi vi **không VSS**}: **AUC H2 ≥ 0,75 VÀ ρ < 0,6**, cả hai đo trên cùng bộ đó.
- Báo thêm, ngoài cổng: vi có VSS, en, suatay_*, AUC của ft cùng điểm.
- TRƯỢT ⇒ `cache/n1118_h2/TRUOT0`; mọi job sau tự bỏ (dòng đầu thân job) và `9w2_15_cong` ghi `TRUOT` để chuỗi xác nhận cũng bỏ.

Số điểm dự kiến (đếm CPU trước khi chạy, lockbox đã bỏ):

| bộ | ngôn ngữ | tệp | mốc xoá | chỗ ngắt tự nhiên |
|---|---|---|---|---|
| catlang_A | vi | 40 | 40 | 239 |
| catlang_A | en | 32 | 32 | 98 |
| suatay_claude | vi / en | 26 / 20 | 25 / 20 | 107 / 46 |
| suatay_mp | vi / en | 32 / 14 | 55 / 24 | 2 828 / 728 |

## 3. Cổng cuối (đặt TRƯỚC; so FBGME3_FTBE3, TB 3 nền)

**Arm `H2BE3`:**
- cột 0 = `fbgme3_<s>`;
- cột 1 = `h6ftbe3_<s>`, trong đó tại mỗi đỉnh có p nền ≥ 0,1 thay bằng p = σ(lg p + 0,5·z(H2)), hai khung kề theo cùng tỉ lệ (`score.gop`);
- chạy `ghep_thu --f03 0.005 --freg 0.005 --fh 0.0025`, rồi `tc.py --thuoc cuoi`.

**Thước cuối** — QUA khi **tất cả** các điều kiện sau đúng:
1. **7b vi TB ≥ +0,02 HOẶC 7b en TB ≥ +0,02.**
2. Lãi 7b dương ở ≥ 2/3 nền, xét ở ngôn ngữ đạt +0,02.
3. 7a vi TB ≥ −0,005.
4. Vu oan natvi: vg vi và v03 vi, tổng 3 nền, mỗi cái ≤ +1.

**Bộ thực tế** (`bao_kv.py` qua `v18.tt_bang`; τ vi bỏ VSS; nền vft4v; cột 0 FBGE; cột 1 FTBE seed 0; H2 gộp cùng công thức trên đúng cột 1 của tham chiếu `FBGE_FTBE`) — 18 bộ như `9u_03_dcf_tt`:
5. Không ô nào tụt > 2 điểm % **và** > 1 tệp (ô vu oan: tăng).
6. Vu oan tệp thật ngoài (`p4_that_ngoai_*`, `p4_tepdai_dev_*`; vi + en) không tăng > 1 tệp ở **bất kỳ bộ nào**.

**Đính chính 18/11 21:55 (Long, qua điều phối; CONTEXT #351 bản sửa): KHÔNG có bước xác nhận seed.** Chỉ chạy seed 0. Cổng 0 + cổng cuối ở trên (kể cả bộ thực tế) CHÍNH là cổng nhận: qua thì lấy.
Các job xác nhận đã viết sẵn (`9w2_21..26`, seed 1 / 2, `H2BE3X` / `H2S1` / `H2S2`) được chuyển sang `experts/P4/dem/hang/hoan/` (không xoá; ghi chú `hoan/GHI_CHU_h2.txt`). Mã `cong` vẫn nhận thêm arm seed đơn nếu sau này cần.

---

## 4. Chuỗi job (`experts/P4/dem/hang/`)

| job | hàng | GPU khai | DEP | việc | ra |
|---|---|---|---|---|---|
| `9w2_00_ds` | cho | 0 | — | danh sách tệp học + kiểm trùng | `cache/n1118_h2/ds.json`, `ds_kiem.md` |
| `9w2_01_diem` | cho | 0 | — | đỉnh cột 1 ≥ 0,1 cần chấm | `cache/n1118_h2/diem.pkl` |
| `9w2_02_smoke` | cho | 5000 | 00 + 01 xong | học 30 bước / 40 tệp (ck + val) → cham0 3 tệp / bộ → chấm 3 000 điểm (tag `_smoke`) | log; `dem/N1118_H2_B0_smoke.md` |
| `9w2_03_smoke_cpu` | cho | 0 | — | gop (điểm H2 giả) → tt 1 bộ (catlang_B) → cong (thử với arm có sẵn DCFo0) | `dem/N1118_H2_TT_smoke.md`, `N1118_H2_CONG_smoke.md` |
| `9w2_10_hoc_s0` | cho | 5000 | 02 xong | học seed 0, 8 000 bước | `cache/n1118_h2/m_s0.pt` |
| `9w2_11_cong0` | cho | 2500 | 10 xong | **cổng 0** | **`dem/N1118_H2_B0.md`**, `QUA0` / `TRUOT0` |
| `9w2_12_cham_s0` | cho | 2500 | QUA0 ∨ TRUOT0, 01 xong | chấm H2 tại mọi đỉnh (bỏ nếu TRUOT0) | `h2_s0.pkl` |
| `9w2_13_gop_tc` | cho | 0 | 12 xong | gop 3 nền → ghep_thu × 3 → tc | `oof/h2be3_<s>.pkl`, `gt_p4_h2be3_<s>_ns005`, `dem/N1118_H2_TC_tc.md` |
| `9w2_14_tt` | cho | 0 | 12 xong | bao_kv 18 bộ + cổng thực tế | **`dem/N1118_H2_THUC_TE.md`**, `CONG_tt.json` |
| `9w2_15_cong` | cho | 0 | 13 + 14 xong | **cổng cuối sàng lọc** (TRUOT0 → ghi TRUOT) | **`dem/N1118_H2_TC.md`**, `QUA` / `TRUOT` |
| `9w2_21..26` | **hoan/** | — | — | xác nhận seed 1 / 2: HOÃN theo đính chính 18/11 21:55 | — |

(`cache/` = `experts/P4/cache/n1118_h2/`, `dem/` = `experts/P4/dem/`. Hàng đợi đổi 18/11 tối: `cho/` = cuda0 `hang_doi_1811p.sh`, `cho1/` = cuda1 `hang_doi_1811g1e.sh`; điều phối đã chuyển mọi job GPU H2 sang `cho/`.)

## 5. Lệnh chạy tay (từ gốc kho)

```
PY=".venv/bin/python -X utf8 -B -W ignore"; F=experts/P4/n1118/h2_lien_mach/h2.py
CUDA_VISIBLE_DEVICES= $PY $F selftest
$PY $F ds ; $PY $F diem
$PY $F hoc --seed 0 [--steps 8000 --G 16]            # GPU; tiep tu tu ck_s0.pt neu co
$PY $F cham0 --seed 0 --md experts/P4/dem/N1118_H2_B0.md
$PY $F cham --seed 0 ; $PY $F gop --seeds 0 --ra h2be3
$PY $F tt --seeds 0 --md experts/P4/dem/N1118_H2_THUC_TE.md
$PY $F cong --arms "H2BE3=gt_p4_h2be3_{s}_ns005" --md experts/P4/dem/N1118_H2_TC.md --md_tt experts/P4/dem/N1118_H2_THUC_TE.md
```

Job lỗi (vào `hang/loi/`): đọc log, sửa, chép job về `cho/` hoặc `cho1/`. Các job sau chờ `xong/`. `hoc` tiếp tục từ checkpoint.

## 6. Smoke (đo thật)

- `9w2_03_smoke_cpu` (CPU, điểm H2 GIẢ ngẫu nhiên `h2_s0_fake.pkl`, chỉ thử mã): **rc 0**, 20:18–20:47.
  - `gop` 3 nền chạy trọn: ~2 660–2 730 tệp đổi cột 1 / nền; hằng số z fold 0: vi sv 4,7–5,3, en sv 8,3–8,9.
  - `tt` (bao_kv, 1 bộ catlang_B + mức gốc natvi) ra bảng + cổng thực tế.
  - `cong` (thử với arm có sẵn DCFo0) đọc cache tc + json tt và ghi QUA / TRUOT đúng.
  - Ghi chú: với điểm nhiễu, xoá natvi vi tụt 38 % → 31 % (thang z lớn: 0,5·sv ≈ 2,4–4,4 logit tại p99 H2). Phép gộp nhạy, nên cổng 7a / vu oan có tác dụng thật.
- `9w2_02_smoke` (GPU): **CHỜ.** Job đã được phát trên cuda0 lúc ~21:4x (log: `nap am: hoc 40 tep 3.08 h, 6549 khoang lang`). Điều phối tự kiểm log `experts/P4/dem/hang/log/9w2_02_smoke.log`: VRAM đỉnh, s/bước, cham0 / cham chạy trọn.
  - Đã đo được phần HỌC (bước 1 của smoke): 30 bước trọn, checkpoint ở bước 20 cùng val chạy được, **VRAM đỉnh 4 325 MiB allocated / 4 596 MiB reserved**. Từ bước 3 trở đi ≈ 0,4 s / bước, tức 8 000 bước ≈ 55–70 phút, cộng thời gian nạp 56 h âm. Val AUC sau 30 bước là 0,56: mới chỉ là phép thử mã, chưa nói gì về chất lượng.
  - ⇒ `# GPU: 5000` của `9w2_10_hoc_s0` là ĐÚNG (reserved + 300 ≈ 4 900). **Không** hạ xuống ≤ 3 600 được; H2 chỉ chạy cạnh W8 khi cuda0 còn đủ chỗ.
  - `cham0` / `cham` (suy luận) chưa có số đo lúc ghi BAO, nên `11` / `12` giữ khai 2500. Nếu log smoke cho reserved + 300 khác số này, điều phối sửa theo log.


**[điều phối 18/11 21:50]** `9w2_02_smoke` lần 1 CHẾT ở `cham0` → `ft_day`: `ModuleNotFoundError: ssl_ft` (thiếu `sys.path` tới `experts/P4/n1116/ssl_ft`). Phần học chạy trọn (VRAM đỉnh 4 325 / reserved 4 596 MiB). Đã thêm `sys.path.insert` trong `ft_day` (h2.py dòng 373), xếp lại smoke vào `cho/`; log cũ `hang/log/9w2_02_smoke.loi1.log`.

**[điều phối 18/11 22:00]** smoke lần 2 CHẾT ở `ft_day` → `ssl_lon.nap_bb`: «Can't load feature extractor facebook/w2v-bert-2.0» vì `ssl_lon.HUB` chốt từ HF_HOME lúc import, mà ssl_lon được import lần đầu SAU khi v6 setup_env ghi đè HF_HOME. Sửa: import `ssl_lon` ở đầu `h2.py` (ngay sau `common`), đã kiểm HUB đúng. Xếp lại smoke; log cũ `hang/log/9w2_02_smoke.loi2.log`.
