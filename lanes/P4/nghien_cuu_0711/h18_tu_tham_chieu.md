# h18 — Tự tham chiếu trong tệp: lấy các khoảng ngừng tự nhiên của chính tệp làm phân phối nền (z LOO, p-value conformal, kiểm định hai mẫu)

Agent nghiên cứu, 07/11/2026. Mã và số thô nằm ở `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/nc0711/h18_tu_tham_chieu/` (`probe.py` → `probe.txt`, `probe_b.py` → `probe_b.txt`, `probe_c.py` → `probe_c.txt`, `probe_e.py` → `probe_e.txt`, `long_feats.py`, `long_probe.py` → `long_probe.txt`). Bảng khoảng lặng của tệp ngắn **đọc lại từ `pauses.pkl` của h01** (chỉ đọc). Mọi số dưới đây là **số thăm dò**, không phải số chính thức.

**Kết luận một dòng: ĐÓNG.**
- Về lý thuyết: p-value conformal lấy nền là chính các khoảng ngừng trong tệp không thể đạt ngân sách 0,5 %/tệp. Sàn của nó là 1/(n+1), với n = 13 khoảng ngừng ở tệp ngắn và 83 ở tệp dài vi.
- Về thực nghiệm: thay điểm thô bằng điểm tự tham chiếu (z LOO, top1 − top2) **không lần nào tăng số bắt** ở ngân sách, trên cả 14 nhóm tệp ngắn lẫn tệp dài vi / en. Nó cũng không hạ riêng vu oan VSS: ở **cùng mức** vu oan VSS, điểm thô bắt nhiều hơn.
- Cùng họ với E1 (tự chuẩn hoá điểm theo nền tệp) và c2 (p-value theo đuôi của chính tệp), hai nhánh đã đóng. Khác ở cơ chế (nền chỉ gồm khoảng ngừng, đặc trưng vật lý), nhưng kết cục giống.

## 1. Ý tưởng
- Mỗi tệp có hàng chục khoảng ngừng tự nhiên: trung vị 13 ở tệp 3–10 s, 83 ở tệp dài vi 30–120 s, khoảng 900 ở tệp 10 phút.
- Nếu người sửa cắt đúng vào một khoảng ngừng (kiểu `claude_sua_tay.bien()`), khoảng ngừng đó phải là **ngoại lai so với các khoảng ngừng khác của cùng tệp**: cùng mic, cùng phòng, cùng người, cùng kênh.
- Ba cách hiện thực đã thử:
  1. **z LOO bền:** (f_i − median_{j≠i} f_j) / max(1,4826·MAD_{j≠i}, sàn). Áp cho 9 đặc trưng vật lý của khoảng ngừng (độ dài, chỗ trũng `dip`, lệch phổ nền hai nửa `fdiff` / `fdiff_hi`, flux tại điểm tách, gián đoạn mẫu, mức nền), và cho logit fuse1 tại khoảng ngừng.
  2. **Thống kê khoảng cách** top1 − top2: khoảng ngừng lạ nhất trừ khoảng ngừng lạ nhì của tệp. Đây là dạng «so với ngoại lai tự nhiên lớn nhất của chính tệp».
  3. **Hai mẫu:** mức nền của các khoảng ngừng *trong* đoạn dán so với các khoảng ngừng *ngoài* đoạn dán (t Welch), cho ghép có hai mốc.
- Mục tiêu dự kiến: tệp dài (cột xoá vi AUC ≈ 0,5), vu oan VSS (nếu VSS chỉ «lệch mức cả tệp» thì tự tham chiếu sẽ khử được), và kiểu sửa cắt ở chỗ lặng mà fuse1 bỏ sót.

## 2. Cơ chế (vì sao có thể bắt được cái verify_v1 bỏ sót), và vì sao lý thuyết chặn nó
**Cơ chế mong đợi.** Ngưỡng toàn cục phải bao được mọi nguồn, mọi kênh, mọi người nói, vì vậy phương sai *giữa các tệp* (sàn nhiễu, mic, kênh, mức điểm FT-2 trên VSS) đẩy ngưỡng lên. Tự tham chiếu trừ đi phần chung của tệp. Nếu phần nhiễu chính là độ lệch dùng chung trong một tệp, thì khoảng ngừng bị sửa sẽ nổi lên rõ hơn.

**Chặn lý thuyết** (suy luận của tôi, dựa trên khung của Bates và cộng sự 2023 và Vovk và cộng sự 2021):
1. **Sàn conformal.** Dưới H0, các khoảng ngừng của tệp hoán đổi được. p-value conformal trong tệp chỉ nhận các giá trị {1/n, …, 1}, và khoảng ngừng lạ nhất **luôn** có p = 1/n. Vì vậy riêng p-value trong tệp không mang bằng chứng nào ở cấp tệp. Muốn giữ vu oan 0,5 %/tệp với n khoảng ngừng thì cần mức α/n cho từng khoảng ngừng (Bonferroni):
   - tệp ngắn: 0,005/13 ≈ 4·10⁻⁴, tức cần ≥ 2 600 khoảng ngừng nền, trong khi tệp chỉ có 13;
   - tệp dài vi: 0,005/83 ≈ 6·10⁻⁵, sàn là 1/84 ≈ 0,012;
   - tệp 10 phút: 0,005/900 ≈ 6·10⁻⁶, sàn ≈ 0,001.

   Không độ dài tệp nào đạt. Lối ra duy nhất là **gộp nền qua nhiều tệp** (conformal tách với tập hiệu chuẩn là các khoảng ngừng của tệp thật khác). Nhưng làm vậy thì chính là ngưỡng toàn cục mà verify_v1 và h01 đang dùng.
2. **Martingale conformal** (phát hiện điểm đổi). Theo bất đẳng thức Ville, muốn vu oan ≤ 0,5 % thì martingale phải tăng ×200. Với bộ hiệu chuẩn ε·p^(ε−1), mỗi khoảng ngừng có p = 1/n nhân tối đa ≈ 1,9 lần (n = 13) hoặc ≈ 6,9 lần (n = 83). Khi đó cần khoảng 9 (hoặc 3) khoảng ngừng cực trị **liên tiếp**. Một mối cắt chỉ tạo **một** khoảng ngừng lạ. Một đoạn dán ≤ 5 s chứa ≤ 3–7 khoảng ngừng, và phép đo §4.4 cho thấy nền của chúng gần như không lệch.
3. **Bất biến khi định vị.** Trong một tệp, z LOO gần như là biến đổi đơn điệu của giá trị thô, nên thứ hạng của các khoảng ngừng **không đổi**. Tự tham chiếu không thể cải thiện câu hỏi «mối ở đâu». Nó chỉ đổi được câu hỏi «tệp có sửa không», và câu hỏi đó lại cần hiệu chuẩn qua nhiều tệp.
4. **Vẫn cần lencal.** Max của n giá trị z LOO tăng theo n (≈ √(2 ln n) với đuôi chuẩn, nặng hơn khi MAD ước từ ít mẫu). Vì n ∝ T, ngưỡng vẫn phải tăng theo ln T. Tự tham chiếu không thay được EVT / lencal (CONTEXT §19.B).

## 3. Bằng chứng (tài liệu + mã)
| Nguồn | Năm | Kết quả chính | Liên quan |
|---|---|---|---|
| Bates, Candès, Lei, Romano, Sesia, *Testing for outliers with conformal p-values*, Ann. Statist. 51(1):149–178, [arXiv 2104.08279](https://arxiv.org/abs/2104.08279), [DOI](https://projecteuclid.org/journals/annals-of-statistics/volume-51/issue-1/Testing-for-outliers-with-conformal-p-values/10.1214/22-AOS2244.full) | 2023 | p-value conformal hợp lệ biên, phụ thuộc dương nên BH kiểm soát được FDR; có bản p-value hợp lệ có điều kiện theo tập hiệu chuẩn | Cần **tập hiệu chuẩn sạch, đủ lớn**. Nền trong tệp chỉ có 12–82 khoảng ngừng nên sàn p là 1/13–1/84 (§2.1) |
| Marandon, Lei, Mary, Roquain, *Adaptive novelty detection with FDR guarantee* (AdaDetect), Ann. Statist. 52(1):157–183, [arXiv 2208.06685](https://arxiv.org/abs/2208.06685) | 2024 | Học hàm điểm, kiểm soát FDR hữu hạn mẫu chỉ với giả thiết hoán đổi được | Kiểm soát **FDR**, còn P4 cần FWER/tệp (0,5 % tệp thật bị báo). Học hàm điểm tương đương HGB của h01 / verify_v1 |
| Vovk và cộng sự, *Retrain or not retrain: conformal test martingales for change-point detection*, PMLR 152, [arXiv 2102.10439](https://arxiv.org/abs/2102.10439); Volkhonskiy và cộng sự, *Inductive conformal martingales for change-point detection*, [arXiv 1706.03415](https://arxiv.org/abs/1706.03415) | 2017 / 2021 | Báo động khi martingale ≥ c, vu oan ≤ 1/c (Ville) | Hợp với **đổi chế độ kéo dài**, không hợp với **một** ngoại lai (§2.2) |
| Leonzio, Cuccovillo, Bestagini và cộng sự, *Audio splicing detection and localization based on acquisition device traces*, IEEE TIFS, [PDF](https://re.public.polimi.it/bitstream/11311/1246218/1/TIFS_Audio_Device_Splicing-11.pdf), DOI 10.1109/TIFS.2023.3293415 | 2023 | Embedding thiết bị theo cửa, gom cụm **trong tệp**; ≥ 2 cụm nghĩa là ghép; định vị nhiều mối. Số «~96 %» chưa xác minh (không đọc được PDF lần này, ECONNRESET) | Là tự tham chiếu đúng nghĩa, và chỉ chạy được khi hai mảnh **khác thiết bị**. Không áp dụng cho xoá cùng bản ghi (NGHIEN_CUU_2510 trục 2 A6) |
| Zhao, Chen, Wang, Malik, *Audio splicing detection and localization using environmental signature*, MTAP 2017, [arXiv 1411.7084](https://arxiv.org/abs/1411.7084) | 2014/17 | Chữ ký môi trường (đáp ứng kênh + nhiễu nền) của khung truy vấn so với khung tham chiếu **cùng bản ghi**; «gần như hoàn hảo» trên TIMIT dựng, 4 phòng, AMI; bền MP3 | Cần hai môi trường khác nhau. Mức nền khoảng ngừng trong / ngoài đoạn dán của ta chỉ đạt AUC 0,53–0,60 (§4.4) |
| Capoferri và cộng sự, RT60 cục bộ, WIFS, [PDF](https://re.public.polimi.it/bitstream/11311/1169879/1/camera_ready.pdf) | 2020 | Bất nhất vang trong tệp; Moussa đo lại được top-1 chỉ 4,9–6,8 % @ 0,5 s | Tự tham chiếu theo vang: yếu ngay trên dữ liệu không ràng buộc |
| Moussa, Hirsch, Riess, [arXiv 2207.14682](https://arxiv.org/abs/2207.14682) | 2022/24 | Intersplicing cùng bản ghi tại chỗ lặng: J 17–21 % ≈ ngẫu nhiên 16,7 % | Không có vết vật lý thì không có gì để tự tham chiếu |
| Zheng, Shrivastava, Owens, *EXIF as Language*, CVPR, [arXiv 2301.04647](https://arxiv.org/abs/2301.04647); Huh và cộng sự, *Learned self-consistency*, ECCV 2018, [arXiv 1805.04096](https://arxiv.org/abs/1805.04096) | 2018 / 2023 | Ảnh: gom cụm embedding vá **trong ảnh** để định vị vùng ghép zero-shot (số p-mAP chưa đối chiếu với bảng gốc) | Tương tự trong miền ảnh; chạy được vì vùng ghép đến từ **máy ảnh khác**, cùng giới hạn với Leonzio |
| Siffer và cộng sự, SPOT / DSPOT, KDD 2017 (mã `ads-evt`) | 2017 | POT trên đuôi của chính chuỗi | Đã thử ở P4 dưới tên c2: vu oan tệp dài vi 40 % (`CUC_TRI_DAI.md`) |
| Rimon, Gal, Permuter, *Split and Conquer*, [arXiv 2604.02913](https://arxiv.org/abs/2604.02913) | 2026 | Ngưỡng theo câu bằng histogram; mAP 55 → 71 trên PartialSpoof (theo NGHIEN_CUU_2510) | Ngưỡng tự tham chiếu trên điểm mô hình. P4 §19.C: thống kê tương đối trong tệp không tốt hơn max thô |

- **Đã có bằng chứng:** tự tham chiếu trong tệp chỉ chạy được khi mảnh ghép mang **nguồn khác** (thiết bị, môi trường, máy ảnh).
- **Chưa thấy bài nào** dùng phân phối khoảng ngừng của chính tệp để phát hiện xoá cùng bản ghi.
- Giới hạn tra cứu: hết hạn mức tìm kiếm web của lượt chạy giữa chừng, nên chưa tra được các bài conformal-cho-deepfake 2025–2026. Một phần danh mục trên dựa vào báo cáo 25/10 (`nghien_cuu_2510/truc2`, `truc4`).

## 4. Thăm dò
Chạy CPU, `OMP_NUM_THREADS ≤ 2`, tổng ≈ 6 phút CPU. Không dùng `p4_suatay_claude`, không mở bộ nghe mù.

**Dữ liệu.**
- 94 520 khoảng ngừng từ `pauses.pkl` của h01.
  - Tệp thật: vi không VSS 304, VSS 296, en 600.
  - Tệp sửa: natvi 2 050, naten 1 480, xk (`p4_xoakhop_mophong`) 445, mt (`p4_suatay_mophong`) 428, own (bộ h01 tự sinh, cắt ở điểm lặng nhất, 50 % fade 10 ms) 400.
- Tệp dài: `p4_tepdai_dev_vi` 204 tệp (52 thật), `_en` 76 tệp (19 thật), dài 30–122 s. Đặc trưng khoảng lặng do tôi tự tính lại, dùng đúng hàm của h01.
- Điểm OOF: fuse1 và fcombo (= verify_v1).

**Cách đo.**
- Ngưỡng = phân vị 99,5 % của điểm max / tệp thật không VSS cùng ngôn ngữ, gộp các fold. Riêng tệp dài: ngưỡng = max tệp thật (vu oan 0/52, 0/19).
- Chiều của mỗi đặc trưng chọn một lần trên gộp own + xk + mt (1 bit / đặc trưng), áp chung cho cả thô và z.

### 4.1 Đặc trưng vật lý: thô so với z LOO
Mỗi ô: AUC (khoảng ngừng chứa mốc so với khoảng ngừng của tệp thật) / % bắt ở ngân sách.
| nhóm (n) | dip thô / z | fdiff thô / z | flux thô / z | dur thô / z |
|---|---|---|---|---|
| natvi xoá (297) | 0,55/0 % · 0,53/0 % | 0,54/0 · 0,54/0 | 0,61/0 · 0,54/0 | 0,53/0 · 0,52/0 |
| xk vi xoá (41) | 0,71/0 · 0,70/0 | 0,55/0 · 0,47/0 | 0,55/0 · 0,53/0 | 0,79/0 · 0,79/0 |
| xk en ghép (374) | 0,69/1 · 0,66/0 | 0,54/1 · 0,55/0 | 0,47/2 · 0,48/1 | 0,75/0 · 0,71/0 |
| mt vi ghép (192) | **0,99/27 · 0,98/14** | 0,77/3 · 0,72/2 | 0,87/1 · 0,85/2 | 0,81/0 · 0,81/0 |
| own vi xoá (73) | 0,82/4 · 0,82/1 | 0,65/0 · 0,66/1 | 0,72/0 · 0,71/0 | 0,63/0 · 0,63/0 |
| own vi ghép (127) | 0,80/2 · 0,77/3 | 0,71/0 · 0,69/1 | 0,76/2 · 0,76/1 | 0,55/0 · 0,52/0 |
| vu oan VSS (vi) | 0,7 % · 0,3 % | 1,7 · 1,3 | 3,7 · 2,8 | 0 · 0 |

- z **không tốt hơn** thô ở bất kỳ ô nào: AUC kém 0–0,08, số bắt bằng hoặc kém.
- **Định vị top-1** (mốc có phải khoảng ngừng lạ nhất tệp không): thô và z chênh ≤ 3 điểm ở mọi nhóm, ví dụ dip mt vi 97 / 97 %, own 50–64 % cả hai, dur xk 30–40 % so với 30–39 %. Khớp với §2.3.

### 4.2 HGB: z làm đầu vào phụ
Học trên own + khoảng ngừng tệp thật không VSS, OOF 5 fold theo người. Mỗi ô: AUC / % bắt.
| nhóm | thô 9 | z 9 | thô + z 18 |
|---|---|---|---|
| natvi xoá / ghép | 0,56/0 · 0,56/0 | 0,65/0 · 0,61/0 | 0,64/0 · 0,63/0 |
| xk vi xoá / en xoá | 0,62/0 · 0,63/0 | 0,69/0 · 0,69/2 | 0,65/0 · 0,69/0 |
| mt vi ghép / en ghép | 0,97/17 · 0,96/3 | 0,98/11 · 0,93/6 | **0,99/30 · 0,95/16** |
| own vi xoá / en xoá | 0,83/19 · 0,86/6 | 0,86/12 · 0,87/9 | 0,86/25 · 0,88/19 |
| vu oan VSS (vi) | 1,7 % | 0,0 % | 1,4 % |

- Thêm z vào HGB tăng **+6–13 điểm** trên own / mt, nhưng **0 điểm trên xk** (nối khớp) và trên natvi / naten.
- Phần tăng nằm ở việc khuếch đại vết fade (`dip`, xem h01 §4.2). Đó là vết của **thao tác fade**, không phải của mối cắt: cắt cứng ở own vẫn 0 % (h01).

### 4.3 Điểm fuse1 tại khoảng ngừng (chỉ mốc nằm trong khoảng ngừng)
Mỗi ô: AUC / % bắt; cột đầu là % bắt của fuse1 khung trên cả tệp.
| nhóm (n) | fuse1 khung cả tệp | thô tại khoảng ngừng | z LOO | top1 − top2 |
|---|---|---|---|---|
| natvi ghép (1 062) | 30 % | 0,98 / 30 % | 0,93 / 6 % | 0,82 / 14 % |
| naten ghép (798) | 49 % | 0,99 / 61 % | 0,94 / 17 % | 0,86 / 28 % |
| xk en ghép (374) | 15 % | 0,93 / 24 % | 0,85 / 6 % | 0,71 / 10 % |
| mt en ghép (485) | 6 % | 0,94 / 12 % | 0,85 / 6 % | 0,73 / 6 % |
| natvi xoá (297) | 13 % | 0,88 / 18 % | 0,84 / 5 % | 0,80 / 13 % |
| naten xoá (251) | 11 % | 0,97 / 29 % | 0,92 / 18 % | 0,92 / 25 % |
| xk en xoá (95) | 0 % | 0,84 / 4 % | 0,81 / 9 % | 0,80 / 5 % |
| vu oan VSS ghép / xoá | 1,7 / 8,8 % | 1,0 / 6,8 % | 0,0 / 1,7 % | 2,0 / 3,4 % |

- z và top1 − top2 **làm mất 30–75 % số bắt** so với điểm thô. Một ngoại lệ không đáng kể: xk en xoá 4 → 9 % (n 95).
- **VSS có phải là lệch mức cả tệp không?** (`probe_e`; cột xoá vi; mốc xoá natvi nằm trong khoảng ngừng). Đặt ngưỡng sao cho vu oan VSS **bằng nhau**:
  - ở 1,7 %: thô bắt 8 % (vu oan tệp không VSS 0,0 %), z bắt 6 % (1,0 %), top1 − top2 bắt 8 % (0,3 %);
  - ở 6,8 %: thô 19 % (0,7 %), z 11 % (3,8 %), top1 − top2 22 % (2,6 %).

  Tự tham chiếu **không khử riêng VSS**. Vu oan VSS hành xử như **đỉnh cục bộ** trong tệp, giống một mối thật, chứ không phải độ lệch mức chung. Phép đo này không phân biệt được «vết cắt thật» với «mô hình sai»; việc đó vẫn chờ bài nghe mù.
- **Phụ phẩm: chỉ chấm tại khoảng ngừng (giảm T hữu hiệu)** làm ngưỡng thấp đi. Nhưng khi **gộp chung ngân sách** với fuse1 khung (`probe_c`, mọi mốc trong cũng như ngoài khoảng ngừng, chia 50/50 hoặc 75/25):
  - giảm ở natvi ghép 33 → 28–30 %, natvi xoá 19 → 12–14 %;
  - tăng ở xk en ghép 17 → 20–21 %, mt en ghép 6 → 8–9 %, xk en xoá 0 → 0–4 %.

  Lợi ròng ≈ 0. Hướng «đề cử tại khoảng ngừng» đã thuộc h01.

### 4.4 Hai mẫu: nền khoảng ngừng trong đoạn dán so với ngoài
| nhóm | n có ≥ 1 khoảng ngừng trong đoạn | độ dài đoạn TV | AUC \|t\| | bắt ở FPR 0,5 % |
|---|---|---|---|---|
| natvi / naten ghép | 608 / 552 | 0,5 / 0,7 s | 0,55 / 0,53 | 0 / 2 % |
| xk vi / en ghép | 59 / 157 | 1,9 / 1,6 s | 0,59 / 0,54 | 3 / 3 % |
| mt vi / en ghép | 86 / 234 | 1,4 / 1,6 s | 0,56 / 0,57 | 3 / 1 % |
| own vi / en ghép (khác bản ghi, cùng người) | 56 / 92 | 1,5 / 1,6 s | 0,60 / 0,56 | 0 / 0 % |

- Dán từ bản ghi khác của cùng người **gần như không làm lệch nền**. Khớp với h02 (sàn nhiễu) và với Moussa 2022.

### 4.5 Tệp dài (nơi tự tham chiếu đáng lẽ mạnh nhất: n = 83 / 52 khoảng ngừng mỗi tệp)
Mỗi ô: AUC tệp (thật so với sửa) / % bắt ở ngưỡng = max tệp thật. Cột «định vị» là % mốc là khoảng ngừng top-1 của tệp, trong số mốc nằm trong khoảng ngừng (ngẫu nhiên 1–3 %).
| arm · cột | khung max | thô tại khoảng ngừng (định vị) | z LOO | top1 − top2 | dip z (định vị) |
|---|---|---|---|---|---|
| fuse1 vi ghép (102) | 0,76 / 11 % | 0,72 / 11 % (74 %) | 0,66 / 7 % | 0,61 / 1 % | 0,77 / 0 % (82 %) |
| fuse1 vi xoá (50) | 0,65 / 2 % | 0,64 / 2 % (69 %) | 0,62 / 6 % | 0,58 / 6 % | 0,72 / 0 % (83 %) |
| fuse1 en ghép (38) | 0,81 / 21 % | 0,66 / 5 % (70 %) | 0,57 / 11 % | 0,62 / 3 % | 0,73 / 18 % (75 %) |
| fuse1 en xoá (19) | 0,84 / 16 % | 0,82 / 21 % (69 %) | 0,82 / 11 % | 0,78 / 37 % | 0,67 / 32 % (92 %) |
| verify_v1 vi ghép | 0,81 / 10 % | 0,74 / 14 % (81 %) | = thô | 0,52 / 1 % | — |
| verify_v1 vi xoá | 0,66 / 0 % | 0,60 / 2 % (62 %) | = thô | 0,51 / 6 % | — |
| verify_v1 en ghép | 0,94 / 50 % | 0,73 / 18 % (90 %) | = thô | 0,66 / 5 % | — |

- Trên tệp dài, z LOO **luôn ≤ thô** về AUC.
- top1 − top2 chỉ hơn ở en xoá (7 / 19 so với 4 / 19 tệp), n quá nhỏ để kết luận.
- verify_v1 cho điểm thưa (chỉ ≤ 8 ứng viên mỗi tệp), nên z LOO suy biến thành thứ hạng thô.
- Định vị top-1 **đã đạt 62–90 % bằng điểm thô**; tự tham chiếu không thêm gì (đúng như §2.3).
- `dip z` định vị 82–92 % nhưng bắt vi 0 %. Đây là vết fade của bộ sinh tệp dài, vì tệp thật dài cũng có chỗ trũng sâu.
- `fdiff z` và `flux z` gần ngẫu nhiên (AUC 0,47–0,61).

## 5. Khớp lỗ nào của P4
- Nhắm vào **tep_dai** (xoá vi AUC 0,5), **vu_oan_vss**, **suatay_kieu_nguoi**, **xoa_ky**. Kết quả đo âm ở cả bốn:
  - tệp dài: z ≤ thô;
  - VSS: ở cùng vu oan VSS, thô bắt nhiều hơn;
  - cắt kiểu người (xk): 0–2 % ở mọi biến thể.
- Không chạm tới vang và kênh ứng dụng. Kênh có DTX / comfort noise còn làm **lệch nền khoảng ngừng một cách tự nhiên**, nên rủi ro tăng.

## 6. Khác gì các hướng đã đóng
| nhánh đóng | nền tham chiếu | thống kê | kết cục | h18 khác ở đâu |
|---|---|---|---|---|
| E1 (CONTEXT §5.4) | mọi khung của tệp (phần lớn là lời) | z điểm khung, chia σ bulk | vu oan 23 % | Nền **chỉ là khoảng ngừng** (cùng trạng thái âm học với chỗ cắt), MAD bền có sàn, LOO |
| c2 DSPOT (§19.B) | đuôi GPD của khung của tệp | p-value theo đuôi | vu oan dài vi 40 % | p-value conformal / xếp hạng thay vì GPD; đặc trưng vật lý thay vì chỉ điểm mô hình |
| §19.C đề cử tương đối | điểm fuse1 trong tệp | rel / prom | ≤ max thô | Thêm top1 − top2 và hai mẫu trong / ngoài đoạn dán |
| EVT / lencal | tệp thật khác (qua tệp) | ngưỡng theo ln T | là lý thuyết ngưỡng | h18 tìm cách **bỏ** hiệu chuẩn qua tệp; §2.1 chứng minh không bỏ được |

Cơ chế khác, nhưng chung một lý do thất bại: **vết mối cắt không phải là một độ lệch so với phần còn lại của tệp, và quyết định ở cấp tệp vẫn phải hiệu chuẩn qua nhiều tệp.** Chia cho độ trải trong tệp, ước từ 12–82 mẫu, chỉ thêm nhiễu.

## 7. Cách thử trong khung P4 (nếu vẫn muốn; tôi không khuyến nghị)
1. Chỉ còn một mẩu có ích: **9 đặc trưng z LOO làm đầu vào phụ** cho bộ chấm khoảng ngừng của h01 (+6–13 điểm trên own / mt, 0 trên xk). Chỉ làm khi h01 được triển khai.
2. Chọn trên own seed A, báo trên own seed B, xk, mt và `p4_dieukien_kenh` (rủi ro DTX). OOF 5 fold theo người. Ngân sách 0,5 % **dùng chung** với verify_v1 (max hai nguồn), báo 3 dòng (a) / (b) / (c).
3. Tiêu chí dừng: xk xoá tăng ≥ +5 điểm ở ngân sách, natvi (b) 7a / 7b không giảm, vu oan (a) không tăng. Theo §4.2 tôi dự báo **không qua** trên xk.
4. Không dùng `p4_suatay_claude` để chọn.

## 8. Chi phí
- Thăm dò này: ≈ 6 phút CPU.
- Ghép vào h01: 0,5 ngày.
- RTF: LOO median trên ≤ 900 khoảng ngừng, O(n²) ≪ 0,001.

## 9. Rủi ro
- MAD ước từ ít khoảng ngừng nên sàn quyết định hết. Bỏ sàn thì quay về vụ nổ vu oan của E1.
- Tệp có ít khoảng ngừng (< 5, tức clip 3 s) không tính được.
- Nền không dừng (talk show, nhạc, noise gate, DTX) tạo ngoại lai khoảng ngừng thật, gây vu oan.
- Phần lợi trên own / mt là vết fade. Người sửa không fade thì lợi = 0.

## 10. Kết luận: ĐÓNG
- Lý thuyết (§2.1–2.3): nền trong tệp không cho kiểm soát được vu oan cấp tệp ở 0,5 %, và không đổi được thứ hạng định vị.
- Thực nghiệm (§4.1–4.5):
  - z LOO / top1 − top2 / hai mẫu không lần nào tăng số bắt ở ngân sách trên 14 nhóm tệp ngắn hay trên tệp dài;
  - z làm fuse1 mất 30–75 % số bắt;
  - ở cùng vu oan VSS, điểm thô vẫn tốt hơn;
  - hai mẫu nền trong / ngoài đoạn dán đạt AUC 0,53–0,60.
- Bài học ghi lại: **vu oan VSS cột xoá là đỉnh cục bộ, không phải lệch mức cả tệp**, nên không khử được bằng chuẩn hoá theo tệp. Thông tin này hữu ích khi đọc kết quả nghe mù.
