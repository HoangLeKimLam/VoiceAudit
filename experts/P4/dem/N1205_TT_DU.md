# N1205 — Bộ ghi âm thật ngoài đời trên điểm int8 đủ tệp (DU), so với CU

05/12. Theo thư P0 05/12 §5 (bản 1.1 phải kèm kiểm trên bộ ghi âm thật ngoài đời, mọi số trên điểm int8 đủ tệp) và thư 04/12 §1.
Mã: `experts/P4/n1205/tt_du/du.py`. Job: `9b_tt_*` trong hàng đợi. Cache: `VA_i8du/experts/P4/cache/n1205_tt_du/` (trong cây) và `experts/P4/cache/n1205_tt_du/` (kho gốc: đối chứng CU, bản sao `tt_rows`).

Phần kết quả ở cuối tệp do job tự nối vào: `9b_tt_80_bao_that` (chỉ tệp thật, tức số báo nhầm) và `9b_tt_90_bao` (đủ tệp thật và tệp sửa, kèm `dm_tt.py cong`).

## 1. Vì sao phải chấm lại tệp thực tế, không chỉ đổi ngưỡng

- Tệp của bộ thực tế đã được chấm ở chế độ sản phẩm từ 16–26/11 (`thuc_te/tt.py cham`): thân XLS-R int8, đầu FT-4v, một luồng. Vì vậy **điểm FT-4v thô của tệp thực tế không đổi** khi chuyển sang DU.
- Nhưng các tầng phía sau đều học trên OOF natvi, và chuỗi DU đã học lại toàn bộ:
  - verify_v1 (5 fold, ghép và xoá);
  - hằng số gộp muộn: `hang_so.json` (tv, w, x0, h6), `hs_tr3.json`, `hs_ft_w6b2m3.json`;
  - hằng số bg (`kh.hang_so`, `ge.hs_en`);
  - ngưỡng của harness (phân vị trên OOF natvi).
- verify đổi nhiều. Trên natvi, xét riêng 5 924 tệp mà nền FT-4v **không** đổi (không thuộc 3 086 tệp tính lại ngày 04/12), điểm verify DU so với CU lệch như sau:
  - cột ghép: p99 0,20, lớn nhất 0,48, đổi ở 3 399 tệp;
  - cột xoá: p99 0,17, lớn nhất 0,38.

  Tệp thực tế ở đúng hoàn cảnh này: FT-4v giữ nguyên, verify thay. Nên điểm của chúng cũng sẽ đổi cỡ đó.
- verify cần FT-4v thô của từng khung, mà lần chấm cũ không lưu lại. Vì vậy phải chạy lại thân XLS-R int8 và hai đầu FT-4v trên toàn bộ tệp cần đếm:
  - tệp thật: 7,3 giờ âm thanh;
  - tệp sửa: 11,7 giờ.

  Với RTF khoảng 1,1–1,2 trên một luồng, tổng cỡ 23 giờ CPU. Đây là phần tốn nhất và là lý do có nhiều job.
- Phần FT-4v thô này được **lưu lại một lần** (cache khung, f16, không mất gì vì mọi chỗ dùng đều ép f16). Ba việc dùng chung cache đó:
  - phát lại CU;
  - tính DU;
  - sau này, cột «DU + đầu ghép int8» (mục 5).

## 2. Đầu vào của harness: phần nào đổi, phần nào giữ

| đầu vào | phụ thuộc mô hình? | DU làm gì |
|---|---|---|
| manifest, âm thanh, fold người nói, tập tệp (cả mẫu con điều kiện kênh) | không | giữ nguyên tập tệp của tr3 CU |
| fuse1, FT-2 fp, khung z của tệp thực tế | không đổi theo DU | giữ |
| FT-4v thô (int8, sản phẩm) | không đổi theo DU | tính lại một lần rồi lưu cache khung |
| verify_v1 ghép / xoá (5 fold) | **có**: học trên OOF natvi | học lại trong cây bằng `n1115/dong_goi/verify_folds.py`; kiểm phát lại bằng `oof/vft4vh`, `vft4vq` của DU |
| cột ghép TR3 / W, cột xoá H6 / X0 (thành viên tại đỉnh) | mô hình thành viên giữ; **đỉnh và hằng số đổi** | tính lại tại đỉnh mới với `hang_so.json` và `hs_tr3.json` học lại |
| điểm dày LoRA W6B2M3 (xoá), LoRA bg (ghép vi), bg en | chỉ phụ thuộc âm thanh và checkpoint, mà DU không học lại checkpoint | giữ (liên kết) |
| hằng số z của LoRA (`hs_ft_w6b2m3`, `kh.hang_so`, `ge.hs_en`) | **có** | học lại trong cây |
| ngưỡng (phân vị 0,5 % trên tệp thật natvi / naten fold khác) | **có** | tự đọc OOF DU trong cây: `fbg_vft4v` cột 0 + bg en, `h6w6b2m3_vft4v` cột 1 |
| dòng `:goc` của bộ điều kiện kênh | dùng OOF natvi, vì harness không chấm lại tệp gốc | tự là DU |
| FT-2 của tệp `p4_dieukien_kenh` (1 845 tệp, mọi fold) | bộ này không có FT-2 fp sẵn, nên lúc chấm CU (17/11) FT-2 được tính bằng đầu FT-2 fold k (`.tmp_v6/cache/ft_ft2_f{k}.pt`) | **đầu fold k đã bị xoá 18/11** (`DA_XOA_1811_tmpv6.txt`), không còn bản nào trên máy → thay bằng đầu FT-2 sản phẩm `h6i8_v1/weights/ft_ft2_cuoi.pt` (giống `n1126/s3/cham_ngoai.py`). Xem mục 4 |

## 3. Cách chạy và cách kiểm

1. `9b_tt_01_hs`: học lại verify và các hằng số từ OOF DU.
   - Kiểm có sẵn trong mã: verify học lại phải phát lại đúng `oof/vft4vh` và `vft4vq` của DU (sai số tuyệt đối lớn nhất = 0); hằng số gộp muộn phát lại so với `h32f3b`, `h6i8f`, `h32tr3` của DU.
   - In thêm độ lệch của các hằng số so với bản CU.
   - **Kết quả (05/12 19:16): qua.** Verify học lại phát lại OOF DU lệch 0 ở cả 5 fold, ghép và xoá. `hang_so` phát lại lệch 0 (vi / en, ghép / xoá). `hs_tr3` phát lại TR3 vi lệch 0 trên 5 200 tệp. Log: `VA_i8du/experts/P4/cache/n1205_tt_du/hs.log`.
2. `9b_tt_02_kiem` (cổng cho mọi shard): chạy chế độ sản phẩm DU trên tệp natvi fold 1, mỗi ô (ngôn ngữ × đổi nền 04/12 hay không × thật / sửa) 2 tệp.
   - Ô «vi, đổi nền» rỗng ở fold 1: mọi tệp vi đổi nền ở fold này là VSS, mà phần kiểm bỏ VSS. Nên còn 6 ô, 12 tệp; tệp đổi nền chỉ có en.
   - **Kết quả (05/12 19:42): qua, mọi độ lệch đúng bằng 0.** Gồm: FT-4v h / q so nền DU; verify ghép / xoá so OOF DU; cột ghép TR3 / xoá H6-X0 so OOF DU; verify CU so OOF CU; 2 tệp thực tế (cvvi, fosd) phát lại CU so tr3 CU. Bảng từng tệp: `VA_i8du/experts/P4/cache/n1205_tt_du/kiem_f1.log`.
   - So FT-4v thô với nền DU, verify với OOF DU, phải trùng.
   - Thêm 2 tệp thực tế: dựng lại kết quả CU từ cache khung, phải trùng tr3 CU.
   - Lệch quá 1e-3 thì job lỗi và các shard đứng chờ.
3. `9b_tt_03_cu`: chạy lại harness CU trong kho gốc bằng chính driver này, không vá gì.
   - Phải trùng `tt_rows_w6b2m3lt0` ở 24/24 bộ, lệch thì job lỗi. **Kết quả (05/12 19:15): trùng 24/24.**
   - Đồng thời ghi từng tệp thật bị báo và kênh gây báo, để so theo kênh.
4. `9b_tt_1x_that_*` (11 shard) và `9b_tt_2x_sua_*` (17 shard): chấm tệp thật trước, tệp sửa sau.
   - Mỗi tệp: tính khung, ra P của DU, rồi dựng lại P của CU từ cùng khung và so với tr3 CU. Lệch được ghi vào log shard.
   - Riêng tệp `p4_dieukien_kenh` (đầu FT-2 thay thế): không so được với tr3 CU. Shard lưu bản CU phát lại với đầu thay (gọi là CU') vào `tr3_cuthay/` và ghi độ lệch CU' so với tr3 CU.
5. `9b_tt_75_cu_thay_that`, `9b_tt_85_cu_thay`: harness CU trong kho gốc (hằng số, ngưỡng CU), chỉ thay P của tệp điều kiện kênh bằng CU'. Ngoài các ô điều kiện kênh phải trùng `tt_rows_w6b2m3lt0`, lệch thì job lỗi.
6. `9b_tt_80_bao_that`, `9b_tt_90_bao`: chạy harness DU và lập bảng.
   - Bảng chính: CU (`w6b2m3lt0`) → DU, mọi bộ.
   - Thêm hai bảng chỉ cho điều kiện kênh: CU' → DU (cùng đầu FT-2 thay, so sánh công bằng) và CU → CU' (riêng tác động của việc thay đầu FT-2).
   - Harness DU dùng tr3 DU, hằng số DU và ngưỡng từ OOF DU.
   - Bảng so CU với DU; `dm_tt.py cong` chạy sau cùng.
   - `dm_tt.py` trong cây là bản 22/11, chưa có `--nen`. Vì vậy job gọi bản ở kho gốc (05/12, có `--nen`), cho nó đọc `cache/n1118_vong` của cây.
7. Giải mã A2X + A1R theo thước cuối (mục 4): các job `9b_tt_05`, `06`, `93`, `94`, `95`.
   - `9b_tt_05_a2x_kiem`: cổng kiểm trên natvi, chi tiết ở mục 4.
   - `9b_tt_06_a2x_cu`: CU dưới A2X + A1R. Chạy sớm được vì không cần shard DU; đồng thời là lần chạy thử đường mã.
   - `9b_tt_93_a2x_cuthay`: CU' dưới A2X + A1R.
   - `9b_tt_94_a2x_du`: DU dưới A2X + A1R.
   - `9b_tt_95_a2x_bang`: bảng CU → DU, mục 6b (#480), và bảng điều kiện kênh CU' → DU. Bảng nối vào cuối tệp này.

Luật đếm giống `tt_rows_w6b2m3lt0`: bộ thường chỉ đếm fold 1–4, bộ điều kiện kênh đếm đủ fold. Vì vậy fold 0 của bộ thường không chấm.

## 4. Ba giới hạn cần biết

- **Đầu FT-2 fold k của bộ điều kiện kênh đã mất.** `p4_dieukien_kenh` là bộ duy nhất trong 18 bộ không có FT-2 fp tính sẵn (`ft_ft2_f{k}_p4_dieukien_kenh.pkl` không có), nên lúc chấm CU (17/11) FT-2 được tính int8 bằng đầu fold k.
  - Các đầu này bị xoá 18/11. Tìm khắp `/data/work/longvnm/local` chỉ còn đầu sản phẩm `ft_ft2_cuoi.pt` (4 bản sao giống nhau).
  - Vì vậy số DU của các ô điều kiện kênh (trừ dòng `:goc`) **không đúng hệt** chuỗi DU: FT-2 đi qua đầu sản phẩm. Đầu sản phẩm học trên cả 5 fold, nên với natvi gốc thì nó đã thấy người nói của fold k.
  - Cách đo ảnh hưởng: CU' là CU với đúng đầu thay đó. CU' → DU là so sánh công bằng cho điều kiện kênh. CU → CU' cho thấy riêng việc thay đầu làm số đổi bao nhiêu.
  - 17 bộ còn lại và dòng `:goc` không bị ảnh hưởng.

- **Giải mã.** Hai bảng đầu (job 80, 90) dùng bộ giải mã gốc của harness, như `w6b2m3lt0`: `detect.decode_file` với ngưỡng phân vị linear trên điểm max mỗi tệp. Cả CU lẫn DU chấm cùng một cách, nên chênh lệch trong hai bảng đó chỉ do điểm đổi. Bảng thứ ba (job 95) dùng A2X + A1R theo đúng thước cuối của P0.
  - Liên hệ giữa hai bộ giải mã:
    - `F9.Ctx9.rows03` gốc gọi chính `decode_file`, với ngưỡng phân vị 1 − q trên tệp thật natvi (không VSS) cùng ngôn ngữ ở fold khác. Harness làm y như vậy qua `DK.nguong`.
    - A2X là `wx.giai_ma("A2X")`, gồm hai bản vá lên `rows03`:
      - `KCD.patch_a1`: A1, chọn lại mép dòng ghép bằng mô hình học (`ZA1_PKL`). Không thêm, không bớt dòng.
      - `wx.patch_x`: với tệp dài ≤ 20 s, hạ ngưỡng ghép xuống q − 0,1 % và thêm dòng «cặp đỉnh» theo cột 0 và cột 4 của fuse1 (ở tệp en, cột 0 lấy max của ghép và xoá). Tệp dài hơn giữ dòng ở mức q.
    - A1R là A2X với `ZA1_PKL` = `giai_ma_hoc_w6b2m3_vft4v_ns005.pkl`. Thước cuối dùng `PHAN_VI = "higher"`.
  - Cách làm, không sửa mã chung: dựng một `Ctx9` «tay» (`Ctx9.__new__`) chứa natvi và mọi tệp của 18 bộ, rồi gọi `rows03` dưới hai bản vá. Mã ở `du.py`: `a2x_harness`, `ctx_tay`, `pb1`.
    - PB = fuse1 (natvi, hoặc `fuse1_<bộ>`), cột 0 và 1 thay bằng điểm harness, ép f16. Đây đúng là cách `ghep_thu` dựng bound.
    - Ngưỡng tính trên tệp thật natvi của chính điểm harness.
    - Harness đếm như cũ: mỗi tệp được tra dòng theo id, và điểm phải trùng hệt điểm đã giải, không thì dừng.
  - **Kiểm trên natvi (`9b_tt_05_a2x_kiem`, 05/12 20:17): qua, mọi lệch đúng bằng 0**, cho cả DU (A1R w6b2m3) và CU (A1R cuw6b2m3):
    - (a) PB dựng tay từ OOF bằng đúng bound `gt_p4_(cu)w6b2m3_vft4v_ns005`: 9 010 tệp, max|Δ| 0.
    - (b) Ctx9 tay so với Ctx9 thật: dòng 03 trùng ở cả 9 010 tệp. Số tệp thật bị báo: DU vi 6/521, en 10/639; CU vi 6/521, en 8/639.
    - (c) Ctx9 thật cộng `wx.do_bound` ra đúng hệt các số của gmh `cuoi_A1R_vft4v.json` (7a, 7b, 10g, 10x, 11g, vg, v03, nt): max|Δ| 0.
  - Điểm khác còn lại so với số natvi của P0: cột ghép natvi của harness **không có MEPD**, còn bound `fbgme3` thì có. Lý do: MEPD cần mô hình `doi_oof_d24` chỉ có trên OOF natvi, nên tệp thực tế không có. Harness giữ natvi và tệp thực tế cùng một chế độ, như từ trước. Vì vậy số natvi trong bảng A2X của harness không trùng hệt số gmh.
  - A1R của CU là `giai_ma_hoc_cuw6b2m3_vft4v_ns005.pkl` (gmh học lại trên bound CU, job `90_i8_62`). So CU với DU dưới A2X + A1R là so cùng quy trình.
- **Tập 200 tệp của P0 (thư 04/12).** Không xác định được trong kho.
  - Đó là bộ của P0 («YouTube ngắn» và «tệp dài», 122 tệp thật; theo `DU_LIEU.md` có lẽ là `scrapevi` / `scrapeen` / `longvi` / `longen`). Không có manifest nào của các bộ này trong `data_labels/v6`.
  - Gần nhất trong harness: `p4_that_ngoai_yodas2` (YouTube tiếng Việt) và `p4_tepdai_dev_vi` / `_en` (tệp dài, có các tệp `p4td_that_yt_*`).

## 5. Thêm cột «DU + đầu ghép int8» (chuỗi `94_i8g`) sau này

Cache khung đã có cột `ft4q` (đầu FT-4v int8), nên cột này **không cần chạy lại thân XLS-R**. Chỉ cần ba job rẻ, chạy trong cây `VA_i8g` với `. experts/P4/n1205/ft_i8/mt_i8g.sh <job>` và `TT_CAY=/data/work/longvnm/local/VA_i8g`:

1. `du.py hs --xoa_tu /data/work/longvnm/local/VA_i8du/experts/P4/cache/n1205_tt_du/hs`.
   - Học lại verify ghép và các hằng số ghép (tv, w, hs_tr3) từ OOF của `VA_i8g`.
   - Phần xoá chép từ DU, vì cây i8g lấy cột xoá của DU.
   - Trước đó tạo liên kết `day_ft_bg_p4_*.pkl` trong `VA_i8g/experts/P4/cache/n1117_ket_hop/`, giống dòng `ln -s` của `9b_tt_01_hs`.
   - DEP: `94_i8g_46_kh_ge` đã xong (cần `fbg_vft4v` và `oof_ft_bg*` của i8g).
2. `du.py cham --ghep q --fold k --chi that|sua --shard j --nshard m` cho đúng các shard như trên.
   - Đọc cache khung của `VA_i8du` (bắt buộc đã có), không chạy mô hình nặng.
   - Phải dùng đúng `--shard` / `--nshard` như lần DU, vì cache khung lưu theo shard: `khung/<that|sua>/f{k}_s{j}of{m}.pkl`.
   - Mỗi shard chỉ tốn phần thành viên, khoảng 5 % RTF. Có thể chạy nối tiếp nhiều shard trong một job.
   - FT-2 của tệp điều kiện kênh nằm sẵn trong cache khung, tức đã đi qua đầu FT-2 thay thế (mục 4). Cột i8g mang cùng giới hạn đó.
3. `du.py tt --ghep q --ten w6b2m3i8g`, rồi `du.py bang --du_rows …/tt_rows_w6b2m3i8g.json --du_bat …/bat_w6b2m3i8g.json`.
   - Có thể dùng chính DU làm cột gốc để thấy riêng phần do đầu ghép int8 gây ra.

Ở chế độ `--ghep q`, `cham` không ghi cache khung và dừng nếu thiếu khung.
## Kết quả (bao giua: chi tep that, vu oan CU → DU)

Số tệp thật bị báo (có dòng 03) = cột «vu oan» của harness, cùng luật đếm với `tt_rows_w6b2m3lt0` (bộ thường chỉ fold 1–4, bộ điều kiện kênh đủ fold). Kênh = loại dòng 03 sinh ra (`via` của `decode_file`): G = ghép, X = xoá.

### Tổng theo ngôn ngữ

| ngôn ngữ | tệp thật | báo CU | báo DU | Δ (điểm %) | DU: chỉ G / chỉ X / cả hai | CU: chỉ G / chỉ X / cả hai |
|---|---|---|---|---|---|---|
| vi | 1590 | 51 (3.2%) | 65 (4.1%) | +0.88 | 34 / 25 / 6 | 24 / 26 / 1 |
| en | 1078 | 24 (2.2%) | 20 (1.9%) | -0.37 | 14 / 4 / 2 | 19 / 5 / 0 |

### Theo bộ: tệp thật bị báo CU → DU (DU tách G / X)

| bộ | vi CU → DU | vi DU G / X | en CU → DU | en DU G / X |
|---|---|---|---|---|
| p4_tepdai_dev_vi | 7/52 → 9/52 (**+2**) | 7 / 4 | - | - |
| p4_tepdai_dev_en | - | - | 1/19 → 0/19 (**-1**) | 0 / 0 |
| p4_vangtruoc | 0/13 → 0/13 | 0 / 0 | 1/50 → 1/50 | 0 / 1 |
| p4_that_ngoai_icsi | - | - | 5/100 → 6/100 (**+1**) | 5 / 1 |
| p4_that_ngoai_cven | - | - | 0/150 → 0/150 | 0 / 0 |
| p4_that_ngoai_vlsp | 0/150 → 0/150 | 0 / 0 | - | - |
| p4_that_ngoai_vlsp2 | 3/150 → 4/150 (**+1**) | 0 / 4 | - | - |
| p4_that_ngoai_fosd | 0/150 → 0/150 | 0 / 0 | - | - |
| p4_that_ngoai_fosd2 | 0/150 → 1/150 (**+1**) | 0 / 1 | - | - |
| p4_that_ngoai_yodas2 | 9/135 → 8/135 (**-1**) | 6 / 2 | - | - |
| p4_that_ngoai_cvvi | 0/150 → 0/150 | 0 / 0 | - | - |
| p4_that_ngoai_datahive | 0/117 → 0/117 | 0 / 0 | - | - |
| p4_suatay_claude | - | - | - | - |
| p4_suatay_mophong | - | - | - | - |
| p4_dieukien_kenh | - | - | - | - |
| p4_dieukien_kenh:goc | 6/43 → 7/43 (**+1**) | 3 / 4 | 0/56 → 0/56 | 0 / 0 |
| p4_dieukien_kenh:amrwb_12 | 4/43 → 4/43 | 3 / 2 | 2/56 → 1/56 (**-1**) | 1 / 0 |
| p4_dieukien_kenh:app_goi_ghi_lai | 4/43 → 6/43 (**+2**) | 3 / 4 | 2/56 → 1/56 (**-1**) | 1 / 1 |
| p4_dieukien_kenh:app_volte_ghi_cuoc_goi | 3/43 → 6/43 (**+3**) | 3 / 3 | 1/56 → 1/56 | 1 / 0 |
| p4_dieukien_kenh:app_whatsapp_telegram | 6/43 → 9/43 (**+3**) | 6 / 4 | 0/56 → 0/56 | 0 / 0 |
| p4_dieukien_kenh:app_zalo_tin_nhan | 2/43 → 4/43 (**+2**) | 3 / 2 | 0/56 → 0/56 | 0 / 0 |
| p4_catlang_B | 0/13 → 0/13 | 0 / 0 | 2/23 → 2/23 | 0 / 2 |
| p4_xoakhop_mophong | - | - | - | - |
| p4_tachkenh | 7/252 → 7/252 | 6 / 1 | 10/400 → 8/400 (**-2**) | 8 / 1 |

### Tệp thật đổi trạng thái (28 tệp; + = DU mới báo, − = DU hết báo)

| | bộ | tệp | lg | fold | kênh DU | max G / ngưỡng: CU → DU | max X / ngưỡng: CU → DU |
|---|---|---|---|---|---|---|---|
| − | p4_dieukien_kenh:amrwb_12 | `p4dk_amrwb_12_v6naten_nguyen_ban_0372` | en | 2 | G | 0.9240 / 0.9088 → 0.7457 / 0.9284 | 0.0074 / 0.9907 → 0.3710 / 0.9911 |
| − | p4_dieukien_kenh:app_goi_ghi_lai | `p4dk_app_goi_ghi_lai_v6nat_nguyen_ban_0006` | vi | 0 | X | 0.7053 / 0.9947 → 0.9273 / 0.9935 | 0.9562 / 0.9101 → 0.9568 / 0.9570 |
| + | p4_dieukien_kenh:app_goi_ghi_lai | `p4dk_app_goi_ghi_lai_v6nat_nguyen_ban_0042` | vi | 2 | X | 0.0001 / 0.9947 → 0.0001 / 0.9934 | 0.9003 / 0.9780 → 0.9863 / 0.9818 |
| + | p4_dieukien_kenh:app_goi_ghi_lai | `p4dk_app_goi_ghi_lai_v6nat_nguyen_ban_0201` | vi | 0 | X | 0.0469 / 0.9947 → 0.0682 / 0.9935 | 0.8567 / 0.9101 → 0.9971 / 0.9570 |
| + | p4_dieukien_kenh:app_goi_ghi_lai | `p4dk_app_goi_ghi_lai_v6nat_nguyen_ban_0541` | vi | 0 | G | 0.7430 / 0.9947 → 0.9981 / 0.9935 | 0.8680 / 0.9101 → 0.2587 / 0.9570 |
| − | p4_dieukien_kenh:app_goi_ghi_lai | `p4dk_app_goi_ghi_lai_v6naten_nguyen_ban_0465` | en | 3 | G | 0.9479 / 0.9451 → 0.9199 / 0.9366 | 0.8873 / 0.9952 → 0.9901 / 0.9960 |
| + | p4_dieukien_kenh:app_volte_ghi_cuoc_goi | `p4dk_app_volte_ghi_cuoc_goi_v6nat_nguyen_ban_0098` | vi | 0 | G | 0.7376 / 0.9947 → 0.9951 / 0.9935 | 0.1055 / 0.9101 → 0.8425 / 0.9570 |
| + | p4_dieukien_kenh:app_volte_ghi_cuoc_goi | `p4dk_app_volte_ghi_cuoc_goi_v6nat_nguyen_ban_0269` | vi | 0 | G | 0.0883 / 0.9947 → 0.9995 / 0.9935 | 0.8687 / 0.9101 → 0.5353 / 0.9570 |
| + | p4_dieukien_kenh:app_volte_ghi_cuoc_goi | `p4dk_app_volte_ghi_cuoc_goi_v6nat_nguyen_ban_0423` | vi | 0 | X | 0.3850 / 0.9947 → 0.0956 / 0.9935 | 0.8371 / 0.9101 → 0.9742 / 0.9570 |
| + | p4_dieukien_kenh:app_whatsapp_telegram | `p4dk_app_whatsapp_telegram_v6nat_nguyen_ban_0261` | vi | 0 | G | 0.5486 / 0.9947 → 0.9988 / 0.9935 | 0.0574 / 0.9101 → 0.0177 / 0.9570 |
| + | p4_dieukien_kenh:app_whatsapp_telegram | `p4dk_app_whatsapp_telegram_v6nat_nguyen_ban_0398` | vi | 0 | G | 0.0367 / 0.9947 → 0.9979 / 0.9935 | 0.0000 / 0.9101 → 0.0108 / 0.9570 |
| + | p4_dieukien_kenh:app_whatsapp_telegram | `p4dk_app_whatsapp_telegram_v6nat_nguyen_ban_0541` | vi | 0 | G | 0.9936 / 0.9947 → 0.9993 / 0.9935 | 0.0076 / 0.9101 → 0.0114 / 0.9570 |
| + | p4_dieukien_kenh:app_zalo_tin_nhan | `p4dk_app_zalo_tin_nhan_v6nat_nguyen_ban_0006` | vi | 0 | X | 0.0328 / 0.9947 → 0.6754 / 0.9935 | 0.8425 / 0.9101 → 0.9918 / 0.9570 |
| − | p4_dieukien_kenh:app_zalo_tin_nhan | `p4dk_app_zalo_tin_nhan_v6nat_nguyen_ban_0269` | vi | 0 | X | 0.0157 / 0.9947 → 0.0288 / 0.9935 | 0.9662 / 0.9101 → 0.8944 / 0.9570 |
| + | p4_dieukien_kenh:app_zalo_tin_nhan | `p4dk_app_zalo_tin_nhan_v6nat_nguyen_ban_0398` | vi | 0 | G | 0.0432 / 0.9947 → 0.9960 / 0.9935 | 0.0000 / 0.9101 → 0.0141 / 0.9570 |
| + | p4_dieukien_kenh:app_zalo_tin_nhan | `p4dk_app_zalo_tin_nhan_v6nat_nguyen_ban_0541` | vi | 0 | G | 0.6966 / 0.9947 → 0.9952 / 0.9935 | 0.0029 / 0.9101 → 0.0203 / 0.9570 |
| − | p4_dieukien_kenh:goc | `v6nat_nguyen_ban_0269` | vi | 0 | X | 0.0032 / 0.9947 → 0.0013 / 0.9935 | 0.9419 / 0.9101 → 0.9106 / 0.9570 |
| + | p4_dieukien_kenh:goc | `v6nat_nguyen_ban_0423` | vi | 0 | X | 0.0378 / 0.9947 → 0.0088 / 0.9935 | 0.8843 / 0.9101 → 0.9683 / 0.9570 |
| + | p4_dieukien_kenh:goc | `v6nat_nguyen_ban_0541` | vi | 0 | G | 0.9375 / 0.9947 → 0.9971 / 0.9935 | 0.0133 / 0.9101 → 0.1366 / 0.9570 |
| − | p4_tachkenh | `p4tk_amrwb_dtx_v6naten_nguyen_ban_0265` | en | 2 | G | 0.9218 / 0.9088 → 0.8893 / 0.9284 | 0.0752 / 0.9907 → 0.0093 / 0.9911 |
| − | p4_tachkenh | `p4tk_ns1_only_v6naten_nguyen_ban_0372` | en | 2 | G | 0.9316 / 0.9088 → 0.8731 / 0.9284 | 0.8819 / 0.9907 → 0.4435 / 0.9911 |
| − | p4_tepdai_dev_en | `p4td_that_yt_u6k3_9nA1B0_l01` | en | 2 | G | 0.9584 / 0.9088 → 0.8994 / 0.9284 | 0.6044 / 0.9907 → 0.5216 / 0.9911 |
| + | p4_tepdai_dev_vi | `p4td_that_yt_A7cy5_GFLyY_l01` | vi | 4 | G | 0.9723 / 0.9764 → 0.9870 / 0.9857 | 0.0056 / 0.9666 → 0.0058 / 0.9586 |
| + | p4_tepdai_dev_vi | `p4td_that_yt_pm5USLI87_0_l05` | vi | 1 | G | 0.9782 / 0.9873 → 0.9921 / 0.9907 | 0.2545 / 0.9739 → 0.2887 / 0.9731 |
| + | p4_that_ngoai_fosd2 | `p4tn2_fosd_9aea65a5d0fc` | vi | 1 | X | 0.7867 / 0.9873 → 0.0983 / 0.9907 | 0.9460 / 0.9739 → 0.9766 / 0.9731 |
| + | p4_that_ngoai_icsi | `p4tn_icsi_Bmr005_216100` | en | 4 | G | 0.7415 / 0.8540 → 0.7431 / 0.6879 | 0.3830 / 0.9940 → 0.0144 / 0.9954 |
| + | p4_that_ngoai_vlsp2 | `p4tn2_vlsp_d1411f6bee9f` | vi | 4 | X | 0.0978 / 0.9764 → 0.0510 / 0.9857 | 0.9466 / 0.9666 → 0.9591 / 0.9586 |
| − | p4_that_ngoai_yodas2 | `p4tn_yodas2_Yx2RDXUHR_0_000100` | vi | 3 | G | 0.9891 / 0.9881 → 0.9905 / 0.9924 | 0.0000 / 0.9752 → 0.0000 / 0.9758 |

### Mục 6b (định nghĩa #480, chỉ để thông tin)

- vu oan mỗi ngôn ngữ tăng ≤ 1 điểm % so nền cùng manifest: vi 51/1590 → 65/1590 (+0.88); en 24/1078 → 20/1078 (-0.37)
- không bộ nào thêm ≥ 3 tệp thật bị báo: p4_dieukien_kenh:app_volte_ghi_cuoc_goi vi: +3; p4_dieukien_kenh:app_whatsapp_telegram vi: +3
- ⇒ 6b (#480): **TRƯỢT**

## Kết quả (bao giua, dieu kien kenh, CUNG dau FT-2 thay: CU' → DU)

Số tệp thật bị báo (có dòng 03) = cột «vu oan» của harness, cùng luật đếm với `tt_rows_w6b2m3lt0` (bộ thường chỉ fold 1–4, bộ điều kiện kênh đủ fold). Kênh = loại dòng 03 sinh ra (`via` của `decode_file`): G = ghép, X = xoá.

### Tổng theo ngôn ngữ

| ngôn ngữ | tệp thật | báo CU | báo DU | Δ (điểm %) | DU: chỉ G / chỉ X / cả hai | CU: chỉ G / chỉ X / cả hai |
|---|---|---|---|---|---|---|
| vi | 258 | 32 (12.4%) | 36 (14.0%) | +1.55 | 17 / 15 / 4 | 11 / 18 / 3 |
| en | 336 | 3 (0.9%) | 3 (0.9%) | +0.00 | 2 / 0 / 1 | 2 / 0 / 1 |

### Theo bộ: tệp thật bị báo CU → DU (DU tách G / X)

| bộ | vi CU → DU | vi DU G / X | en CU → DU | en DU G / X |
|---|---|---|---|---|
| p4_dieukien_kenh | - | - | - | - |
| p4_dieukien_kenh:goc | 6/43 → 7/43 (**+1**) | 3 / 4 | 0/56 → 0/56 | 0 / 0 |
| p4_dieukien_kenh:amrwb_12 | 4/43 → 4/43 | 3 / 2 | 1/56 → 1/56 | 1 / 0 |
| p4_dieukien_kenh:app_goi_ghi_lai | 6/43 → 6/43 | 3 / 4 | 1/56 → 1/56 | 1 / 1 |
| p4_dieukien_kenh:app_volte_ghi_cuoc_goi | 5/43 → 6/43 (**+1**) | 3 / 3 | 1/56 → 1/56 | 1 / 0 |
| p4_dieukien_kenh:app_whatsapp_telegram | 8/43 → 9/43 (**+1**) | 6 / 4 | 0/56 → 0/56 | 0 / 0 |
| p4_dieukien_kenh:app_zalo_tin_nhan | 3/43 → 4/43 (**+1**) | 3 / 2 | 0/56 → 0/56 | 0 / 0 |

### Tệp thật đổi trạng thái (10 tệp; + = DU mới báo, − = DU hết báo)

| | bộ | tệp | lg | fold | kênh DU | max G / ngưỡng: CU → DU | max X / ngưỡng: CU → DU |
|---|---|---|---|---|---|---|---|
| − | p4_dieukien_kenh:app_goi_ghi_lai | `p4dk_app_goi_ghi_lai_v6nat_nguyen_ban_0006` | vi | 0 | X | 0.8971 / 0.9947 → 0.9273 / 0.9935 | 0.9310 / 0.9101 → 0.9568 / 0.9570 |
| + | p4_dieukien_kenh:app_goi_ghi_lai | `p4dk_app_goi_ghi_lai_v6nat_nguyen_ban_0541` | vi | 0 | G | 0.9938 / 0.9947 → 0.9981 / 0.9935 | 0.2656 / 0.9101 → 0.2587 / 0.9570 |
| + | p4_dieukien_kenh:app_volte_ghi_cuoc_goi | `p4dk_app_volte_ghi_cuoc_goi_v6nat_nguyen_ban_0098` | vi | 0 | G | 0.9897 / 0.9947 → 0.9951 / 0.9935 | 0.7286 / 0.9101 → 0.8425 / 0.9570 |
| + | p4_dieukien_kenh:app_whatsapp_telegram | `p4dk_app_whatsapp_telegram_v6nat_nguyen_ban_0541` | vi | 0 | G | 0.9939 / 0.9947 → 0.9993 / 0.9935 | 0.0132 / 0.9101 → 0.0114 / 0.9570 |
| − | p4_dieukien_kenh:app_zalo_tin_nhan | `p4dk_app_zalo_tin_nhan_v6nat_nguyen_ban_0269` | vi | 0 | X | 0.0226 / 0.9947 → 0.0288 / 0.9935 | 0.9443 / 0.9101 → 0.8944 / 0.9570 |
| + | p4_dieukien_kenh:app_zalo_tin_nhan | `p4dk_app_zalo_tin_nhan_v6nat_nguyen_ban_0398` | vi | 0 | G | 0.9940 / 0.9947 → 0.9960 / 0.9935 | 0.0176 / 0.9101 → 0.0141 / 0.9570 |
| + | p4_dieukien_kenh:app_zalo_tin_nhan | `p4dk_app_zalo_tin_nhan_v6nat_nguyen_ban_0541` | vi | 0 | G | 0.9856 / 0.9947 → 0.9952 / 0.9935 | 0.0094 / 0.9101 → 0.0203 / 0.9570 |
| − | p4_dieukien_kenh:goc | `v6nat_nguyen_ban_0269` | vi | 0 | X | 0.0032 / 0.9947 → 0.0013 / 0.9935 | 0.9419 / 0.9101 → 0.9106 / 0.9570 |
| + | p4_dieukien_kenh:goc | `v6nat_nguyen_ban_0423` | vi | 0 | X | 0.0378 / 0.9947 → 0.0088 / 0.9935 | 0.8843 / 0.9101 → 0.9683 / 0.9570 |
| + | p4_dieukien_kenh:goc | `v6nat_nguyen_ban_0541` | vi | 0 | G | 0.9375 / 0.9947 → 0.9971 / 0.9935 | 0.0133 / 0.9101 → 0.1366 / 0.9570 |

### Mục 6b (định nghĩa #480, chỉ để thông tin)

- vu oan mỗi ngôn ngữ tăng ≤ 1 điểm % so nền cùng manifest: vi 32/258 → 36/258 (+1.55); en 3/336 → 3/336 (+0.00)
- không bộ nào thêm ≥ 3 tệp thật bị báo: không có
- ⇒ 6b (#480): **TRƯỢT**

## Kết quả (bao giua, dieu kien kenh, rieng tac dong dau FT-2 thay: CU → CU' (cot «DU» = CU'))

Số tệp thật bị báo (có dòng 03) = cột «vu oan» của harness, cùng luật đếm với `tt_rows_w6b2m3lt0` (bộ thường chỉ fold 1–4, bộ điều kiện kênh đủ fold). Kênh = loại dòng 03 sinh ra (`via` của `decode_file`): G = ghép, X = xoá.

### Tổng theo ngôn ngữ

| ngôn ngữ | tệp thật | báo CU | báo DU | Δ (điểm %) | DU: chỉ G / chỉ X / cả hai | CU: chỉ G / chỉ X / cả hai |
|---|---|---|---|---|---|---|
| vi | 258 | 25 (9.7%) | 32 (12.4%) | +2.71 | 11 / 18 / 3 | 8 / 17 / 0 |
| en | 336 | 5 (1.5%) | 3 (0.9%) | -0.60 | 2 / 0 / 1 | 4 / 1 / 0 |

### Theo bộ: tệp thật bị báo CU → DU (DU tách G / X)

| bộ | vi CU → DU | vi DU G / X | en CU → DU | en DU G / X |
|---|---|---|---|---|
| p4_dieukien_kenh | - | - | - | - |
| p4_dieukien_kenh:goc | 6/43 → 6/43 | 2 / 4 | 0/56 → 0/56 | 0 / 0 |
| p4_dieukien_kenh:amrwb_12 | 4/43 → 4/43 | 3 / 2 | 2/56 → 1/56 (**-1**) | 1 / 0 |
| p4_dieukien_kenh:app_goi_ghi_lai | 4/43 → 6/43 (**+2**) | 1 / 5 | 2/56 → 1/56 (**-1**) | 1 / 1 |
| p4_dieukien_kenh:app_volte_ghi_cuoc_goi | 3/43 → 5/43 (**+2**) | 2 / 3 | 1/56 → 1/56 | 1 / 0 |
| p4_dieukien_kenh:app_whatsapp_telegram | 6/43 → 8/43 (**+2**) | 5 / 4 | 0/56 → 0/56 | 0 / 0 |
| p4_dieukien_kenh:app_zalo_tin_nhan | 2/43 → 3/43 (**+1**) | 1 / 3 | 0/56 → 0/56 | 0 / 0 |

### Tệp thật đổi trạng thái (9 tệp; + = DU mới báo, − = DU hết báo)

| | bộ | tệp | lg | fold | kênh DU | max G / ngưỡng: CU → DU | max X / ngưỡng: CU → DU |
|---|---|---|---|---|---|---|---|
| − | p4_dieukien_kenh:amrwb_12 | `p4dk_amrwb_12_v6naten_nguyen_ban_0372` | en | 2 | G | 0.9240 / 0.9088 → 0.8514 / 0.9088 | 0.0074 / 0.9907 → 0.5510 / 0.9907 |
| + | p4_dieukien_kenh:app_goi_ghi_lai | `p4dk_app_goi_ghi_lai_v6nat_nguyen_ban_0042` | vi | 2 | X | 0.0001 / 0.9947 → 0.0001 / 0.9947 | 0.9003 / 0.9780 → 0.9829 / 0.9780 |
| + | p4_dieukien_kenh:app_goi_ghi_lai | `p4dk_app_goi_ghi_lai_v6nat_nguyen_ban_0201` | vi | 0 | X | 0.0469 / 0.9947 → 0.0420 / 0.9947 | 0.8567 / 0.9101 → 0.9957 / 0.9101 |
| − | p4_dieukien_kenh:app_goi_ghi_lai | `p4dk_app_goi_ghi_lai_v6naten_nguyen_ban_0465` | en | 3 | G | 0.9479 / 0.9451 → 0.8855 / 0.9451 | 0.8873 / 0.9952 → 0.9782 / 0.9952 |
| + | p4_dieukien_kenh:app_volte_ghi_cuoc_goi | `p4dk_app_volte_ghi_cuoc_goi_v6nat_nguyen_ban_0269` | vi | 0 | G | 0.0883 / 0.9947 → 0.9976 / 0.9947 | 0.8687 / 0.9101 → 0.5801 / 0.9101 |
| + | p4_dieukien_kenh:app_volte_ghi_cuoc_goi | `p4dk_app_volte_ghi_cuoc_goi_v6nat_nguyen_ban_0423` | vi | 0 | X | 0.3850 / 0.9947 → 0.4723 / 0.9947 | 0.8371 / 0.9101 → 0.9763 / 0.9101 |
| + | p4_dieukien_kenh:app_whatsapp_telegram | `p4dk_app_whatsapp_telegram_v6nat_nguyen_ban_0261` | vi | 0 | G | 0.5486 / 0.9947 → 0.9972 / 0.9947 | 0.0574 / 0.9101 → 0.1169 / 0.9101 |
| + | p4_dieukien_kenh:app_whatsapp_telegram | `p4dk_app_whatsapp_telegram_v6nat_nguyen_ban_0398` | vi | 0 | G | 0.0367 / 0.9947 → 0.9965 / 0.9947 | 0.0000 / 0.9101 → 0.0784 / 0.9101 |
| + | p4_dieukien_kenh:app_zalo_tin_nhan | `p4dk_app_zalo_tin_nhan_v6nat_nguyen_ban_0006` | vi | 0 | X | 0.0328 / 0.9947 → 0.0833 / 0.9947 | 0.8425 / 0.9101 → 0.9881 / 0.9101 |

### Mục 6b (định nghĩa #480, chỉ để thông tin)

- vu oan mỗi ngôn ngữ tăng ≤ 1 điểm % so nền cùng manifest: vi 25/258 → 32/258 (+2.71); en 5/336 → 3/336 (-0.60)
- không bộ nào thêm ≥ 3 tệp thật bị báo: không có
- ⇒ 6b (#480): **TRƯỢT**

## Kết quả (cuối: đủ tệp thật + tệp sửa, CU → DU)

Số tệp thật bị báo (có dòng 03) = cột «vu oan» của harness, cùng luật đếm với `tt_rows_w6b2m3lt0` (bộ thường chỉ fold 1–4, bộ điều kiện kênh đủ fold). Kênh = loại dòng 03 sinh ra (`via` của `decode_file`): G = ghép, X = xoá.

### Tổng theo ngôn ngữ

| ngôn ngữ | tệp thật | báo CU | báo DU | Δ (điểm %) | DU: chỉ G / chỉ X / cả hai | CU: chỉ G / chỉ X / cả hai |
|---|---|---|---|---|---|---|
| vi | 1590 | 51 (3.2%) | 65 (4.1%) | +0.88 | 34 / 25 / 6 | 24 / 26 / 1 |
| en | 1078 | 24 (2.2%) | 20 (1.9%) | -0.37 | 14 / 4 / 2 | 19 / 5 / 0 |

### Theo bộ: tệp thật bị báo CU → DU (DU tách G / X)

| bộ | vi CU → DU | vi DU G / X | en CU → DU | en DU G / X |
|---|---|---|---|---|
| p4_tepdai_dev_vi | 7/52 → 9/52 (**+2**) | 7 / 4 | - | - |
| p4_tepdai_dev_en | - | - | 1/19 → 0/19 (**-1**) | 0 / 0 |
| p4_vangtruoc | 0/13 → 0/13 | 0 / 0 | 1/50 → 1/50 | 0 / 1 |
| p4_that_ngoai_icsi | - | - | 5/100 → 6/100 (**+1**) | 5 / 1 |
| p4_that_ngoai_cven | - | - | 0/150 → 0/150 | 0 / 0 |
| p4_that_ngoai_vlsp | 0/150 → 0/150 | 0 / 0 | - | - |
| p4_that_ngoai_vlsp2 | 3/150 → 4/150 (**+1**) | 0 / 4 | - | - |
| p4_that_ngoai_fosd | 0/150 → 0/150 | 0 / 0 | - | - |
| p4_that_ngoai_fosd2 | 0/150 → 1/150 (**+1**) | 0 / 1 | - | - |
| p4_that_ngoai_yodas2 | 9/135 → 8/135 (**-1**) | 6 / 2 | - | - |
| p4_that_ngoai_cvvi | 0/150 → 0/150 | 0 / 0 | - | - |
| p4_that_ngoai_datahive | 0/117 → 0/117 | 0 / 0 | - | - |
| p4_suatay_claude | - | - | - | - |
| p4_suatay_mophong | - | - | - | - |
| p4_dieukien_kenh | - | - | - | - |
| p4_dieukien_kenh:goc | 6/43 → 7/43 (**+1**) | 3 / 4 | 0/56 → 0/56 | 0 / 0 |
| p4_dieukien_kenh:amrwb_12 | 4/43 → 4/43 | 3 / 2 | 2/56 → 1/56 (**-1**) | 1 / 0 |
| p4_dieukien_kenh:app_goi_ghi_lai | 4/43 → 6/43 (**+2**) | 3 / 4 | 2/56 → 1/56 (**-1**) | 1 / 1 |
| p4_dieukien_kenh:app_volte_ghi_cuoc_goi | 3/43 → 6/43 (**+3**) | 3 / 3 | 1/56 → 1/56 | 1 / 0 |
| p4_dieukien_kenh:app_whatsapp_telegram | 6/43 → 9/43 (**+3**) | 6 / 4 | 0/56 → 0/56 | 0 / 0 |
| p4_dieukien_kenh:app_zalo_tin_nhan | 2/43 → 4/43 (**+2**) | 3 / 2 | 0/56 → 0/56 | 0 / 0 |
| p4_catlang_B | 0/13 → 0/13 | 0 / 0 | 2/23 → 2/23 | 0 / 2 |
| p4_xoakhop_mophong | - | - | - | - |
| p4_tachkenh | 7/252 → 7/252 | 6 / 1 | 10/400 → 8/400 (**-2**) | 8 / 1 |

### Bắt trên tệp sửa của bộ thực tế (thay / chèn / xoá), CU → DU

| bộ | vi thay | vi chen | vi xoa | en thay | en chen | en xoa |
|---|---|---|---|---|---|---|
| p4_tepdai_dev_vi | 36/52 → 36/52 | 32/50 → 34/50 | 8/50 → 9/50 | - | - | - |
| p4_tepdai_dev_en | - | - | - | 17/19 → 16/19 | 16/19 → 18/19 | 13/19 → 13/19 |
| p4_vangtruoc | 2/9 → 3/9 | 4/6 → 4/6 | 1/3 → 2/3 | 3/3 → 3/3 | 19/24 → 19/24 | 8/33 → 7/33 |
| p4_suatay_claude | 15/21 → 15/21 | 7/14 → 7/14 | 8/19 → 8/19 | 13/23 → 14/23 | 16/24 → 16/24 | 11/23 → 11/23 |
| p4_suatay_mophong | 13/32 → 13/32 | 11/34 → 12/34 | 0/7 → 0/7 | 34/115 → 33/115 | 34/107 → 33/107 | 5/29 → 5/29 |
| p4_dieukien_kenh:goc | 46/56 → 48/56 | 37/43 → 38/43 | 15/40 → 14/40 | 34/37 → 34/37 | 45/46 → 44/46 | 25/48 → 26/48 |
| p4_dieukien_kenh:amrwb_12 | 43/56 → 42/56 | 32/43 → 30/43 | 11/40 → 8/40 | 35/37 → 29/37 | 42/46 → 34/46 | 25/48 → 15/48 |
| p4_dieukien_kenh:app_goi_ghi_lai | 34/56 → 32/56 | 28/43 → 26/43 | 5/40 → 5/40 | 25/37 → 23/37 | 34/46 → 29/46 | 14/48 → 10/48 |
| p4_dieukien_kenh:app_volte_ghi_cuoc_goi | 36/56 → 35/56 | 27/43 → 25/43 | 8/40 → 5/40 | 26/37 → 25/37 | 32/46 → 28/46 | 15/48 → 11/48 |
| p4_dieukien_kenh:app_whatsapp_telegram | 45/56 → 41/56 | 35/43 → 33/43 | 10/40 → 8/40 | 33/37 → 29/37 | 42/46 → 40/46 | 20/48 → 17/48 |
| p4_dieukien_kenh:app_zalo_tin_nhan | 28/56 → 29/56 | 29/43 → 27/43 | 6/40 → 5/40 | 24/37 → 24/37 | 34/46 → 26/46 | 14/48 → 8/48 |
| p4_catlang_B | 12/24 → 13/24 | 8/20 → 7/20 | 6/20 → 6/20 | 0/12 → 0/12 | 13/32 → 13/32 | 2/36 → 2/36 |
| p4_xoakhop_mophong | 9/25 → 11/25 | 14/29 → 12/29 | 2/30 → 2/30 | 42/99 → 43/99 | 32/82 → 35/82 | 7/81 → 6/81 |
| p4_tachkenh | - | - | 51/184 → 56/184 | - | - | 171/392 → 162/392 |

### Tệp thật đổi trạng thái (28 tệp; + = DU mới báo, − = DU hết báo)

| | bộ | tệp | lg | fold | kênh DU | max G / ngưỡng: CU → DU | max X / ngưỡng: CU → DU |
|---|---|---|---|---|---|---|---|
| − | p4_dieukien_kenh:amrwb_12 | `p4dk_amrwb_12_v6naten_nguyen_ban_0372` | en | 2 | G | 0.9240 / 0.9088 → 0.7457 / 0.9284 | 0.0074 / 0.9907 → 0.3710 / 0.9911 |
| − | p4_dieukien_kenh:app_goi_ghi_lai | `p4dk_app_goi_ghi_lai_v6nat_nguyen_ban_0006` | vi | 0 | X | 0.7053 / 0.9947 → 0.9273 / 0.9935 | 0.9562 / 0.9101 → 0.9568 / 0.9570 |
| + | p4_dieukien_kenh:app_goi_ghi_lai | `p4dk_app_goi_ghi_lai_v6nat_nguyen_ban_0042` | vi | 2 | X | 0.0001 / 0.9947 → 0.0001 / 0.9934 | 0.9003 / 0.9780 → 0.9863 / 0.9818 |
| + | p4_dieukien_kenh:app_goi_ghi_lai | `p4dk_app_goi_ghi_lai_v6nat_nguyen_ban_0201` | vi | 0 | X | 0.0469 / 0.9947 → 0.0682 / 0.9935 | 0.8567 / 0.9101 → 0.9971 / 0.9570 |
| + | p4_dieukien_kenh:app_goi_ghi_lai | `p4dk_app_goi_ghi_lai_v6nat_nguyen_ban_0541` | vi | 0 | G | 0.7430 / 0.9947 → 0.9981 / 0.9935 | 0.8680 / 0.9101 → 0.2587 / 0.9570 |
| − | p4_dieukien_kenh:app_goi_ghi_lai | `p4dk_app_goi_ghi_lai_v6naten_nguyen_ban_0465` | en | 3 | G | 0.9479 / 0.9451 → 0.9199 / 0.9366 | 0.8873 / 0.9952 → 0.9901 / 0.9960 |
| + | p4_dieukien_kenh:app_volte_ghi_cuoc_goi | `p4dk_app_volte_ghi_cuoc_goi_v6nat_nguyen_ban_0098` | vi | 0 | G | 0.7376 / 0.9947 → 0.9951 / 0.9935 | 0.1055 / 0.9101 → 0.8425 / 0.9570 |
| + | p4_dieukien_kenh:app_volte_ghi_cuoc_goi | `p4dk_app_volte_ghi_cuoc_goi_v6nat_nguyen_ban_0269` | vi | 0 | G | 0.0883 / 0.9947 → 0.9995 / 0.9935 | 0.8687 / 0.9101 → 0.5353 / 0.9570 |
| + | p4_dieukien_kenh:app_volte_ghi_cuoc_goi | `p4dk_app_volte_ghi_cuoc_goi_v6nat_nguyen_ban_0423` | vi | 0 | X | 0.3850 / 0.9947 → 0.0956 / 0.9935 | 0.8371 / 0.9101 → 0.9742 / 0.9570 |
| + | p4_dieukien_kenh:app_whatsapp_telegram | `p4dk_app_whatsapp_telegram_v6nat_nguyen_ban_0261` | vi | 0 | G | 0.5486 / 0.9947 → 0.9988 / 0.9935 | 0.0574 / 0.9101 → 0.0177 / 0.9570 |
| + | p4_dieukien_kenh:app_whatsapp_telegram | `p4dk_app_whatsapp_telegram_v6nat_nguyen_ban_0398` | vi | 0 | G | 0.0367 / 0.9947 → 0.9979 / 0.9935 | 0.0000 / 0.9101 → 0.0108 / 0.9570 |
| + | p4_dieukien_kenh:app_whatsapp_telegram | `p4dk_app_whatsapp_telegram_v6nat_nguyen_ban_0541` | vi | 0 | G | 0.9936 / 0.9947 → 0.9993 / 0.9935 | 0.0076 / 0.9101 → 0.0114 / 0.9570 |
| + | p4_dieukien_kenh:app_zalo_tin_nhan | `p4dk_app_zalo_tin_nhan_v6nat_nguyen_ban_0006` | vi | 0 | X | 0.0328 / 0.9947 → 0.6754 / 0.9935 | 0.8425 / 0.9101 → 0.9918 / 0.9570 |
| − | p4_dieukien_kenh:app_zalo_tin_nhan | `p4dk_app_zalo_tin_nhan_v6nat_nguyen_ban_0269` | vi | 0 | X | 0.0157 / 0.9947 → 0.0288 / 0.9935 | 0.9662 / 0.9101 → 0.8944 / 0.9570 |
| + | p4_dieukien_kenh:app_zalo_tin_nhan | `p4dk_app_zalo_tin_nhan_v6nat_nguyen_ban_0398` | vi | 0 | G | 0.0432 / 0.9947 → 0.9960 / 0.9935 | 0.0000 / 0.9101 → 0.0141 / 0.9570 |
| + | p4_dieukien_kenh:app_zalo_tin_nhan | `p4dk_app_zalo_tin_nhan_v6nat_nguyen_ban_0541` | vi | 0 | G | 0.6966 / 0.9947 → 0.9952 / 0.9935 | 0.0029 / 0.9101 → 0.0203 / 0.9570 |
| − | p4_dieukien_kenh:goc | `v6nat_nguyen_ban_0269` | vi | 0 | X | 0.0032 / 0.9947 → 0.0013 / 0.9935 | 0.9419 / 0.9101 → 0.9106 / 0.9570 |
| + | p4_dieukien_kenh:goc | `v6nat_nguyen_ban_0423` | vi | 0 | X | 0.0378 / 0.9947 → 0.0088 / 0.9935 | 0.8843 / 0.9101 → 0.9683 / 0.9570 |
| + | p4_dieukien_kenh:goc | `v6nat_nguyen_ban_0541` | vi | 0 | G | 0.9375 / 0.9947 → 0.9971 / 0.9935 | 0.0133 / 0.9101 → 0.1366 / 0.9570 |
| − | p4_tachkenh | `p4tk_amrwb_dtx_v6naten_nguyen_ban_0265` | en | 2 | G | 0.9218 / 0.9088 → 0.8893 / 0.9284 | 0.0752 / 0.9907 → 0.0093 / 0.9911 |
| − | p4_tachkenh | `p4tk_ns1_only_v6naten_nguyen_ban_0372` | en | 2 | G | 0.9316 / 0.9088 → 0.8731 / 0.9284 | 0.8819 / 0.9907 → 0.4435 / 0.9911 |
| − | p4_tepdai_dev_en | `p4td_that_yt_u6k3_9nA1B0_l01` | en | 2 | G | 0.9584 / 0.9088 → 0.8994 / 0.9284 | 0.6044 / 0.9907 → 0.5216 / 0.9911 |
| + | p4_tepdai_dev_vi | `p4td_that_yt_A7cy5_GFLyY_l01` | vi | 4 | G | 0.9723 / 0.9764 → 0.9870 / 0.9857 | 0.0056 / 0.9666 → 0.0058 / 0.9586 |
| + | p4_tepdai_dev_vi | `p4td_that_yt_pm5USLI87_0_l05` | vi | 1 | G | 0.9782 / 0.9873 → 0.9921 / 0.9907 | 0.2545 / 0.9739 → 0.2887 / 0.9731 |
| + | p4_that_ngoai_fosd2 | `p4tn2_fosd_9aea65a5d0fc` | vi | 1 | X | 0.7867 / 0.9873 → 0.0983 / 0.9907 | 0.9460 / 0.9739 → 0.9766 / 0.9731 |
| + | p4_that_ngoai_icsi | `p4tn_icsi_Bmr005_216100` | en | 4 | G | 0.7415 / 0.8540 → 0.7431 / 0.6879 | 0.3830 / 0.9940 → 0.0144 / 0.9954 |
| + | p4_that_ngoai_vlsp2 | `p4tn2_vlsp_d1411f6bee9f` | vi | 4 | X | 0.0978 / 0.9764 → 0.0510 / 0.9857 | 0.9466 / 0.9666 → 0.9591 / 0.9586 |
| − | p4_that_ngoai_yodas2 | `p4tn_yodas2_Yx2RDXUHR_0_000100` | vi | 3 | G | 0.9891 / 0.9881 → 0.9905 / 0.9924 | 0.0000 / 0.9752 → 0.0000 / 0.9758 |

### Mục 6b (định nghĩa #480, chỉ để thông tin)

- vu oan mỗi ngôn ngữ tăng ≤ 1 điểm % so nền cùng manifest: vi 51/1590 → 65/1590 (+0.88); en 24/1078 → 20/1078 (-0.37)
- không bộ nào thêm ≥ 3 tệp thật bị báo: p4_dieukien_kenh:app_volte_ghi_cuoc_goi vi: +3; p4_dieukien_kenh:app_whatsapp_telegram vi: +3
- ⇒ 6b (#480): **TRƯỢT**

## Kết quả (dieu kien kenh, CUNG dau FT-2 thay: CU' → DU)

Số tệp thật bị báo (có dòng 03) = cột «vu oan» của harness, cùng luật đếm với `tt_rows_w6b2m3lt0` (bộ thường chỉ fold 1–4, bộ điều kiện kênh đủ fold). Kênh = loại dòng 03 sinh ra (`via` của `decode_file`): G = ghép, X = xoá.

### Tổng theo ngôn ngữ

| ngôn ngữ | tệp thật | báo CU | báo DU | Δ (điểm %) | DU: chỉ G / chỉ X / cả hai | CU: chỉ G / chỉ X / cả hai |
|---|---|---|---|---|---|---|
| vi | 258 | 32 (12.4%) | 36 (14.0%) | +1.55 | 17 / 15 / 4 | 11 / 18 / 3 |
| en | 336 | 3 (0.9%) | 3 (0.9%) | +0.00 | 2 / 0 / 1 | 2 / 0 / 1 |

### Theo bộ: tệp thật bị báo CU → DU (DU tách G / X)

| bộ | vi CU → DU | vi DU G / X | en CU → DU | en DU G / X |
|---|---|---|---|---|
| p4_dieukien_kenh | - | - | - | - |
| p4_dieukien_kenh:goc | 6/43 → 7/43 (**+1**) | 3 / 4 | 0/56 → 0/56 | 0 / 0 |
| p4_dieukien_kenh:amrwb_12 | 4/43 → 4/43 | 3 / 2 | 1/56 → 1/56 | 1 / 0 |
| p4_dieukien_kenh:app_goi_ghi_lai | 6/43 → 6/43 | 3 / 4 | 1/56 → 1/56 | 1 / 1 |
| p4_dieukien_kenh:app_volte_ghi_cuoc_goi | 5/43 → 6/43 (**+1**) | 3 / 3 | 1/56 → 1/56 | 1 / 0 |
| p4_dieukien_kenh:app_whatsapp_telegram | 8/43 → 9/43 (**+1**) | 6 / 4 | 0/56 → 0/56 | 0 / 0 |
| p4_dieukien_kenh:app_zalo_tin_nhan | 3/43 → 4/43 (**+1**) | 3 / 2 | 0/56 → 0/56 | 0 / 0 |

### Bắt trên tệp sửa của bộ thực tế (thay / chèn / xoá), CU → DU

| bộ | vi thay | vi chen | vi xoa | en thay | en chen | en xoa |
|---|---|---|---|---|---|---|
| p4_dieukien_kenh:goc | 46/56 → 48/56 | 37/43 → 38/43 | 15/40 → 14/40 | 34/37 → 34/37 | 45/46 → 44/46 | 25/48 → 26/48 |
| p4_dieukien_kenh:amrwb_12 | 36/56 → 42/56 | 28/43 → 30/43 | 9/40 → 8/40 | 31/37 → 29/37 | 34/46 → 34/46 | 16/48 → 15/48 |
| p4_dieukien_kenh:app_goi_ghi_lai | 31/56 → 32/56 | 25/43 → 26/43 | 5/40 → 5/40 | 23/37 → 23/37 | 29/46 → 29/46 | 9/48 → 10/48 |
| p4_dieukien_kenh:app_volte_ghi_cuoc_goi | 34/56 → 35/56 | 24/43 → 25/43 | 5/40 → 5/40 | 25/37 → 25/37 | 29/46 → 28/46 | 10/48 → 11/48 |
| p4_dieukien_kenh:app_whatsapp_telegram | 39/56 → 41/56 | 31/43 → 33/43 | 7/40 → 8/40 | 29/37 → 29/37 | 40/46 → 40/46 | 18/48 → 17/48 |
| p4_dieukien_kenh:app_zalo_tin_nhan | 25/56 → 29/56 | 24/43 → 27/43 | 6/40 → 5/40 | 22/37 → 24/37 | 27/46 → 26/46 | 9/48 → 8/48 |

### Tệp thật đổi trạng thái (10 tệp; + = DU mới báo, − = DU hết báo)

| | bộ | tệp | lg | fold | kênh DU | max G / ngưỡng: CU → DU | max X / ngưỡng: CU → DU |
|---|---|---|---|---|---|---|---|
| − | p4_dieukien_kenh:app_goi_ghi_lai | `p4dk_app_goi_ghi_lai_v6nat_nguyen_ban_0006` | vi | 0 | X | 0.8971 / 0.9947 → 0.9273 / 0.9935 | 0.9310 / 0.9101 → 0.9568 / 0.9570 |
| + | p4_dieukien_kenh:app_goi_ghi_lai | `p4dk_app_goi_ghi_lai_v6nat_nguyen_ban_0541` | vi | 0 | G | 0.9938 / 0.9947 → 0.9981 / 0.9935 | 0.2656 / 0.9101 → 0.2587 / 0.9570 |
| + | p4_dieukien_kenh:app_volte_ghi_cuoc_goi | `p4dk_app_volte_ghi_cuoc_goi_v6nat_nguyen_ban_0098` | vi | 0 | G | 0.9897 / 0.9947 → 0.9951 / 0.9935 | 0.7286 / 0.9101 → 0.8425 / 0.9570 |
| + | p4_dieukien_kenh:app_whatsapp_telegram | `p4dk_app_whatsapp_telegram_v6nat_nguyen_ban_0541` | vi | 0 | G | 0.9939 / 0.9947 → 0.9993 / 0.9935 | 0.0132 / 0.9101 → 0.0114 / 0.9570 |
| − | p4_dieukien_kenh:app_zalo_tin_nhan | `p4dk_app_zalo_tin_nhan_v6nat_nguyen_ban_0269` | vi | 0 | X | 0.0226 / 0.9947 → 0.0288 / 0.9935 | 0.9443 / 0.9101 → 0.8944 / 0.9570 |
| + | p4_dieukien_kenh:app_zalo_tin_nhan | `p4dk_app_zalo_tin_nhan_v6nat_nguyen_ban_0398` | vi | 0 | G | 0.9940 / 0.9947 → 0.9960 / 0.9935 | 0.0176 / 0.9101 → 0.0141 / 0.9570 |
| + | p4_dieukien_kenh:app_zalo_tin_nhan | `p4dk_app_zalo_tin_nhan_v6nat_nguyen_ban_0541` | vi | 0 | G | 0.9856 / 0.9947 → 0.9952 / 0.9935 | 0.0094 / 0.9101 → 0.0203 / 0.9570 |
| − | p4_dieukien_kenh:goc | `v6nat_nguyen_ban_0269` | vi | 0 | X | 0.0032 / 0.9947 → 0.0013 / 0.9935 | 0.9419 / 0.9101 → 0.9106 / 0.9570 |
| + | p4_dieukien_kenh:goc | `v6nat_nguyen_ban_0423` | vi | 0 | X | 0.0378 / 0.9947 → 0.0088 / 0.9935 | 0.8843 / 0.9101 → 0.9683 / 0.9570 |
| + | p4_dieukien_kenh:goc | `v6nat_nguyen_ban_0541` | vi | 0 | G | 0.9375 / 0.9947 → 0.9971 / 0.9935 | 0.0133 / 0.9101 → 0.1366 / 0.9570 |

### Mục 6b (định nghĩa #480, chỉ để thông tin)

- vu oan mỗi ngôn ngữ tăng ≤ 1 điểm % so nền cùng manifest: vi 32/258 → 36/258 (+1.55); en 3/336 → 3/336 (+0.00)
- không bộ nào thêm ≥ 3 tệp thật bị báo: không có
- ⇒ 6b (#480): **TRƯỢT**

## Kết quả (dieu kien kenh, rieng tac dong dau FT-2 thay: CU → CU' (cot «DU» = CU'))

Số tệp thật bị báo (có dòng 03) = cột «vu oan» của harness, cùng luật đếm với `tt_rows_w6b2m3lt0` (bộ thường chỉ fold 1–4, bộ điều kiện kênh đủ fold). Kênh = loại dòng 03 sinh ra (`via` của `decode_file`): G = ghép, X = xoá.

### Tổng theo ngôn ngữ

| ngôn ngữ | tệp thật | báo CU | báo DU | Δ (điểm %) | DU: chỉ G / chỉ X / cả hai | CU: chỉ G / chỉ X / cả hai |
|---|---|---|---|---|---|---|
| vi | 258 | 25 (9.7%) | 32 (12.4%) | +2.71 | 11 / 18 / 3 | 8 / 17 / 0 |
| en | 336 | 5 (1.5%) | 3 (0.9%) | -0.60 | 2 / 0 / 1 | 4 / 1 / 0 |

### Theo bộ: tệp thật bị báo CU → DU (DU tách G / X)

| bộ | vi CU → DU | vi DU G / X | en CU → DU | en DU G / X |
|---|---|---|---|---|
| p4_dieukien_kenh | - | - | - | - |
| p4_dieukien_kenh:goc | 6/43 → 6/43 | 2 / 4 | 0/56 → 0/56 | 0 / 0 |
| p4_dieukien_kenh:amrwb_12 | 4/43 → 4/43 | 3 / 2 | 2/56 → 1/56 (**-1**) | 1 / 0 |
| p4_dieukien_kenh:app_goi_ghi_lai | 4/43 → 6/43 (**+2**) | 1 / 5 | 2/56 → 1/56 (**-1**) | 1 / 1 |
| p4_dieukien_kenh:app_volte_ghi_cuoc_goi | 3/43 → 5/43 (**+2**) | 2 / 3 | 1/56 → 1/56 | 1 / 0 |
| p4_dieukien_kenh:app_whatsapp_telegram | 6/43 → 8/43 (**+2**) | 5 / 4 | 0/56 → 0/56 | 0 / 0 |
| p4_dieukien_kenh:app_zalo_tin_nhan | 2/43 → 3/43 (**+1**) | 1 / 3 | 0/56 → 0/56 | 0 / 0 |

### Bắt trên tệp sửa của bộ thực tế (thay / chèn / xoá), CU → DU

| bộ | vi thay | vi chen | vi xoa | en thay | en chen | en xoa |
|---|---|---|---|---|---|---|
| p4_dieukien_kenh:goc | 46/56 → 46/56 | 37/43 → 37/43 | 15/40 → 15/40 | 34/37 → 34/37 | 45/46 → 45/46 | 25/48 → 25/48 |
| p4_dieukien_kenh:amrwb_12 | 43/56 → 36/56 | 32/43 → 28/43 | 11/40 → 9/40 | 35/37 → 31/37 | 42/46 → 34/46 | 25/48 → 16/48 |
| p4_dieukien_kenh:app_goi_ghi_lai | 34/56 → 31/56 | 28/43 → 25/43 | 5/40 → 5/40 | 25/37 → 23/37 | 34/46 → 29/46 | 14/48 → 9/48 |
| p4_dieukien_kenh:app_volte_ghi_cuoc_goi | 36/56 → 34/56 | 27/43 → 24/43 | 8/40 → 5/40 | 26/37 → 25/37 | 32/46 → 29/46 | 15/48 → 10/48 |
| p4_dieukien_kenh:app_whatsapp_telegram | 45/56 → 39/56 | 35/43 → 31/43 | 10/40 → 7/40 | 33/37 → 29/37 | 42/46 → 40/46 | 20/48 → 18/48 |
| p4_dieukien_kenh:app_zalo_tin_nhan | 28/56 → 25/56 | 29/43 → 24/43 | 6/40 → 6/40 | 24/37 → 22/37 | 34/46 → 27/46 | 14/48 → 9/48 |

### Tệp thật đổi trạng thái (9 tệp; + = DU mới báo, − = DU hết báo)

| | bộ | tệp | lg | fold | kênh DU | max G / ngưỡng: CU → DU | max X / ngưỡng: CU → DU |
|---|---|---|---|---|---|---|---|
| − | p4_dieukien_kenh:amrwb_12 | `p4dk_amrwb_12_v6naten_nguyen_ban_0372` | en | 2 | G | 0.9240 / 0.9088 → 0.8514 / 0.9088 | 0.0074 / 0.9907 → 0.5510 / 0.9907 |
| + | p4_dieukien_kenh:app_goi_ghi_lai | `p4dk_app_goi_ghi_lai_v6nat_nguyen_ban_0042` | vi | 2 | X | 0.0001 / 0.9947 → 0.0001 / 0.9947 | 0.9003 / 0.9780 → 0.9829 / 0.9780 |
| + | p4_dieukien_kenh:app_goi_ghi_lai | `p4dk_app_goi_ghi_lai_v6nat_nguyen_ban_0201` | vi | 0 | X | 0.0469 / 0.9947 → 0.0420 / 0.9947 | 0.8567 / 0.9101 → 0.9957 / 0.9101 |
| − | p4_dieukien_kenh:app_goi_ghi_lai | `p4dk_app_goi_ghi_lai_v6naten_nguyen_ban_0465` | en | 3 | G | 0.9479 / 0.9451 → 0.8855 / 0.9451 | 0.8873 / 0.9952 → 0.9782 / 0.9952 |
| + | p4_dieukien_kenh:app_volte_ghi_cuoc_goi | `p4dk_app_volte_ghi_cuoc_goi_v6nat_nguyen_ban_0269` | vi | 0 | G | 0.0883 / 0.9947 → 0.9976 / 0.9947 | 0.8687 / 0.9101 → 0.5801 / 0.9101 |
| + | p4_dieukien_kenh:app_volte_ghi_cuoc_goi | `p4dk_app_volte_ghi_cuoc_goi_v6nat_nguyen_ban_0423` | vi | 0 | X | 0.3850 / 0.9947 → 0.4723 / 0.9947 | 0.8371 / 0.9101 → 0.9763 / 0.9101 |
| + | p4_dieukien_kenh:app_whatsapp_telegram | `p4dk_app_whatsapp_telegram_v6nat_nguyen_ban_0261` | vi | 0 | G | 0.5486 / 0.9947 → 0.9972 / 0.9947 | 0.0574 / 0.9101 → 0.1169 / 0.9101 |
| + | p4_dieukien_kenh:app_whatsapp_telegram | `p4dk_app_whatsapp_telegram_v6nat_nguyen_ban_0398` | vi | 0 | G | 0.0367 / 0.9947 → 0.9965 / 0.9947 | 0.0000 / 0.9101 → 0.0784 / 0.9101 |
| + | p4_dieukien_kenh:app_zalo_tin_nhan | `p4dk_app_zalo_tin_nhan_v6nat_nguyen_ban_0006` | vi | 0 | X | 0.0328 / 0.9947 → 0.0833 / 0.9947 | 0.8425 / 0.9101 → 0.9881 / 0.9101 |

### Mục 6b (định nghĩa #480, chỉ để thông tin)

- vu oan mỗi ngôn ngữ tăng ≤ 1 điểm % so nền cùng manifest: vi 25/258 → 32/258 (+2.71); en 5/336 → 3/336 (-0.60)
- không bộ nào thêm ≥ 3 tệp thật bị báo: không có
- ⇒ 6b (#480): **TRƯỢT**

### dm_tt.py cong (BAO_DAY_TB mục 5–7, DU − CU w6b2m3lt0; mục 6b trong mã = bản cũ «≤ 1 điểm % và ≤ 3 %», xem mục 6b #480 ở trên)

**Cổng thực tế W6B2M3DU (đặt trước, BAO_DAY_TB.md) − ứng viên W6B2M3** (nền vft4v, bao_kv, τ vi bỏ VSS)

- 5. catlang_B en vu oan ≤ 3/23, ICSI en vu oan ≤ 5/100: catlang_B 2/23 → 2/23; ICSI 5/100 → 6/100 ❌
- 6a. gộp: xoá vi tăng (kiểm dấu theo ô p ≤ 0,05): 131/553 → 128/553, ô tăng / giảm 3/5, p 0.855 ❌
- 6b. gộp: vu oan mỗi ngôn ngữ tăng ≤ 1 điểm % và ≤ 3 %: vi 51/1590 → 65/1590; en 24/1078 → 20/1078 ❌
- 7. không ô bắt nào tụt > 2 điểm % và > 1 tệp: 25 ô
  - p4_dieukien_kenh:amrwb_12 vi chen: 32/43 → 30/43
  - p4_dieukien_kenh:amrwb_12 vi xoa: 11/40 → 8/40
  - p4_dieukien_kenh:amrwb_12 en thay: 35/37 → 29/37
  - p4_dieukien_kenh:amrwb_12 en chen: 42/46 → 34/46
  - p4_dieukien_kenh:amrwb_12 en xoa: 25/48 → 15/48
  - p4_dieukien_kenh:app_goi_ghi_lai vi thay: 34/56 → 32/56
  - p4_dieukien_kenh:app_goi_ghi_lai vi chen: 28/43 → 26/43
  - p4_dieukien_kenh:app_goi_ghi_lai en thay: 25/37 → 23/37
  - p4_dieukien_kenh:app_goi_ghi_lai en chen: 34/46 → 29/46
  - p4_dieukien_kenh:app_goi_ghi_lai en xoa: 14/48 → 10/48
  - p4_dieukien_kenh:app_volte_ghi_cuoc_goi vi chen: 27/43 → 25/43
  - p4_dieukien_kenh:app_volte_ghi_cuoc_goi vi xoa: 8/40 → 5/40
  - p4_dieukien_kenh:app_volte_ghi_cuoc_goi en chen: 32/46 → 28/46
  - p4_dieukien_kenh:app_volte_ghi_cuoc_goi en xoa: 15/48 → 11/48
  - p4_dieukien_kenh:app_whatsapp_telegram vi thay: 45/56 → 41/56
  - p4_dieukien_kenh:app_whatsapp_telegram vi chen: 35/43 → 33/43
  - p4_dieukien_kenh:app_whatsapp_telegram vi xoa: 10/40 → 8/40
  - p4_dieukien_kenh:app_whatsapp_telegram en thay: 33/37 → 29/37
  - p4_dieukien_kenh:app_whatsapp_telegram en chen: 42/46 → 40/46
  - p4_dieukien_kenh:app_whatsapp_telegram en xoa: 20/48 → 17/48
  - p4_dieukien_kenh:app_zalo_tin_nhan vi chen: 29/43 → 27/43
  - p4_dieukien_kenh:app_zalo_tin_nhan en chen: 34/46 → 26/46
  - p4_dieukien_kenh:app_zalo_tin_nhan en xoa: 14/48 → 8/48
  - p4_xoakhop_mophong vi chen: 14/29 → 12/29
  - p4_tachkenh en xoa: 171/392 → 162/392 ❌

⇒ **W6B2M3DU thực tế: TRƯỢT**


**Cổng thực tế W6B2M3DU (đặt trước, BAO_DAY_TB.md) − ứng viên W6B2M3** (nền vft4v, bao_kv, τ vi bỏ VSS)

- 5. catlang_B en vu oan ≤ 3/23, ICSI en vu oan ≤ 5/100: catlang_B 2/23 → 2/23; ICSI 5/100 → 6/100 ❌
- 6a. gộp: xoá en tăng (kiểm dấu theo ô p ≤ 0,05): 330/901 → 293/901, ô tăng / giảm 1/8, p 0.998 ❌
- 6b. gộp: vu oan mỗi ngôn ngữ tăng ≤ 1 điểm % và ≤ 3 %: vi 51/1590 → 65/1590; en 24/1078 → 20/1078 ❌
- 7. không ô bắt nào tụt > 2 điểm % và > 1 tệp: 25 ô
  - p4_dieukien_kenh:amrwb_12 vi chen: 32/43 → 30/43
  - p4_dieukien_kenh:amrwb_12 vi xoa: 11/40 → 8/40
  - p4_dieukien_kenh:amrwb_12 en thay: 35/37 → 29/37
  - p4_dieukien_kenh:amrwb_12 en chen: 42/46 → 34/46
  - p4_dieukien_kenh:amrwb_12 en xoa: 25/48 → 15/48
  - p4_dieukien_kenh:app_goi_ghi_lai vi thay: 34/56 → 32/56
  - p4_dieukien_kenh:app_goi_ghi_lai vi chen: 28/43 → 26/43
  - p4_dieukien_kenh:app_goi_ghi_lai en thay: 25/37 → 23/37
  - p4_dieukien_kenh:app_goi_ghi_lai en chen: 34/46 → 29/46
  - p4_dieukien_kenh:app_goi_ghi_lai en xoa: 14/48 → 10/48
  - p4_dieukien_kenh:app_volte_ghi_cuoc_goi vi chen: 27/43 → 25/43
  - p4_dieukien_kenh:app_volte_ghi_cuoc_goi vi xoa: 8/40 → 5/40
  - p4_dieukien_kenh:app_volte_ghi_cuoc_goi en chen: 32/46 → 28/46
  - p4_dieukien_kenh:app_volte_ghi_cuoc_goi en xoa: 15/48 → 11/48
  - p4_dieukien_kenh:app_whatsapp_telegram vi thay: 45/56 → 41/56
  - p4_dieukien_kenh:app_whatsapp_telegram vi chen: 35/43 → 33/43
  - p4_dieukien_kenh:app_whatsapp_telegram vi xoa: 10/40 → 8/40
  - p4_dieukien_kenh:app_whatsapp_telegram en thay: 33/37 → 29/37
  - p4_dieukien_kenh:app_whatsapp_telegram en chen: 42/46 → 40/46
  - p4_dieukien_kenh:app_whatsapp_telegram en xoa: 20/48 → 17/48
  - p4_dieukien_kenh:app_zalo_tin_nhan vi chen: 29/43 → 27/43
  - p4_dieukien_kenh:app_zalo_tin_nhan en chen: 34/46 → 26/46
  - p4_dieukien_kenh:app_zalo_tin_nhan en xoa: 14/48 → 8/48
  - p4_xoakhop_mophong vi chen: 14/29 → 12/29
  - p4_tachkenh en xoa: 171/392 → 162/392 ❌

⇒ **W6B2M3DU thực tế: TRƯỢT**

## Kết quả (giải mã A2X + A1R, thước cuối: CU → DU)

Số tệp thật bị báo (có dòng 03) = cột «vu oan» của harness, cùng luật đếm với `tt_rows_w6b2m3lt0` (bộ thường chỉ fold 1–4, bộ điều kiện kênh đủ fold). Kênh = loại dòng 03 sinh ra (`via` của `decode_file`): G = ghép, X = xoá.

### Tổng theo ngôn ngữ

| ngôn ngữ | tệp thật | báo CU | báo DU | Δ (điểm %) | DU: chỉ G / chỉ X / cả hai | CU: chỉ G / chỉ X / cả hai |
|---|---|---|---|---|---|---|
| vi | 1590 | 35 (2.2%) | 57 (3.6%) | +1.38 | 29 / 21 / 7 | 15 / 20 / 0 |
| en | 1078 | 27 (2.5%) | 23 (2.1%) | -0.37 | 19 / 2 / 2 | 23 / 4 / 0 |

### Theo bộ: tệp thật bị báo CU → DU (DU tách G / X)

| bộ | vi CU → DU | vi DU G / X | en CU → DU | en DU G / X |
|---|---|---|---|---|
| p4_tepdai_dev_vi | 6/52 → 7/52 (**+1**) | 5 / 4 | - | - |
| p4_tepdai_dev_en | - | - | 0/19 → 0/19 | 0 / 0 |
| p4_vangtruoc | 0/13 → 0/13 | 0 / 0 | 1/50 → 1/50 | 0 / 1 |
| p4_that_ngoai_icsi | - | - | 9/100 → 5/100 (**-4**) | 5 / 0 |
| p4_that_ngoai_cven | - | - | 1/150 → 1/150 | 1 / 0 |
| p4_that_ngoai_vlsp | 0/150 → 0/150 | 0 / 0 | - | - |
| p4_that_ngoai_vlsp2 | 2/150 → 2/150 | 0 / 2 | - | - |
| p4_that_ngoai_fosd | 0/150 → 0/150 | 0 / 0 | - | - |
| p4_that_ngoai_fosd2 | 0/150 → 0/150 | 0 / 0 | - | - |
| p4_that_ngoai_yodas2 | 4/135 → 7/135 (**+3**) | 5 / 2 | - | - |
| p4_that_ngoai_cvvi | 0/150 → 0/150 | 0 / 0 | - | - |
| p4_that_ngoai_datahive | 0/117 → 0/117 | 0 / 0 | - | - |
| p4_suatay_claude | - | - | - | - |
| p4_suatay_mophong | - | - | - | - |
| p4_dieukien_kenh | - | - | - | - |
| p4_dieukien_kenh:goc | 4/43 → 6/43 (**+2**) | 2 / 4 | 0/56 → 0/56 | 0 / 0 |
| p4_dieukien_kenh:amrwb_12 | 3/43 → 4/43 (**+1**) | 3 / 2 | 1/56 → 2/56 (**+1**) | 2 / 0 |
| p4_dieukien_kenh:app_goi_ghi_lai | 2/43 → 6/43 (**+4**) | 3 / 4 | 2/56 → 2/56 | 2 / 1 |
| p4_dieukien_kenh:app_volte_ghi_cuoc_goi | 2/43 → 5/43 (**+3**) | 3 / 3 | 1/56 → 1/56 | 1 / 0 |
| p4_dieukien_kenh:app_whatsapp_telegram | 4/43 → 9/43 (**+5**) | 6 / 4 | 0/56 → 0/56 | 0 / 0 |
| p4_dieukien_kenh:app_zalo_tin_nhan | 1/43 → 3/43 (**+2**) | 2 / 2 | 0/56 → 1/56 (**+1**) | 1 / 0 |
| p4_catlang_B | 0/13 → 0/13 | 0 / 0 | 2/23 → 1/23 (**-1**) | 0 / 1 |
| p4_xoakhop_mophong | - | - | - | - |
| p4_tachkenh | 7/252 → 8/252 (**+1**) | 7 / 1 | 10/400 → 9/400 (**-1**) | 9 / 1 |

### Bắt trên tệp sửa của bộ thực tế (thay / chèn / xoá), CU → DU

| bộ | vi thay | vi chen | vi xoa | en thay | en chen | en xoa |
|---|---|---|---|---|---|---|
| p4_tepdai_dev_vi | 34/52 → 33/52 | 29/50 → 30/50 | 7/50 → 4/50 | - | - | - |
| p4_tepdai_dev_en | - | - | - | 16/19 → 16/19 | 11/19 → 13/19 | 13/19 → 10/19 |
| p4_vangtruoc | 2/9 → 2/9 | 3/6 → 3/6 | 1/3 → 1/3 | 3/3 → 3/3 | 18/24 → 18/24 | 5/33 → 4/33 |
| p4_suatay_claude | 12/21 → 13/21 | 6/14 → 7/14 | 8/19 → 8/19 | 13/23 → 12/23 | 16/24 → 16/24 | 11/23 → 11/23 |
| p4_suatay_mophong | 10/32 → 11/32 | 10/34 → 11/34 | 0/7 → 0/7 | 28/115 → 27/115 | 26/107 → 27/107 | 3/29 → 4/29 |
| p4_dieukien_kenh:goc | 47/56 → 48/56 | 36/43 → 36/43 | 12/40 → 13/40 | 33/37 → 33/37 | 45/46 → 44/46 | 24/48 → 26/48 |
| p4_dieukien_kenh:amrwb_12 | 42/56 → 40/56 | 32/43 → 29/43 | 9/40 → 8/40 | 36/37 → 34/37 | 41/46 → 39/46 | 23/48 → 12/48 |
| p4_dieukien_kenh:app_goi_ghi_lai | 34/56 → 32/56 | 28/43 → 25/43 | 5/40 → 5/40 | 29/37 → 30/37 | 35/46 → 32/46 | 14/48 → 8/48 |
| p4_dieukien_kenh:app_volte_ghi_cuoc_goi | 35/56 → 33/56 | 26/43 → 24/43 | 6/40 → 4/40 | 28/37 → 28/37 | 35/46 → 32/46 | 14/48 → 10/48 |
| p4_dieukien_kenh:app_whatsapp_telegram | 43/56 → 40/56 | 33/43 → 34/43 | 9/40 → 6/40 | 32/37 → 32/37 | 43/46 → 40/46 | 20/48 → 14/48 |
| p4_dieukien_kenh:app_zalo_tin_nhan | 28/56 → 26/56 | 29/43 → 24/43 | 5/40 → 3/40 | 24/37 → 24/37 | 36/46 → 30/46 | 10/48 → 8/48 |
| p4_catlang_B | 10/24 → 9/24 | 7/20 → 7/20 | 5/20 → 5/20 | 0/12 → 0/12 | 12/32 → 12/32 | 2/36 → 1/36 |
| p4_xoakhop_mophong | 8/25 → 8/25 | 9/29 → 11/29 | 2/30 → 2/30 | 45/99 → 43/99 | 33/82 → 32/82 | 6/81 → 3/81 |
| p4_tachkenh | - | - | 48/184 → 48/184 | - | - | 151/392 → 152/392 |

### Tệp thật đổi trạng thái (38 tệp; + = DU mới báo, − = DU hết báo)

| | bộ | tệp | lg | fold | kênh DU | max G / ngưỡng: CU → DU | max X / ngưỡng: CU → DU |
|---|---|---|---|---|---|---|---|
| − | p4_catlang_B | `p4clb_rl_v6naten_nguyen_ban_0415` | en | 2 | X | 0.0001 / 0.8301 → 0.0001 / 0.9707 | 0.9953 / 0.9907 → 0.9919 / 0.9937 |
| + | p4_dieukien_kenh:amrwb_12 | `p4dk_amrwb_12_v6nat_nguyen_ban_0589` | vi | 0 | GX | 0.9763 / 0.9951 → 0.9984 / 0.9980 | 0.9551 / 0.9658 → 0.9968 / 0.9570 |
| + | p4_dieukien_kenh:amrwb_12 | `p4dk_amrwb_12_v6naten_nguyen_ban_0066` | en | 4 | G | 0.0001 / 0.6050 → 0.3474 / 0.7739 | 0.0000 / 0.9990 → 0.7004 / 0.9980 |
| + | p4_dieukien_kenh:app_goi_ghi_lai | `p4dk_app_goi_ghi_lai_v6nat_nguyen_ban_0006` | vi | 0 | X | 0.7053 / 0.9951 → 0.9273 / 0.9980 | 0.9562 / 0.9658 → 0.9568 / 0.9570 |
| + | p4_dieukien_kenh:app_goi_ghi_lai | `p4dk_app_goi_ghi_lai_v6nat_nguyen_ban_0201` | vi | 0 | X | 0.0469 / 0.9951 → 0.0682 / 0.9980 | 0.8567 / 0.9658 → 0.9971 / 0.9570 |
| + | p4_dieukien_kenh:app_goi_ghi_lai | `p4dk_app_goi_ghi_lai_v6nat_nguyen_ban_0269` | vi | 0 | X | 0.0053 / 0.9951 → 0.0350 / 0.9980 | 0.9169 / 0.9658 → 0.9579 / 0.9570 |
| + | p4_dieukien_kenh:app_goi_ghi_lai | `p4dk_app_goi_ghi_lai_v6nat_nguyen_ban_0541` | vi | 0 | G | 0.7430 / 0.9951 → 0.9981 / 0.9980 | 0.8680 / 0.9658 → 0.2587 / 0.9570 |
| + | p4_dieukien_kenh:app_volte_ghi_cuoc_goi | `p4dk_app_volte_ghi_cuoc_goi_v6nat_nguyen_ban_0114` | vi | 4 | G | 0.9913 / 0.9946 → 0.9998 / 0.9912 | 0.0000 / 0.9780 → 0.1308 / 0.9814 |
| + | p4_dieukien_kenh:app_volte_ghi_cuoc_goi | `p4dk_app_volte_ghi_cuoc_goi_v6nat_nguyen_ban_0269` | vi | 0 | G | 0.0883 / 0.9951 → 0.9995 / 0.9980 | 0.8687 / 0.9658 → 0.5353 / 0.9570 |
| + | p4_dieukien_kenh:app_volte_ghi_cuoc_goi | `p4dk_app_volte_ghi_cuoc_goi_v6nat_nguyen_ban_0423` | vi | 0 | X | 0.3850 / 0.9951 → 0.0956 / 0.9980 | 0.8371 / 0.9658 → 0.9742 / 0.9570 |
| + | p4_dieukien_kenh:app_whatsapp_telegram | `p4dk_app_whatsapp_telegram_v6nat_nguyen_ban_0141` | vi | 1 | G | 0.9931 / 0.9897 → 0.9991 / 0.9912 | 0.7075 / 0.9780 → 0.5219 / 0.9814 |
| + | p4_dieukien_kenh:app_whatsapp_telegram | `p4dk_app_whatsapp_telegram_v6nat_nguyen_ban_0261` | vi | 0 | G | 0.5486 / 0.9951 → 0.9988 / 0.9980 | 0.0574 / 0.9658 → 0.0177 / 0.9570 |
| + | p4_dieukien_kenh:app_whatsapp_telegram | `p4dk_app_whatsapp_telegram_v6nat_nguyen_ban_0269` | vi | 0 | X | 0.9684 / 0.9951 → 0.9549 / 0.9980 | 0.9643 / 0.9658 → 0.9878 / 0.9570 |
| + | p4_dieukien_kenh:app_whatsapp_telegram | `p4dk_app_whatsapp_telegram_v6nat_nguyen_ban_0398` | vi | 0 | G | 0.0367 / 0.9951 → 0.9979 / 0.9980 | 0.0000 / 0.9658 → 0.0108 / 0.9570 |
| + | p4_dieukien_kenh:app_whatsapp_telegram | `p4dk_app_whatsapp_telegram_v6nat_nguyen_ban_0541` | vi | 0 | G | 0.9936 / 0.9951 → 0.9993 / 0.9980 | 0.0076 / 0.9658 → 0.0114 / 0.9570 |
| + | p4_dieukien_kenh:app_zalo_tin_nhan | `p4dk_app_zalo_tin_nhan_v6nat_nguyen_ban_0006` | vi | 0 | X | 0.0328 / 0.9951 → 0.6754 / 0.9980 | 0.8425 / 0.9658 → 0.9918 / 0.9570 |
| − | p4_dieukien_kenh:app_zalo_tin_nhan | `p4dk_app_zalo_tin_nhan_v6nat_nguyen_ban_0269` | vi | 0 | X | 0.0157 / 0.9951 → 0.0288 / 0.9980 | 0.9662 / 0.9658 → 0.8944 / 0.9570 |
| + | p4_dieukien_kenh:app_zalo_tin_nhan | `p4dk_app_zalo_tin_nhan_v6nat_nguyen_ban_0541` | vi | 0 | G | 0.6966 / 0.9951 → 0.9952 / 0.9980 | 0.0029 / 0.9658 → 0.0203 / 0.9570 |
| + | p4_dieukien_kenh:app_zalo_tin_nhan | `p4dk_app_zalo_tin_nhan_v6nat_nguyen_ban_0589` | vi | 0 | GX | 0.0978 / 0.9951 → 0.9991 / 0.9980 | 0.9627 / 0.9658 → 0.9918 / 0.9570 |
| + | p4_dieukien_kenh:app_zalo_tin_nhan | `p4dk_app_zalo_tin_nhan_v6naten_nguyen_ban_0004` | en | 1 | G | 0.0001 / 0.8301 → 0.7156 / 0.9707 | 0.0000 / 0.9995 → 0.0058 / 0.9995 |
| + | p4_dieukien_kenh:goc | `v6nat_nguyen_ban_0141` | vi | 1 | G | 0.9946 / 0.9897 → 0.9980 / 0.9912 | 0.3281 / 0.9780 → 0.3235 / 0.9814 |
| + | p4_dieukien_kenh:goc | `v6nat_nguyen_ban_0423` | vi | 0 | X | 0.0378 / 0.9951 → 0.0088 / 0.9980 | 0.8843 / 0.9658 → 0.9683 / 0.9570 |
| − | p4_tachkenh | `p4tk_aac32_only_v6nat_nguyen_ban_0114` | vi | 4 | G | 0.9208 / 0.9946 → 0.9438 / 0.9912 | 0.0000 / 0.9780 → 0.0000 / 0.9814 |
| + | p4_tachkenh | `p4tk_aac32_only_v6nat_nguyen_ban_0141` | vi | 1 | G | 0.9930 / 0.9897 → 0.9957 / 0.9912 | 0.2617 / 0.9780 → 0.5341 / 0.9814 |
| + | p4_tachkenh | `p4tk_amrwb_dtx_v6nat_nguyen_ban_0565` | vi | 4 | G | 0.9868 / 0.9946 → 0.9920 / 0.9912 | 0.8828 / 0.9780 → 0.8371 / 0.9814 |
| − | p4_tachkenh | `p4tk_amrwb_dtx_v6naten_nguyen_ban_0265` | en | 2 | G | 0.9218 / 0.9663 → 0.8893 / 0.9707 | 0.0752 / 0.9907 → 0.0093 / 0.9937 |
| + | p4_tepdai_dev_vi | `p4td_that_yt_pm5USLI87_0_l05` | vi | 1 | G | 0.9782 / 0.9897 → 0.9921 / 0.9912 | 0.2545 / 0.9780 → 0.2887 / 0.9814 |
| − | p4_that_ngoai_icsi | `p4tn_icsi_Bed002_063700` | en | 1 | G | 0.2242 / 0.9663 → 0.2817 / 0.9707 | 0.0921 / 0.9995 → 0.0848 / 0.9995 |
| − | p4_that_ngoai_icsi | `p4tn_icsi_Bed002_190900` | en | 1 | G | 0.4109 / 0.9663 → 0.3225 / 0.9707 | 0.0000 / 0.9995 → 0.0000 / 0.9995 |
| − | p4_that_ngoai_icsi | `p4tn_icsi_Bed002_243700` | en | 1 | G | 0.9759 / 0.9663 → 0.9696 / 0.9707 | 0.0000 / 0.9995 → 0.0000 / 0.9995 |
| − | p4_that_ngoai_icsi | `p4tn_icsi_Bmr005_087700` | en | 4 | G | 0.0405 / 0.6050 → 0.0403 / 0.7739 | 0.0720 / 0.9990 → 0.0642 / 0.9980 |
| − | p4_that_ngoai_icsi | `p4tn_icsi_Bmr005_259300` | en | 4 | G | 0.1902 / 0.8652 → 0.1808 / 0.7739 | 0.4999 / 0.9990 → 0.1626 / 0.9980 |
| − | p4_that_ngoai_icsi | `p4tn_icsi_Bmr005_296500` | en | 4 | G | 0.2866 / 0.8652 → 0.4227 / 0.7739 | 0.0000 / 0.9990 → 0.0000 / 0.9980 |
| + | p4_that_ngoai_icsi | `p4tn_icsi_Bmr005_391300` | en | 4 | G | 0.8601 / 0.8652 → 0.8119 / 0.7739 | 0.0334 / 0.9990 → 0.0399 / 0.9980 |
| + | p4_that_ngoai_icsi | `p4tn_icsi_Bmr005_393700` | en | 4 | G | 0.8587 / 0.8652 → 0.7849 / 0.7739 | 0.0160 / 0.9990 → 0.0131 / 0.9980 |
| + | p4_that_ngoai_yodas2 | `p4tn_yodas2_YBUlEbz_5nE_006100` | vi | 1 | G | 0.9929 / 0.9897 → 0.9954 / 0.9912 | 0.0000 / 0.9780 → 0.0000 / 0.9814 |
| + | p4_that_ngoai_yodas2 | `p4tn_yodas2_YEm8_8kVtrY_094900` | vi | 1 | G | 0.9936 / 0.9897 → 0.9964 / 0.9912 | 0.0218 / 0.9780 → 0.0143 / 0.9814 |
| + | p4_that_ngoai_yodas2 | `p4tn_yodas2_Y_B6CX8zVuo_043300` | vi | 1 | G | 0.9884 / 0.9897 → 0.9938 / 0.9912 | 0.0595 / 0.9780 → 0.0403 / 0.9814 |

### Mục 6b (định nghĩa #480, chỉ để thông tin)

- vu oan mỗi ngôn ngữ tăng ≤ 1 điểm % so nền cùng manifest: vi 35/1590 → 57/1590 (+1.38); en 27/1078 → 23/1078 (-0.37)
- không bộ nào thêm ≥ 3 tệp thật bị báo: p4_that_ngoai_yodas2 vi: +3; p4_dieukien_kenh:app_goi_ghi_lai vi: +4; p4_dieukien_kenh:app_volte_ghi_cuoc_goi vi: +3; p4_dieukien_kenh:app_whatsapp_telegram vi: +5
- ⇒ 6b (#480): **TRƯỢT**

## Kết quả (giải mã A2X + A1R, điều kiện kênh, CÙNG đầu FT-2 thay: CU' → DU)

Số tệp thật bị báo (có dòng 03) = cột «vu oan» của harness, cùng luật đếm với `tt_rows_w6b2m3lt0` (bộ thường chỉ fold 1–4, bộ điều kiện kênh đủ fold). Kênh = loại dòng 03 sinh ra (`via` của `decode_file`): G = ghép, X = xoá.

### Tổng theo ngôn ngữ

| ngôn ngữ | tệp thật | báo CU | báo DU | Δ (điểm %) | DU: chỉ G / chỉ X / cả hai | CU: chỉ G / chỉ X / cả hai |
|---|---|---|---|---|---|---|
| vi | 258 | 29 (11.2%) | 33 (12.8%) | +1.55 | 14 / 14 / 5 | 12 / 12 / 5 |
| en | 336 | 7 (2.1%) | 6 (1.8%) | -0.30 | 5 / 0 / 1 | 6 / 0 / 1 |

### Theo bộ: tệp thật bị báo CU → DU (DU tách G / X)

| bộ | vi CU → DU | vi DU G / X | en CU → DU | en DU G / X |
|---|---|---|---|---|
| p4_dieukien_kenh | - | - | - | - |
| p4_dieukien_kenh:goc | 4/43 → 6/43 (**+2**) | 2 / 4 | 0/56 → 0/56 | 0 / 0 |
| p4_dieukien_kenh:amrwb_12 | 4/43 → 4/43 | 3 / 2 | 2/56 → 2/56 | 2 / 0 |
| p4_dieukien_kenh:app_goi_ghi_lai | 5/43 → 6/43 (**+1**) | 3 / 4 | 2/56 → 2/56 | 2 / 1 |
| p4_dieukien_kenh:app_volte_ghi_cuoc_goi | 5/43 → 5/43 | 3 / 3 | 2/56 → 1/56 (**-1**) | 1 / 0 |
| p4_dieukien_kenh:app_whatsapp_telegram | 8/43 → 9/43 (**+1**) | 6 / 4 | 0/56 → 0/56 | 0 / 0 |
| p4_dieukien_kenh:app_zalo_tin_nhan | 3/43 → 3/43 | 2 / 2 | 1/56 → 1/56 | 1 / 0 |

### Bắt trên tệp sửa của bộ thực tế (thay / chèn / xoá), CU → DU

| bộ | vi thay | vi chen | vi xoa | en thay | en chen | en xoa |
|---|---|---|---|---|---|---|
| p4_dieukien_kenh:goc | 47/56 → 48/56 | 36/43 → 36/43 | 12/40 → 13/40 | 33/37 → 33/37 | 45/46 → 44/46 | 24/48 → 26/48 |
| p4_dieukien_kenh:amrwb_12 | 36/56 → 40/56 | 28/43 → 29/43 | 8/40 → 8/40 | 35/37 → 34/37 | 39/46 → 39/46 | 16/48 → 12/48 |
| p4_dieukien_kenh:app_goi_ghi_lai | 30/56 → 32/56 | 25/43 → 25/43 | 5/40 → 5/40 | 31/37 → 30/37 | 35/46 → 32/46 | 8/48 → 8/48 |
| p4_dieukien_kenh:app_volte_ghi_cuoc_goi | 33/56 → 33/56 | 24/43 → 24/43 | 3/40 → 4/40 | 31/37 → 28/37 | 35/46 → 32/46 | 9/48 → 10/48 |
| p4_dieukien_kenh:app_whatsapp_telegram | 38/56 → 40/56 | 31/43 → 34/43 | 5/40 → 6/40 | 34/37 → 32/37 | 40/46 → 40/46 | 16/48 → 14/48 |
| p4_dieukien_kenh:app_zalo_tin_nhan | 24/56 → 26/56 | 24/43 → 24/43 | 4/40 → 3/40 | 25/37 → 24/37 | 33/46 → 30/46 | 9/48 → 8/48 |

### Tệp thật đổi trạng thái (7 tệp; + = DU mới báo, − = DU hết báo)

| | bộ | tệp | lg | fold | kênh DU | max G / ngưỡng: CU → DU | max X / ngưỡng: CU → DU |
|---|---|---|---|---|---|---|---|
| + | p4_dieukien_kenh:app_goi_ghi_lai | `p4dk_app_goi_ghi_lai_v6nat_nguyen_ban_0006` | vi | 0 | X | 0.8971 / 0.9951 → 0.9273 / 0.9980 | 0.9310 / 0.9658 → 0.9568 / 0.9570 |
| − | p4_dieukien_kenh:app_goi_ghi_lai | `p4dk_app_goi_ghi_lai_v6nat_nguyen_ban_0042` | vi | 2 | X | 0.0001 / 0.9951 → 0.0001 / 0.9980 | 0.9829 / 0.9780 → 0.9863 / 0.9897 |
| + | p4_dieukien_kenh:app_goi_ghi_lai | `p4dk_app_goi_ghi_lai_v6nat_nguyen_ban_0269` | vi | 0 | X | 0.0099 / 0.9951 → 0.0350 / 0.9980 | 0.9252 / 0.9658 → 0.9579 / 0.9570 |
| − | p4_dieukien_kenh:app_volte_ghi_cuoc_goi | `p4dk_app_volte_ghi_cuoc_goi_v6naten_nguyen_ban_0047` | en | 4 | G | 0.7919 / 0.8652 → 0.6215 / 0.7739 | 0.0113 / 0.9990 → 0.0140 / 0.9980 |
| + | p4_dieukien_kenh:app_whatsapp_telegram | `p4dk_app_whatsapp_telegram_v6nat_nguyen_ban_0541` | vi | 0 | G | 0.9939 / 0.9951 → 0.9993 / 0.9980 | 0.0132 / 0.9658 → 0.0114 / 0.9570 |
| + | p4_dieukien_kenh:goc | `v6nat_nguyen_ban_0141` | vi | 1 | G | 0.9946 / 0.9897 → 0.9980 / 0.9912 | 0.3281 / 0.9780 → 0.3235 / 0.9814 |
| + | p4_dieukien_kenh:goc | `v6nat_nguyen_ban_0423` | vi | 0 | X | 0.0378 / 0.9951 → 0.0088 / 0.9980 | 0.8843 / 0.9658 → 0.9683 / 0.9570 |

### Mục 6b (định nghĩa #480, chỉ để thông tin)

- vu oan mỗi ngôn ngữ tăng ≤ 1 điểm % so nền cùng manifest: vi 29/258 → 33/258 (+1.55); en 7/336 → 6/336 (-0.30)
- không bộ nào thêm ≥ 3 tệp thật bị báo: không có
- ⇒ 6b (#480): **TRƯỢT**

