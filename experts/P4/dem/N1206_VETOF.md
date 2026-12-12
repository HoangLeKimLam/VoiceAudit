# N1206 VETOF — phủ quyết ở mức CẢ TỆP: «tệp có lưới codec liền mạch thì không có vết cắt»

Viết cho Long và phiên chính. Cổng đặt trước + tham số khoá: `lanes/P4/moi_0612/BAO_VETOF.md`. Mã: `experts/P4/n1206/vetof/vetof.py` (`chon`, `dinh_gia`, `dung`, `a1r`, `bao`), `chan_doan.py` (chẩn đoán sau định giá). Số thô: `experts/P4/cache/n1206_vetof/` (`chon_{vi,en}.md|json`, `quyet_{vi,en}.json`, `tk_{vi,en}.json`, `dinh_gia.md|json`, `chan_doan.md`).

**Kết luận: TRƯỢT cả vi lẫn en ở bước định giá ⇒ đóng cả hai ngôn ngữ.** Không dựng OOF / bound, không chạy thước cuối, không xếp job nào.

| cổng (đặt sẵn) | vi | en |
|---|---|---|
| VF1: tệp sửa đang bắt bị coi liền mạch ≤ 3 % | **0,0823 TRƯỢT** (0,082 / 0,087 / 0,078) | **0,0305 TRƯỢT** (0,031 / 0,031 / 0,030) |
| VF2: top 10 thật mỗi kênh (hợp) bị coi liền mạch ≥ 40 % | 0,415 ĐẠT (0,389 / 0,412 / 0,444) | **0,219 TRƯỢT** (0,235 / 0,211 / 0,211) |
| ⇒ | **TRƯỢT** | **TRƯỢT** |

Hai lý do, mỗi ngôn ngữ một cái, đều là giới hạn vật lý chứ không phải tham số:
- **vi — mã hoá lại SAU khi sửa tạo một lưới MỚI liền mạch.** Tệp kỹ có bước `tay_aac_64` / `tay_aac_128` / `tay_mp3_96` mang một lưới mới phủ toàn tệp, mà bộ dò thấy dưới giả thuyết 44,1k/1024 (AAC) hoặc 44,1k/576 (MP3), không có bước nhảy nào. Lưới nguồn thì đã bị room tone xoá (A3R). Về thống kê lưới, tệp này giống hệt tệp thật nén một lần. 68 / 79 tệp sửa đang bắt bị hạ nhầm là tệp kỹ.
- **en — các tệp thật ghim ngưỡng phần lớn là edacc, không có lưới** (0 / 182 tệp edacc liền mạch). VF2 chỉ chạm được các tệp voxp trong top 10.

## 1. Bản (khoá trước khi nhìn tệp sửa)

- Tệp liền mạch ⇔ zg của giả thuyết thắng ≥ G VÀ z max cả tệp (giả thuyết có zg ≥ 8, cộng giả thuyết thắng) < Zf.
- Luật nếu qua: mọi khung > 0,5 ở cột xoá (vi MULCQG_DU, en nền) và cột ghép (`fbgme3`) trừ logit V = 5.
- Nguồn z: `n1206_luoimuk` (vi) / `n1206_luoimuke` (en).
- zg và vết cắt tự tạo: không cache sản phẩm nào có zg của 4 giả thuyết cũ, và hàng đợi đang kín. Vì vậy tôi **ĐỌC (không ghi)** cache trích của luồng VETO1 `cache/n1206_veto1/{vi2_s*of3,en2_s0of1}.pkl`. Cache này cùng giả thuyết, cùng `z_cat`, có 2 vết cắt tự tạo / tệp thật: `thang` nối thẳng và `fade` crossfade 20–50 ms.
- Kiểm khớp z max VETO1 ↔ cache sản phẩm:
  - en: 2 239 tệp, lệch 0.
  - vi: 1 932 tệp, 185 tệp lệch > 0,01, max 0,549. Đây là nhiễu fp32 do cắt lô khác nhau; luật dùng z sản phẩm.
- Chọn (G, Zf) trên lưới đặt trước G {5, 8, 12, 16, 20, 30} × Zf {2,5 … 8}. Chọn lồng theo fold, chỉ dùng tệp thật + vết cắt tự tạo. Ràng buộc: mỗi kiểu cắt ≤ 2 % bị coi liền mạch (trong số zg ≥ G). Mục tiêu: nhiều tệp thật liền mạch nhất.

| lg | (G, Zf) theo fold 0–4 | bộ qua ràng buộc / fold | tệp thật liền mạch (ngoài fold) | vết cắt bị coi liền mạch (ngoài fold) thang / fade |
|---|---|---|---|---|
| vi | (12; 2,5) (12; 3) (8; 2,5) (12; 2,5) (12; 2,5) | 4–7 / 48 | 330 / 521 = 0,633 (celeb 0,65, vsasv 0,69, vox 0,42) | 5 / 365 = 0,014 · 8 / 365 = 0,022 |
| en | (20; 2,5) (12; 2,5) ×4 | 40 / 48 | 389 / 639 = 0,609 (voxp 389 / 392, edacc 0 / 182, ami 0 / 65) | 3 / 389 = 0,008 · 4 / 389 = 0,010 |

Zf 2,5 là mép dưới của lưới đặt trước. Tôi không mở rộng lưới sau khi thấy kết quả.

## 2. Định giá trên nhãn thật (chạy một lần, 22:26)

Nguồn mối: records thước cuối A2X + A1R nền DU của BAC1 (`VA_i8du/…/n1206_bac1/rec_nen_<s>.pkl`). Chỉ tính tệp `goc`, tức pool đặt ngưỡng và tập có cache lưới. «Bắt» = có dòng cùng loại `seg_match`.

| lg | nền | tệp sửa đang bắt | bị coi liền mạch | top 10 thật (hợp 2 kênh) liền mạch |
|---|---|---|---|---|
| vi | vft4v / s1 / s2 | 864 / 842 / 845 | 71 / 73 / 66 | 7 / 18 · 7 / 17 · 8 / 18 |
| en | vft4v / s1 / s2 | 1 211 / 1 221 / 1 207 | 37 / 38 / 36 | 4 / 17 · 4 / 19 · 4 / 19 |

Top 10 thật liền mạch:
- vi: `0126` (tệp ghim xoá số 1), `vsasv_0045`, `0229`, `0247`, `0339`, `0319`, `vsasv_0110`, …
- vi KHÔNG liền mạch: `0412`, `0114`, `0141`, `0064`.
- en: chỉ voxp `0538`, `0549`, `0292`, `0334` / `0341`. Mọi tệp edacc (`0423`, `0125`, `nen_toan_cuc_0290`, …) không có lưới. `0268` / `0056` có bước nhảy lưới thật (B1E K1).

Tệp sửa liền mạch theo bậc × trạng thái ở nền DU (cộng 3 nền):

| lg | bậc | bắt: liền mạch / tệp | sót: liền mạch / tệp |
|---|---|---|---|
| vi | thường (tb) | 19 / 1 168 (0,016) | 26 / 542 (0,048) |
| vi | vụng | 6 / 568 (0,011) | 0 / 143 |
| vi | **kỹ** | **185 / 449 (0,412)** | **205 / 514 (0,399)** |
| vi | đa | 0 / 366 | 0 / 222 |
| en | thường (tb) | 90 / 2 572 (0,035) | 6 / 557 (0,011) |
| en | vụng | 0 / 407 | 0 / 40 |
| en | kỹ | 12 / 385 (0,031) | 0 / 227 |
| en | đa | 9 / 275 (0,033) | 3 / 67 (0,045) |

## 3. Vì sao tệp sửa đang bắt bị hạ nhầm (chẩn đoán SAU định giá, không chọn gì; `cache/n1206_vetof/chan_doan.md`)

**vi: 79 tệp (hợp 3 nền).**
- Kỹ, 68 tệp, theo bước tẩy:
  - `tay_aac_64` 29 (lưới thắng 44,1k/1024);
  - `tay_aac_128` 27 (44,1k/1024);
  - `tay_mp3_96` 11 (44,1k/576);
  - `tay_chuan_hoa` 1.
- Trên MỌI tệp kỹ vi, tỉ lệ liền mạch theo bước tẩy:
  - `tay_aac_64` 57 / 79;
  - `tay_aac_128` 61 / 91;
  - `tay_mp3_96` 20 / 85;
  - `tay_chuan_hoa` 1 / 87.
- ⇒ Bước tẩy mã hoá lại chính là cơ chế. Theo VETO1, bước này mã hoá ở 16 kHz, rồi sau khi lấy mẫu lên thì lưới 16 kHz gấp trùng vào các giả thuyết 1024 / 576. Luồng này chỉ thấy giả thuyết thắng là 44,1k, chưa tự kiểm tần số mã hoá lại. Nó sinh lưới mới liền mạch, còn room tone đã xoá lưới nguồn. Lập luận «mọi thao tác làm trên PCM đã giải mã nên luôn để lại bước nhảy» sai với thao tác có mã hoá lại SAU khi sửa.
- 11 tệp không kỹ (tb 9, vụng 2):
  - z max 0,4–2,9 < Zf, trong đó 1 tệp z max = 0;
  - mốc đều nằm ngoài vùng mù 27 khung của `z_cat`.
  - Đây là mối có lưới nhưng bước nhảy yếu, cùng kiểu «16 mối có z < 3» của A3O §6.

**en: 38 tệp.**
- 30 tệp (tb 28, đa 2) có **z max = 0 đúng**, tức pha mod 128 trùng nhau ở mọi điểm chia. Loại gồm ghép chèn, ghép thay, xoá lời; mốc nằm giữa tệp.
- 4 tệp có mốc trong vùng mù `z_cat` (≤ 27 khung × 32 ms ≈ 0,86 s từ biên).
- 4 tệp kỹ.
- Giả thuyết chưa kiểm: độ dài lệch là bội 128 mẫu ở 16 kHz. Lưới en được gấp mod 128 để khử block switching của Vorbis (A3K), nên lệch đúng bội 128 thì vô hình. Đoạn chèn TTS / VC 16 kHz với hop 256 luôn rơi vào trường hợp này. 3 % tệp đang bắt ≫ 1 / 128 nếu độ dài ngẫu nhiên. Manifest không ghi độ dài mẫu bị xoá / chèn nên tôi không kiểm được trong luồng này.

**Độ nhạy (KHÔNG đặt trước, KHÔNG được chọn):** bỏ bậc kỹ ra khỏi mẫu số thì VF1 vi = (19 + 6 + 0) / (1 168 + 568 + 366) = 0,012. Nhưng bậc kỹ nằm trong tập đo, và bộ đo thật không cho biết tệp nào kỹ ⇒ không dùng được.

## 4. Thu được

1. **Phủ quyết theo lưới không thể sạch ở vi.** Mã hoá lại sau khi sửa (3 / 4 tệp kỹ) cho tệp sửa một lưới codec hoàn hảo, liền mạch. Lưới chỉ là bằng chứng một chiều: thấy bước nhảy ⇒ có cắt; không thấy ⇒ không nói được gì. Cùng cơ chế này sẽ chặn mọi bản «hạ điểm vì lưới liền» khác, kể cả VETO1 cấp đỉnh, nếu tệp kỹ nằm trong vùng phủ.
2. **en:**
   - Lưới voxp gần hoàn hảo: 389 / 392 tệp thật liền mạch, vết cắt tự tạo ≤ 1 %.
   - Nhưng ngưỡng en bị ghim chủ yếu bởi edacc (không lưới), nên phủ quyết lưới không với tới.
   - Ở tệp sửa, 3 % mối có độ lệch vô hình mod 128 (z = 0).
3. **Tệp thật vi ghim ngưỡng xoá `0126` và `vsasv_0045` có lưới mạnh mà không có bước nhảy nào** (liền mạch theo luật đã khoá). Đây là thêm một bằng chứng khách quan rằng chúng không mang vết cắt sau giải mã, khớp TEP1 / B1E. `0412` (lớp A) và `0114` không liền mạch. Có thể dùng làm hồ sơ cho P0 soát mù (HUONG §B); P4 không tự loại tệp.

## 5. Tệp, job

- Mã: `experts/P4/n1206/vetof/vetof.py`, `chan_doan.py`.
- Job dựng đã soạn sẵn nhưng **KHÔNG xếp** (cổng trượt): `experts/P4/n1206/vetof/jobs/9f_vetof_{10_dung,11_gt_a1r_<s>,12_bao}.job`.
- Không OOF / bound / cache z mới. Cache mới chỉ có `experts/P4/cache/n1206_vetof/` (cờ liền mạch từng tệp `quyet_{vi,en}.json` và thống kê `tk_{vi,en}.json`: zg thắng, z max, chỉ số giả thuyết).
- Không sửa gì của VETO1, chỉ đọc `cache/n1206_veto1/*2_s*.pkl` và records BAC1.
