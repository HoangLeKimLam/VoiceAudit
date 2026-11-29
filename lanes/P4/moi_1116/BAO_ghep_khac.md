# BAO ghep_khac — cột GHÉP (cột 0) trên ghép khác bản ghi / cắt giữa lặng (`p4_catlang_B`)

Agent `ghep_khac`, 17/11. Mã: `experts/P4/n1116/ghep_khac/`. Cache: `experts/P4/cache/n1116_ghep_khac/` (≤ 30 GB). Job: `9k_*`.

## 1. Giải phẫu `p4_catlang_B` (CPU, chỉ đọc điểm đã chấm của harness `thuc_te`)

Mã `experts/P4/n1116/ghep_khac/giai_phau.py` → `experts/P4/dem/N1116_GHEP_KHAC_GP.md` (bảng đủ + từng thao tác en). Bản = TR3 (cột 0 TR3 ≡ FTBE). Ngưỡng τ = đúng thước `thuc_te/bao.py` (phân vị 1 − 0,5 % max tệp thật nat gốc fold khác); giải mã = `decode_file` + `seg_match` như harness; ±0,5 s quanh mỗi mép. Tái lập harness: dat en 13 / 68 = 0 / 20 thay + 13 / 48 chèn, vi 19 / 60 = 9 / 28 + 10 / 32 (đúng bảng `N1116_THUC_TE.md`).

**Cách sinh `p4_catlang_*`** (`experts/P4/e2_sua_thuoc.py`, bộ E2 «sửa thước»): nguồn = tệp `nguyen_ban` natvi / naten 4–20 s (không VSS); **cắt TẠI khoảng lặng giữa hai từ** (ASR + năng lượng, ngưỡng lặng tương đối p5 + 35 % dải động), 4 kiểu nối S1 cắt cứng ở tâm lặng · S2 + điểm qua 0 + fade 64 mẫu · S3 điểm im nhất + qua 0 + fade · S4 + crossfade 10 ms. Đoạn ghép lấy từ **tệp nat KHÁC của cùng người** (`ban_ghi_khac`, cùng kho / cùng kiểu thu: VoxCeleb, EdAcc…) hoặc chính tệp (`cung_ban_ghi`, khi người chỉ có 1 tệp). ⇒ đặc trưng chính của bộ là **mối nằm trong lặng**, không phải khác thiết bị / phòng.

| tập | lang | n thao tác | đạt | dưới ngưỡng | mất dòng (đỉnh ≥ τ mà không dòng) | nhầm loại | τ | max cột 0 quanh mép TV | max < 0,1 |
|---|---|---|---|---|---|---|---|---|---|
| catlang_B | vi | 60 | 32 % | **63 %** | 0 % | 5 % | 0,996 | 0,881 | 37 % |
| catlang_B | en | 68 | 19 % | **78 %** | 0 % | 3 % | 0,830 | **0,049** | **60 %** |
| nat gốc (OOF, bỏ VSS) | vi | 907 | 69 % | 29 % | 0 % | 1 % | 0,996 | 1,000 | 9 % |
| nat gốc | en | 1 046 | 85 % | 12 % | 0 % | 3 % | 0,830 | 0,993 | 4 % |

Nền verify (cột 2 = `vft4vh` trước gộp muộn) max quanh mép CAO hơn của thao tác:

| tập | lang | < 2e-4 (không có đỉnh) | 2e-4–0,02 | 0,02–0,1 (dưới cổng g 0,1) | 0,1–τ (thành viên chạm được) | ≥ τ |
|---|---|---|---|---|---|---|
| catlang_B | vi | 12 % | 5 % | 20 % | 60 % | 3 % |
| catlang_B | en | **22 %** | 13 % | 25 % | 32 % | 7 % |
| nat gốc | vi | 3 % | 2 % | 5 % | 77 % | 13 % |
| nat gốc | en | 1 % | 1 % | 2 % | 22 % | 74 % |

Theo nguồn đoạn ghép: en `ban_ghi_khac` 6 / 40 = 15 %, `cung_ban_ghi` 7 / 28 = 25 %; vi `ban_ghi_khac` 19 / 48 = 40 %, `cung_ban_ghi` **0 / 12**. Theo kiểu nối en: S1 24 %, S2 29 %, S3 18 %, **S4 (crossfade) 6 %**; vi S1 20 %, S2 40 %, S3 47 %, S4 20 %. en thay 0 / 20: 19 dưới ngưỡng, 17 / 20 có max cột 0 < 0,5 τ; phần lớn tệp **không có dòng nào** (nền verify ≈ 0 ở cả hai mép).

**Kết luận bước 1:**
- **Thiếu phát hiện vì MÔ HÌNH, không vì ngưỡng / giải mã**: «mất dòng» = 0 ở cả vi / en (giải mã không nuốt đỉnh nào ≥ τ); τ en 0,830 không cao bất thường (nat en 74 % thao tác có nền ≥ τ). Mép cắt giữa lặng gần như **không có ứng viên** ở tầng nền (FT-4v → fuse1′ → verify): en 60 % thao tác có nền < 0,1 ở mép tốt hơn, 22 % không có đỉnh nào > 2e-4.
- «Khác bản ghi» KHÔNG phải nguyên nhân: cùng bản ghi còn tệ hơn (vi 0 / 12). Nguyên nhân là **mối trong lặng** (khớp CONTEXT #75: mối trong lặng chỉ còn dấu công cụ; S4 crossfade gần như vô hình).
- **Trần của hướng «thêm cửa sổ vào Zipformer ghép kiểu TR»**: thành viên chỉ đổi điểm tại đỉnh nền ≥ cổng g 0,1 ⇒ chạm được tối đa ≈ 63 % thao tác vi (60 % + 3 %) và ≈ 39 % en; cần cộng logit trung vị 5,5 (vi) / 4,4 (en) mới vượt τ. Và cột 0 **en của TR3 không dùng Zipformer** (en = W, whisper A1) ⇒ thêm cửa sổ vào Zipformer KHÔNG thể đổi catlang_B en nếu không đưa Zipformer vào cột 0 en.

## 2. Bộ học mới `p4_dd_khacbg_{vi,en}` (job `9k_01_sinh`, 19:23–19:29 17/11)

Mã `experts/P4/n1116/ghep_khac/sinh_kb.py` (dùng lại `e2_sua_thuoc.lang / _span / sua` — đúng cách sinh catlang, chỉ import). Nguồn: khúc YouTube CC BY của `cao_da_dang` (`data/scrape/cao_dd_{vi,en}/hosts.jsonl`, giấy phép kiểm từng video, có words ASR); bỏ 47 kênh tập chấm (`kenh_tap_cham_long.md`), lockbox (`Guard`), nhạc nền (p_music ≥ 0,1: vi 43, en 14 khúc). Mỗi khúc → 4 đoạn 8–16 s cắt tại ranh giới từ, mỗi đoạn 1 thao tác + 1 đoạn THẬT không sửa.
- Thao tác: ghép thay / chèn xen kẽ, đoạn 0,1–5 s, **cắt tại khoảng lặng giữa hai từ** (kiểu S1–S4 ngẫu nhiên).
- Đoạn ghép (donor) từ **video KHÁC cùng kênh** (`khac_ban_ghi_cung_nguoi`, khi kênh có ≥ 2 video) hoặc **kênh KHÁC** (`khac_kenh`: khác người / thiết bị / phòng).
- Khớp (xoay vòng 1/3): không · âm lượng (RMS lời donor = RMS lời tệp chủ) · âm lượng + EQ phổ dài hạn (FIR 257 nhịp, ±12 dB) + phủ tiếng nền của tệp chủ.
- Meta đủ nguồn (url / giấy phép / kênh từng tệp, cả donor), person = `yt:<kênh>` → fold theo người; không trùng người natvi / naten.

| bộ | bản ghi | sửa (thay / chèn) | thật | giờ | kênh | khác bản ghi cùng người / khác kênh | kiem_bo --moi | lockbox |
|---|---|---|---|---|---|---|---|---|
| `p4_dd_khacbg_vi` | 966 | 752 (326 / 426) | 214 | 3,23 | 88 | 162 / 590 | ĐẠT | ok |
| `p4_dd_khacbg_en` | 1 199 | 933 (405 / 528) | 266 | 4,15 | 82 | 258 / 675 | ĐẠT | ok |

Khác phòng / micro: dùng thẳng `p4_dd_voices` (cao_da_dang, VOiCES CC BY 4.0, 951 thao tác ghép donor ở phòng / micro khác + 932 cùng bản ghi), không sinh lại.

Cửa sổ học (`fb_kb.py` → `cache/n1116_ghep_khac/xc`, định dạng `n1113_x1_cao` để `zc.py` đọc qua `HN_XC`): 2 500 cửa sổ âm của TR (chép nguyên) + DƯƠNG = mỗi mép ghép của 3 bộ trên + ÂM = tệp thật của 3 bộ (≤ 3 tâm khoảng lặng tự nhiên + 1 vị trí ngẫu nhiên / tệp — để mô hình không học «lặng = mối»). fold −1 (luôn ở phía học). Job `9k_02_fb` XONG 19:53: **20 226 cửa sổ mới** (dương 7 136: khacbg vi 1 504, en 1 866, voices 3 766; âm 13 090: khacbg vi 820, en 1 032, voices 11 238) + 2 500 âm TR; ~0,73 GB. Chỗ yếu: âm VOiCES (lời đọc en phát qua loa) chiếm 86 % âm mới.

## 3. Học + chấm — thiết kế và CỔNG (đặt TRƯỚC khi xem số, ghi 17/11 19:40, trước job GPU đầu tiên)

**Bản:** Zipformer ghép học lại đúng công thức TR (`n1113/zip_cao/zc.py`, 3 epoch, lr 5e-5) với `HN_XC` = xc ở trên.
- **KB**: cột 0 vi = gộp muộn zipwh (whisper A1 + Zipformer KB) y hệt TR3 (`q06_i8_day.day`, cổng g 0,1); cột 0 en = W như cũ.
- **KBE**: = KB + Zipformer KB làm thành viên thứ hai ở cột 0 **en** (sau W): add = 0,5 z(zf), hằng số z theo fold trên ứng viên tệp thật en fold khác (như `thanh_vien.he_so`), cổng g 0,1 (`kb.py en`). Lý do: §1 — cột 0 en không có Zipformer nên KB không thể đổi catlang_B en.
- Cột xoá giữ `h6i8f_<s>:1` (như TR3). Bộ thực tế: harness `thuc_te` (seed nền vft4v), chỉ chấm lại thành viên tại đỉnh nền đã chấm (`kb.py tt`); kiểm phát lại cột 0 vi TR3 trên catlang_B **max|Δ| 0,0** (smoke 10 tệp), hằng số tự tính trùng `hs_tr3.json`.

**Sàng lọc 1 seed** (Zipformer seed 0, so **TR 1 seed** = `gt_p4_tr_<s>` / Zipformer TR seed 0 — cùng giao thức, chỉ khác dữ liệu học):
- Natvi (`tc.py --thuoc cuoi`, 3 nền vft4v / s1 / s2, `kb.py ctc`): 7a vi Δ ≥ −0,005; 10g vi Δ ≥ 0; vg vi (tổng 3 seed) Δ ≤ +1; KBE thêm 7a en Δ ≥ −0,005, 10g en Δ ≥ −0,01. (Lưu ý: TR3 so TR đã lệch 10g vi −0,011 chỉ do bag 1 → 3 seed ⇒ ô 10g có nhiễu ~0,01.)
- Thực tế (`kb.py bao` + `cong`, so TR1 cùng harness): catlang_B en (thay + chèn gộp) **≥ +10 điểm %**; không ô (bộ × điều kiện × ngôn ngữ × thao tác) nào tụt > 2 điểm % (vu oan: không tăng > 2 điểm %); vu oan tệp thật ngoài (tổng 9 bộ `p4_that_ngoai_*`) không tăng.
- Qua CẢ HAI → `cache/n1116_ghep_khac/QUA1_<bản>` → mới học seed 1, 2.

**Xác nhận 3 seed** (chỉ khi QUA1): bag 3 seed, so **TR3** và FTBE3 (`N1116_FTBE3.md`) ở thước cuối: 7a vi giảm ≤ 0,005, 10g vi không giảm, vg vi ≤ +1 (KBE thêm en như trên); bộ thực tế so TR3 cùng các điều kiện trên.

## 4. Chuỗi job (cập nhật liên tục)

| job | hàng | việc | DEP | ra |
|---|---|---|---|---|
| `9k_01_sinh` | cho (CPU) | sinh 2 bộ + kiem_bo + lockbox | — | **XONG** 19:29 |
| `9k_02_fb` | cho (CPU) | cửa sổ fbank | 9k_01 | `cache/n1116_ghep_khac/xc` |
| ~~`9k_10_f0..f4`~~ | — | huỷ 20:08: `zc.py` đọc fbank bằng mmap trên NAS → trạng thái D, 12 phút / 400 bước (TR: 2,8 phút) — f0 bị giết tay (`loi/`), f1–f4 → `huy/` | | |
| `9k_11_f0..f4` | cho (GPU 2 900; chuyển từ cho1 vì cuda1 kín, tồn 20+ job) | `zc_kb.py` (= bản chép `zc.py`, chỉ đổi nạp fbank vào RAM) hoc seed 0 + suy H32, từng fold nối tiếp | 9k_02 / fold trước | `cache/n1116_ghep_khac/zc/` |
| `9k_20_bao` | cho (CPU) | bag → `day` (KB) → `kb.py en` (KBE) → `ghep_thu` ×3 nền ×2 bản → `tc.py` → `ctc` | 9k_11_f4 | `experts/P4/dem/N1116_GHEP_KHAC_TC1.md`, `cache/.../CONG_NAT1.md` |
| `9k_30..33_tt` | cho (CPU) | chấm thành viên bộ thực tế (4 phần) | 9k_11_f4 | `cache/n1116_ghep_khac/tt/` |
| `9k_40_bao_tt` | cho (CPU) | bảng thực tế + cổng; QUA → `QUA1_<bản>`; BẠI cả hai → tự chuyển 9k_50..80 sang `hang/huy/` | 9k_20 + 9k_3x | `experts/P4/dem/N1116_GHEP_KHAC_TT1.md`, `CONG_TT1.md` |
| `9k_50_f0..f4` | cho (GPU 2 900) | (chỉ khi QUA1) `zc_kb.py` seed 1, 2 + suy 3 seed | `QUA1_*` / fold trước | `zc/m_s{1,2}_f*.pt` |
| `9k_60_bao3` | cho (CPU) | bag 3 seed → day / en → ghep_thu → tc so TR3, FTBE → ctc | 9k_50_f4 | `N1116_GHEP_KHAC_TC3.md`, `CONG_NAT3.md` |
| `9k_70..73_tt3` | cho (CPU) | chấm bộ thực tế với KB 3 seed | 9k_50_f4 | `cache/n1116_ghep_khac/tt3/` |
| `9k_80_bao_tt3` | cho (CPU) | bảng thực tế 3 seed + cổng so TR3 → `QUA3_<bản>` | 9k_60 + 9k_7x | `N1116_GHEP_KHAC_TT3.md`, `CONG_TT3.md` |

Mã gốc của job ở `experts/P4/n1116/ghep_khac/jobs/`. Lệnh tay tương đương: xem thân các tệp job.

## 5. Số sớm (KHÔNG phải cổng — chỉ để theo dõi)

- `9k_11_f0` (20:09–20:31): hoc 35 317 hàng (thêm 22 726), 3 312 bước, 20,5 phút, **VRAM đỉnh 2 515 MiB** (khai 2 900). AUC ứng viên natvi fold 0 (tập H32 của `zc.py`): **vi 0,853 / en 0,831** — TR seed 0 fold 0: vi 0,857 / en 0,777.
- `probe.py` (CHỈ CHẤM, catlang_B fold 0, dương = khung mép ghép thật, âm = đỉnh nền cách mọi mép ≥ 1 s): Zipformer TR s0 → KB s0: vi 0,747 → 0,853 (32 dương / 10 âm), en 0,693 → 0,712 (48 / 36). Mẫu nhỏ; và với en, §1 cho thấy 60 % thao tác bị cổng nền chặn trước khi thành viên chạy.
