# BAO ket_hop — FBG + MEPD + FTBE3 (vòng 17/11)

Agent `ket_hop`. Mã `experts/P4/n1116/ket_hop/`. Cache `experts/P4/cache/n1117_ket_hop/` (≤ 30 GB). Job `9j_*`.

## §0. Cổng (đặt 17/11 23:45, TRƯỚC khi xem số)

**Bản mới** = `FBGM_FTBE3`: cột 0 = FBG (`oof/fbg_<s>`, LoRA bền `bg`) + đỉnh phụ mép kia MEPD (bộ đoán `doi_oof_d24` đã học, chỉ áp) → `oof/fbgm_<s>`; cột 1 = FTBE3 (`oof/h6ftbe3_<s>`).
**Mốc so** = `MEPD_FTBE3` (cột 0 `oof/mepd_<s>`, cột 1 `h6ftbe3_<s>`): ứng viên hiện tại với FTBE 3 seed LoRA thật.

**G-nat** (thước cuối `tc.py --thuoc cuoi`, 3 seed nền vft4v / vft4vs1 / vft4vs2), FBGM_FTBE3 − MEPD_FTBE3:
1. 7a vi TB giảm ≤ 0,005;
2. 7b vi TB giảm ≤ 0,01; 7b en TB giảm ≤ 0,01;
3. vu oan: vg vi (tổng 3 seed) ≤ +1 và v03 vi (tổng 3 seed) ≤ +1;
4. 11g vi TB giảm ≤ 0,005 (giữ phần MEPD đã đạt);
5. **10g vi TB ≥ +0,02.**

**G-tt** (harness `thuc_te`, chế độ sản phẩm, seed vft4v, ngưỡng «tệp thật gốc fold khác» 0,5 %/kênh), FBG_FTBE − FTBE (harness không có MEPD nên so cùng cột 1 FTBE, chỉ khác cột 0):
1. không ô (bộ hoặc bộ:điều kiện kênh × ngôn ngữ × thay / chèn / xoá) nào tụt > 2 điểm % **và** > 1 tệp (1 tệp ở bộ nhỏ không quyết);
2. vu oan (số tệp thật có dòng 03) của từng bộ `p4_that_ngoai_*` và `p4_tepdai_dev_*` không tăng (tăng 1 tệp là trượt).

Qua cả G-nat và G-tt → job tự xếp LoRA `bg` seed 1, 2 (bản sao `ft_ben_s.py`, `FT_SEED`) rồi chấm lại thước cuối 3 seed thật (`FBGM3_FTBE3`, cùng cổng G-nat). Trượt **chỉ** vì vu oan tệp dài → ghi rõ, đề xuất cách hạ (không tự làm).
Cổng nằm trong job: `kh.py cong` ghi `cache/n1117_ket_hop/CONG` = `qua` / `dung …`; job học seed đọc tệp này.

## §1. Mã (chỉ chép / import, không sửa mã cũ)

- `kh.py` — mọi bước trừ học:
  - `mep`: = `mep_ghep/doi.py day` (bộ đoán `doi_oof_d24.npy` đã học, α 0,5, P(không) < 0,5), chỉ thêm `--vao` (doi.py cố định `h32tr3`). `--kiem`: vào h32tr3 → tái lập `mepd_vft4v` **max|Δ| 0** (đã chạy).
  - `bang`: bảng thước cuối từ cache `tc.py` (7a / 7b / 10g / 10x / 11g / vg / v03, vi + en, theo seed) + cổng G-nat.
  - `day`: chấm dày LoRA `bg` (ft_ben `m_bg_f{k}.pt`, đầu fold = person_fold) trên **tệp vi** của bộ thực tế (`ssl_ft.day`, như `thuc_te/ft.py`); ghi tạm rồi đổi tên.
  - `tt`: chạy `thuc_te/bao.py` (import, thay `nat` / `bo_diem`) thêm bản **FBG_FTBE**. Cột 0 sản phẩm của FBG = `gop(c0, đỉnh, add_cũ + 0,5·z(bg))`, với `add_cũ` khôi phục từ cột ghép TR3 đã gộp của harness (lg(P0) − lg(c0) tại đỉnh, f16), `z` theo hằng số `TV.he_so` (tệp thật vi không VSS fold khác). Chỉ vi đổi (FBG không đổi cột 0 en). Ngưỡng natvi = OOF `fbg_vft4v`[:,0] + `h6ftbe_vft4v`[:,1].
  - `kiem`: phát lại `fbg_vft4v`[:,0] từ `h32tr3_vft4v` + `vft4vh` + `oof_ft_bg` bằng đúng cách khôi phục trên → đo sai số của cách làm sản phẩm.
  - `cong`, `oof`, `fbg` (= `sg_fb.py day` với OOF seed mới, bí danh nền riêng `<s>h_kh`).
- `ft_ben_s.py` — bản sao `ft_ben.py`, chỉ thêm: `FT_SEED` (khởi tạo đầu qua `ssl_ft.SEED`, thứ tự lô `rng + 100000·SEED`), ghi `m_*` / `oof_*` vào cache của mình (ghi tạm rồi đổi tên). `FT_SEED=0` = y như ft_ben.

## §2. Phép thử đã chạy (CPU, tay, 17/11 23:45)

- `kh.py mep --kiem --s vft4v`: tái lập `mepd_vft4v` từ h32tr3 → max|Δ| **0**.
- `kh.py kiem`: phát lại cột 0 `fbg_vft4v` từ cột đã gộp `h32tr3_vft4v` (f16) + nền `vft4vh` + `oof_ft_bg` theo đúng cách bước thực tế dùng: 5 200 tệp vi, max|Δ| khung 9,8e-4 (1 ulp f16), **0 tệp** lệch max > 1e-3 (max 4,9e-4), dù 1 175 khung cột cũ bão hoà 1,0 ⇒ khôi phục `add` cũ từ cột đã gộp là đủ chính xác; sai số còn lại của bước thực tế chỉ là probe-tại-ứng-viên (OOF) ↔ chấm dày (sản phẩm), như FTBE.

## §3. Chuỗi job (xếp 17/11 23:47–23:55)

| job | hàng | việc | DEP |
|---|---|---|---|
| `9j_01_kh_nat` | cho (CPU) | mep --kiem; mep fbg→fbgm; ghep_thu MEPD_FTBE3 + FBGM_FTBE3 × 3 seed; tc; bang → `dem/N1117_KET_HOP.md` + `CONG_nat.json` | — |
| `9j_02_bg_day` | cho (GPU 2300) | chấm dày `bg` trên tệp vi của 18 bộ + `p4_dieukien_kenh__goc` → `cache/n1117_ket_hop/day_ft_bg_*.pkl` | — |
| `9j_03_tt` | cho (CPU) | kiem; bảng thực tế TR3 / FTBE / FBG_FTBE + G-tt → `dem/N1117_THUC_TE_KH.md`; `cong` → `cache/n1117_ket_hop/CONG` | 9j_01, 9j_02 xong |
| `9j_10_bg_s1` | cho1 (GPU 2600) | nếu CONG = qua: `FT_SEED=1 ft_ben_s.py hoc --cot ghep --tag bg_s1` (≈ 2 h) | có tệp CONG |
| `9j_11_bg_s2` | cho1 (GPU 2600) | như trên seed 2 | 9j_10 xong |
| `9j_20_kh3` | cho (CPU) | nếu qua: oof s1/s2 → fbg3 (seed nền ↔ seed LoRA; vft4v phải tái lập fbg_vft4v) → MEPD → ghep_thu → tc → `dem/N1117_KET_HOP3.md` + G-nat lần 2 | 9j_11 xong |

Cổng trượt ⇒ 9j_10 / 9j_11 / 9j_20 thoát 0 ngay (không học), lý do ở `cache/n1117_ket_hop/CONG`.

**Chạy tay** (từ KHO, `.venv/bin/python -X utf8 -B -W ignore`, env như job): `experts/P4/n1116/ket_hop/kh.py {mep|bang|day|kiem|tt|cong|oof|fbg} …` — dòng lệnh đầy đủ trong từng tệp `experts/P4/dem/hang/{cho,cho1,xong}/9j_*.job`.

## §4. Kết quả

(chờ job)
