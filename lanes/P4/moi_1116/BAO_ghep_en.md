# BAO ghep_en — LoRA bền `bg` vào cột 0 EN (vòng 18/11)

Agent `ghep_en`. Mã `experts/P4/n1116/ghep_en/ge.py`. Cache `experts/P4/cache/n1118_ghep_en/` (< 5 GB). Job `9e_*`.

## §0. Cổng (đặt 18/11 ~07:50, TRƯỚC khi xem số)

**Bản mới** = `FBGME3_FTBE3`: cột 0 = FBGM3 (vi y nguyên) + thành viên `bg` trên cột 0 **en**; cột 1 = FTBE3 (`oof/h6ftbe3_<s>`).
**Mốc so** = `FBGM3_FTBE3` (`experts/P4/dem/N1117_KET_HOP3.md`, `gt_p4_kh_fbgm3f3_<s>_ns005`).

**Cách làm (không học lại, 3 seed LoRA có sẵn, seed nền ↔ seed LoRA: vft4v ↔ `bg`, vft4vs1 ↔ `bg_s1`, vft4vs2 ↔ `bg_s2`)** — như KBE (`ghep_khac/kb.py en`) với `bg` thay Zipformer:
- trên cột 0 en đã có W (`fbg3_<s>`, en = `h32tr3_<s>`, kiểm trong job), tại đỉnh `dinh(W)` có W[t] ≥ 0,1: p = σ(lg W[t] + 0,5·z(bg));
- z = sv_en·(bg − trung vị)/(p99 − trung vị), sv_en = p99 − trung vị lg nền `<s>h`; hằng số theo fold trên ứng viên **tệp thật en fold khác** (bảng `h32_bag3`, ok = p nền > 2e-4 & có bg); khớp bảng ±1/±2 khung; hai khung kề cùng tỉ lệ (`score.gop`).
- rồi MEPD (`kh.mep`, bộ đoán d24 đã học, chỉ áp) → `oof/fbgme3_<s>`. Job kiểm: mọi tệp không phải en natvi gốc **trùng bit** `fbgm3_<s>`.

**Cổng natvi** (`tc.py --thuoc cuoi`, 3 seed), FBGME3_FTBE3 − FBGM3_FTBE3:
1. vi không đổi (mọi chỉ số, mọi seed, phải trùng);
2. 7a en TB giảm ≤ 0,005; 10g en TB giảm ≤ 0,005; 11g en TB giảm ≤ 0,005; 7b en TB giảm ≤ 0,01;
3. vg en (tổng 3 seed) ≤ +1 và v03 en (tổng 3 seed) ≤ +1;
4. **cải thiện: 7a en TB ≥ +0,01 HOẶC 10g en TB ≥ +0,02.**

**Cổng thực tế** (harness `thuc_te` + phần chép của `ket_hop`, chế độ sản phẩm, seed vft4v, chấm dày `bg` seed 0 trên tệp en; ngưỡng tệp thật gốc fold khác 0,5 %/kênh), FBGE_FTBE − FBG_FTBE (harness không có MEPD, như `ket_hop`):
1. catlang_B en (thay + chèn gộp) tăng ≥ +10 điểm %;
2. không ô nào (bộ / bộ:điều kiện × ngôn ngữ × thay / chèn / xoá) tụt > 2 điểm % **và** > 1 tệp; ô vu oan tăng > 2 điểm % và > 1 tệp cũng tính là tụt;
3. vu oan en tệp thật ngoài (ICSI + cven + tệp dài en, tổng số tệp) tăng ≤ 1 tệp.

NHẬN chỉ khi qua cả hai. Luật dừng: job thực tế vẫn chạy khi natvi trượt (chỉ để chẩn đoán catlang_B; CPU + 1 job GPU ~20 phút), không có bước học nào phía sau.

## §1. Chuỗi job (xếp 18/11 ~07:55, hàng `cho/` cuda0)

| job | loại | việc | DEP |
|---|---|---|---|
| `9e_01_ge_nat` | CPU | `ge.py nat` (fbg3 → fbge3 → MEPD → fbgme3, kiểm vi trùng bit fbgm3) → `ghep_thu p4_ge_fbgme3f3_<s>_ns005` × 3 → `tc.py --thuoc cuoi` → `ge.py bang` → `experts/P4/dem/N1118_GHEP_EN.md`, `cache/n1118_ghep_en/CONG_nat.json` | — |
| `9e_02_bg_day_en` | GPU 1 850 | `ge.py day`: chấm dày `bg` seed 0 trên tệp en của 18 bộ + `p4_dieukien_kenh__goc` → `cache/n1118_ghep_en/day_bg_en_<bo>.pkl` | — |
| `9e_03_ge_tt` | CPU | `ge.py tt` → `experts/P4/dem/N1118_GHEP_EN_THUC_TE.md`, `cache/n1118_ghep_en/CONG_tt.json` | 9e_01, 9e_02 xong |

Smoke CPU (tay, 18/11 07:52): bảng `h32_bag3` có 7 895 ứng viên en (700 tệp thật), bg không NaN ở cả 3 seed; hằng số fold 0 [sv_en, trung vị, p99]: s0 [4,17, −6,67, 0,82], s1 [4,29, −5,98, 0,27], s2 [5,04, −6,18, 0,60].

**Chạy tay** (từ KHO, env như job): dòng lệnh đầy đủ trong `experts/P4/dem/hang/{cho,xong}/9e_*.job`; `ge.py {nat|bang|day|tt}`.

## §2. Kết quả

### 2.1 natvi (`9e_01`, xong 07:44, rc 0; `experts/P4/dem/N1118_GHEP_EN.md`)
- `nat`: fbg3 en == h32tr3 en (max|Δ| 0); bg tác động 2 257 / 2 262 / 2 241 đỉnh en (bị cổng 0,1 chặn 2 408 / 2 281 / 2 162, thiếu ứng viên 0); sau MEPD mọi tệp không phải en natvi gốc trùng bit `fbgm3_<s>`; en đổi 1 331 / 1 312 / 1 315 tệp.
- Thước cuối en (TB 3 seed, FBGM3_FTBE3 → FBGME3_FTBE3): 7a 0,8618 → 0,8598 (−0,002; seed −0,000 / −0,009 / +0,003), **10g 0,8106 → 0,8318 (+0,021; +0,014 / +0,022 / +0,028)**, 11g 0,8599 → 0,8532 (**−0,0067**), 7b 0,6171 → 0,6168, 10x 0,531 → 0,530, vg 17 → 15, v03 28 → 24. vi trùng hoàn toàn.
- **Cổng natvi: TRƯỢT** — duy nhất 11g en −0,0067 (giới hạn −0,005). Mọi điều kiện còn lại qua (cải thiện qua nhờ 10g en +0,021, sát ngưỡng +0,02). Không chỉnh gì sau khi xem số.

### 2.2 Bộ thực tế (`9e_02` GPU 07:39–07:57: 11 bộ có tệp en, ≈ 14 h âm, RTF 0,017, VRAM đỉnh 1 116 / reserved 1 522 MiB; `9e_03` CPU 07:57–08:01; `experts/P4/dem/N1118_GHEP_EN_THUC_TE.md`)
FBG_FTBE → FBGE_FTBE (seed vft4v, chỉ cột 0 en đổi; vi trùng hết):
- catlang_B en: thay 0/20 → **2/20**, chèn 13/48 → **17/48**, xoá 5/40 = 5/40; vu oan 3/31 → 4/31. Thay + chèn gộp 13/68 → 19/68 = **+8,8 điểm** (cổng ≥ +10).
- Tăng rõ ở nhóm khác: tệp dài en chèn 63 → **84 %**, thay 84 → 89 %; sửa tay mô phỏng en thay 19 → 31 %, chèn 22 → 34 %; xoá khớp mô phỏng en thay 38 → 47 %, chèn 33 → 43 %; zalo tin nhắn en thay 46 → 65 %, chèn 54 → 74 %; AMR-WB en thay 81 → 95 %; gọi ghi lại / VoLTE en chèn 63 → 76 / 70 %; vang trước en chèn 64 → 75 %; sửa tay Claude en thay 54 → 58 %, chèn 63 → 70 %. Mức gốc naten: thay 79 → 85 %, chèn 88 → 93 %, vu oan 10 → 8/600.
- Vu oan en: ICSI 4 → 4/100, cven 0 → 0/150, tệp dài en 0 → **1/19** (tổng 3 bộ 4 → 5, trong cổng ≤ +1); tách kênh en 8 → 10/472; kênh gốc en 0 → 1/56; AMR-WB en 1 → 2/56.
- **Cổng thực tế: TRƯỢT** — chỉ catlang_B (+8,8 < +10 điểm); 0 ô tụt; vu oan tệp thật ngoài en +1.

## §3. Kết luận

**FBGME3_FTBE3 KHÔNG NHẬN**: trượt cả 2 cổng, mỗi cổng 1 điều kiện — 11g en −0,0067 (giới hạn −0,005) và catlang_B en +8,8 điểm (cần +10). Ứng viên vẫn FBGM3_FTBE3. Không chỉnh tham số sau khi xem số.

Chỗ yếu / chưa đo:
- 11g en giảm ở cả 3 seed (0,861 → 0,859, 0,866 → 0,853, 0,852 → 0,847). Chưa tách được do bg hay do MEPD áp lên đỉnh đã đổi (chưa đo bản không MEPD trên natvi).
- catlang_B en: 60 % mối có nền verify < 0,1 (`N1116_GHEP_KHAC_GP.md`) nên cổng G1 0,1 chặn mọi thành viên gộp muộn ⇒ phần này late fusion không với tới; chỉ còn ~40 % mối để nâng.
- 10g en +0,0212 chỉ vừa qua +0,02.
- Bộ thực tế chỉ 1 seed (vft4v) và không có MEPD (như `ket_hop`).
- Hằng số z en lấy từ 700 ứng viên tệp thật en (~560 / fold), p99 bg dao động theo seed (fold 0: 0,82 / 0,27 / 0,60).
- Chưa đo độ lệch giữa điểm probe tại ứng viên (OOF) và chấm dày (sản phẩm) trên en.
- Hướng có thể thử (không tự làm): bỏ / hạ cổng 0,1 riêng cho bg en (đề cử dày từ bg), hoặc chỉ dùng bg en mà không chạy MEPD trên đỉnh en đã đổi; mọi hướng đều phải đặt cổng mới.

## §4. Biến thể (b) FBGE3_FTBE3 (Long 18/11, chọn SAU khi xem số FBGME3 ⇒ cổng giữ y nguyên §0, không nới)

Cột 0: tệp en (meta lang en) = `fbge3_<s>` (bg, KHÔNG MEPD), mọi tệp khác = `fbgm3_<s>` (vi vẫn có MEPD) → `oof/fbgme3x_<s>`; cột 1 = `h6ftbe3_<s>`. Bộ thực tế giữ số §2.2 (harness vốn không có MEPD) ⇒ vế catlang_B en +8,8 < +10 vẫn trượt, cổng tổng không thể qua dù natvi có qua.

| job | loại | việc | DEP |
|---|---|---|---|
| `9e_10_ge_b` | CPU | `ge.py x` → `ghep_thu p4_ge_fbgme3xf3_<s>_ns005` × 3 → `tc.py` (FBGM3 / FBGME3 / FBGE3) → `ge.py bang --tag _b` → `experts/P4/dem/N1118_GHEP_EN_B.md`, `cache/n1118_ghep_en/CONG_nat_b.json` | — |

### 4.1 Kết quả (b) (`9e_10` 08:25–08:31, rc 0; `experts/P4/dem/N1118_GHEP_EN_B.md`)
`x`: 3 810 tệp en lấy từ fbge3, 5 200 tệp khác từ fbgm3, cả 3 seed. vi trùng hoàn toàn.

**11g en tách riêng** (TB · vft4v / vft4vs1 / vft4vs2):

| bản | 11g en |
|---|---|
| FBGM3_FTBE3 (mốc) | 0,8599 · 0,861 / 0,866 / 0,852 |
| FBGME3_FTBE3 (bg + MEPD trên en) | 0,8532 (−0,0067) · 0,859 / 0,853 / 0,847 |
| FBGE3_FTBE3 (bg, KHÔNG MEPD trên en) | **0,8452 (−0,0147)** · 0,850 / 0,846 / 0,840 |

Các chỉ số en khác của (b): 7a 0,8592 (−0,0026), 7b 0,6168, 10g 0,8302 (+0,0196; +0,012 / +0,021 / +0,026), 10x 0,5299, vg 17 → 15, v03 28 → 24.

**Cổng natvi (y nguyên §0): TRƯỢT 2 vế** — 11g en −0,0147 (giới hạn −0,005) và điều kiện cải thiện (7a −0,0026; 10g +0,0196 < +0,02). **Cổng thực tế** (giữ §2.2): TRƯỢT ở catlang_B en +8,8 < +10 điểm. ⇒ **(b) KHÔNG NHẬN.**

Đọc: chính MEPD đang *đỡ* 11g en (FBGE3 −0,0147 → FBGME3 −0,0067); phần giảm 11g đến từ bản thân bg trên cột 0 en (đỉnh bg nâng làm vùng khoanh lệch), không phải từ MEPD — trả lời câu «chưa tách được» ở §3.
