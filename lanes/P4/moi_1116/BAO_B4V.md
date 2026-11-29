# B4V — mẫu sạch tiếng Việt ngoài miền cho cột xoá (26/11/2026)

Long 26/11: «2 cái req còn cột vi chưa đạt, làm luôn đi, cuda0». Hướng này nhắm **7b vi** (0,469 → cần 0,65); 10 mốc ghép vi đi hướng riêng (CPU).

## Vì sao

- Hai lần nâng 7b vi trên natvi (DAY_TB +0,055, DM3L +0,042) đều trượt bộ thực tế vì cùng một lỗi: báo nhầm trên tệp thật tiếng Việt ngoài miền (vlsp2, fosd).
- Bảng học cột xoá `tam_b2.pkl` có nhóm mẫu sạch «d» gồm 4 948 mẫu en (hội thoại EdAcc / VoxPopuli + rút lặng) nhưng chỉ 438 mẫu vi (rút lặng). Cột xoá chưa từng học tệp thật vi ngoài miền.
- `p4_hoc_am_ngoai` có 1 636 tệp vi (CommonVoice vi 339, FOSD 597, VLSP 700), nhãn «chỉ học làm âm», đã tách khỏi mọi bộ chấm `p4_that_ngoai_*` (khác người nói).

## Công thức (định trước, không đổi sau khi có số)

- Bảng `experts/P4/cache/n1126_b4v/tam_b4v.pkl` = `tam_b2.pkl` + nhóm d mới N3: ≤ 3 đỉnh cao nhất / tệp (cách ≥ 0,3 s) của **TB logit chấm dày 3 seed W6B2** (= cột xoá ứng viên) trên 1 636 tệp vi; fold = băm người nói. Kết quả: 4 908 hàng (`experts/P4/n1126/b4v/b4v.py bang`).
- Học: y hệt W6B2 (`ssl_ft8.py hoc`, `FT8_K=6 FT8_DOAN=6 FT8_TAM=0.75 FT8_ONLINE=1 FT8_HOP=2`), chỉ đổi `FT8_BANG`; tag `_w6b4v`, `_w6b4v_s1`, `_w6b4v_s2`; gộp TB logit 3 seed = `_w6b4vm3`; cột `oof/h6w6b4vm3_<s>` (H6 a2z, x1x, x1g + ft).
- GPU: chỉ cuda0, ≤ 2 job (runner `hang_doi_2611a.sh`). Mỗi fold ≈ 2,9 h.

## Cổng (viết 26/11 TRƯỚC khi có số; mã `experts/P4/n1126/b4v/cong.py`)

**Sàng lọc seed 0** (W6B4VBE − W6B2BE, cùng cấu trúc 1 seed cho cả 3 nền; thước cuối):
- S1. 7b vi TB ≥ +0,01.
- S2. 7a vi ≥ −0,005 và vu oan vi (vg + v03, tổng 3 nền) ≤ +1.
- Trượt ⇒ dừng, không học seed 1, 2.

**Natvi** (W6B4VM3 − W6B2M3 ứng viên, thước cuối 3 nền):
1. 7b vi TB ≥ +0,02 và dương ở ≥ 2/3 nền.
2. 7b en TB ≥ 0,65 và ≥ ứng viên − 0,01.
3. 7a vi / en, 10g vi, 11g vi / en ≥ −0,005.
4. Vu oan vi / en (vg + v03, tổng 3 nền) ≤ +1.

**Bộ thực tế** (nền vft4v, `tt_rows_w6b4vm3` − `tt_rows_w6b2m3`, 18 bộ như B3):
5. Vu oan tệp thật vi ngoài miền (`p4_that_ngoai_*` vi + `p4_tepdai_dev_vi`): tổng không tăng và không bộ nào tăng > 1 tệp.
6. catlang_B en, ICSI en vu oan ≤ mốc + 1.
7. Gộp: vu oan mỗi ngôn ngữ tăng ≤ 1 điểm %, xoá vi gộp không giảm.
8. Không ô bắt nào tụt > 2 điểm % và > 1 tệp.

Qua cả 1–8 ⇒ đề nghị Long nhận thay W6B2M3. Báo thêm (không chặn): 10x vi / en, Req 4 vi.

## Chuỗi job (`experts/P4/dem/hang/cho/9v4_*`)

| Job | Việc | Ra |
|---|---|---|
| `9v4_10..14` | học seed 0 fold 0–4 (GPU 4 400) | `m_w6b4v_f*.pt` |
| `9v4_20_sang` | CPU: bao, h6ft8 `h6w6b4vbe`, ghep_thu 3 nền, thước cuối, cổng S | `dem/N1126_B4V_TC.md`, `QUA_SANG` / `TRUOT_SANG` |
| `9v4_3{1,2}{0..4}` | học seed 1, 2 (chỉ khi QUA_SANG) | |
| `9v4_40_nat` | CPU: gộp M3, h6ft8 `h6w6b4vm3`, ghep_thu, thước cuối, cổng 1–4 | `QUA_NAT` / `TRUOT_NAT` |
| `9v4_5{0,1,2}` | chấm dày 18 bộ thực tế, 3 seed (chỉ khi QUA_NAT) | |
| `9v4_60_tt` | CPU: gộp dày, hằng số, bảng thực tế, cổng 5–8 | `dem/N1126_B4V_THUC_TE.md` |

## Kết quả (26/11 16:00)

**TRƯỢT sàng lọc** (`dem/N1126_B4V_TC.md`): 7b vi +0,0046 (+0,009 / +0,010 / −0,005; cần +0,01); 7a vi −0,0002, vu oan vi 29 → 27; 7b en −0,012, 10x en −0,047. Chuỗi tự dừng. Đóng.
