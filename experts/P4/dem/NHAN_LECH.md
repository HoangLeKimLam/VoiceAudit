# NHÃN LỆCH — Pha A4 (h01 I1), 09/11 17:30

Mã `experts/P4/nhan_lech.py`. Cách làm: vá `cham_bo_moi.hoc_fold` lúc chạy, rồi gọi `cham_bo_moi.main`. Không sửa tệp nào có sẵn.

Hai bản:
- **vnl** — ở kênh xoá, bỏ khỏi tập HỌC các ứng viên cách mốc xoá thật 0,1 < d ≤ 0,75 s. Thước 7b tính các đỉnh này là TRÚNG, nhãn cũ lại coi là ÂM. Mỗi fold bỏ ≈ 105 / 7 170 ứng viên xoá. Bước chấm giữ nguyên mọi ứng viên.
- **vnls** — như vnl, cộng thêm dời ứng viên xoá về argmax cột 1 của FT-2 (OOF) trong ± 15 khung. Đặc trưng tính lại (`NL_SNAP=1`), cache ở scratchpad.

Đối chứng: `vctl` (cùng mã, không vá; trùng fcombo từng số).

Log: `experts/P4/dem/log/cham_vnl{,s}.log`. OOF: `experts/P4/oof/vnl.pkl`, `vnls.pkl`.

Số đo bằng proxy 7b của h01: `decode_file` + `cap_rows`, ngưỡng là phân vị max tệp thật ở fold khác; vi tính dòng (b), en tính toàn bộ. Proxy khớp ghep_thu: t5 0,401 / 0,408; fcombo @ 0,4 % 0,364; fcombo en @ 2 % 0,557. Mã: scratchpad `nc0911/h01/probe_nl*.py`, `out_nl*.txt`.

## vnl so với vctl — R / P / F1 kênh xoá, theo FPR
| FPR | vi (b) vctl | vi (b) vnl | ΔF1 vi | en vctl | en vnl | ΔF1 en |
|---|---|---|---|---|---|---|
| 0,2 % | 0,183 / 0,719 / 0,292 | 0,213 / 0,733 / 0,330 | **+0,038** | 0,148 / 0,816 / 0,250 | 0,139 / 0,815 / 0,237 | −0,013 |
| 0,4 % | 0,247 / 0,689 / 0,364 | 0,265 / 0,689 / 0,383 | **+0,019** | 0,235 / 0,734 / 0,356 | 0,250 / 0,711 / 0,369 | +0,014 |
| 0,75 % | 0,283 / 0,645 / 0,393 | 0,291 / 0,658 / 0,403 | +0,010 | 0,351 / 0,667 / 0,460 | 0,349 / 0,673 / 0,460 | 0,000 |
| 1 % | 0,295 / 0,624 / 0,401 | 0,303 / 0,647 / 0,412 | +0,012 | 0,381 / 0,660 / 0,483 | 0,397 / 0,655 / 0,495 | +0,012 |
| 2 % | 0,319 / 0,602 / 0,417 | 0,317 / 0,605 / 0,416 | −0,001 | 0,482 / 0,657 / 0,557 | 0,473 / 0,645 / 0,546 | −0,011 |

**Theo fold, FPR 0,4 %:**

| | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | số fold dương |
|---|---|---|---|---|---|---|
| ΔF1 vi | +0,028 | +0,034 | −0,003 | +0,013 | +0,019 | 4 / 5 |
| ΔF1 en | −0,025 | +0,017 | +0,057 | +0,031 | −0,016 | 3 / 5 |

**Cặp mốc chỉ một bên bắt (FPR 0,4 %):**

| | chỉ vnl bắt | chỉ vctl bắt | p dấu hai phía |
|---|---|---|---|
| vi | 12 | 3 | ≈ 0,035 |
| en | 15 | 7 | ≈ 0,13 |

**Vu oan 03 trên tệp thật** (có dòng ghép hoặc xoá; proxy, đã bỏ tệp Constraint):

| | vctl | vnl |
|---|---|---|
| vi @ 0,4 % | 5 / 570 | **7 / 570** |
| vi @ 1 % | 13 | 14 |
| en @ 0,4 % | 10 | 10 |

LEDGER chính thức `danh_gia` ở f03 0,5 %, so verify_v1 / vctl → vnl:

| chỉ số | verify_v1 / vctl | vnl |
|---|---|---|
| vi dòng (b) 7b | 0,373 | **0,387** |
| vi dòng (b) 7a | 0,644 | 0,644 |
| vi dòng (b) FA03 | 0,011 | **0,016** |
| vi dòng (a) 7b | 0,272 | 0,271 |
| en 7a | 0,828 | **0,824** |
| en 7b | 0,390 | 0,399 |

## vnls (dời đỉnh) — ĐÓNG
So trên cùng cột ghép (cột ghép lấy của vctl, cột xoá lấy của vnls):

| | 0,4 % | 2 % | fold 3 | fold 4 | cặp |
|---|---|---|---|---|---|
| vi ΔF1 | −0,004 | — | −0,059 | — | 12 / 11 |
| en ΔF1 | −0,009 | −0,021 | — | −0,094 | 16 / 17 |

Riêng vi ở 0,2 % được +0,062, nhưng P tụt 0,72 → 0,65.

Thêm một điểm cần lưu ý: tính lại đặc trưng (đi đường `dac_trung_nat`) làm cột ghép đổi: 7a vi (b) 0,644 → 0,614. Đây là hiệu ứng của đường tính lại (giống fz / kcombo trước đây), không phải do dời đỉnh.

## vnl trong t5
Thay fcombo bằng vnl, giữ 6 bản verify còn lại, trung bình 7 bản như cũ:

| | 0,2 % | 0,4 % | 0,75 % | 1 % | 2 % |
|---|---|---|---|---|---|
| vi ΔF1 | +0,002 | 0,000 | +0,001 | +0,002 | 0,000 |
| en ΔF1 | +0,007 | −0,002 | +0,004 | −0,001 | +0,004 |

Không đổi gì: t5 chỉ bắt mốc mà đủ 7 bản cùng đề cử (h01 §1.3 c), nên sửa một bản thì bị 6 bản kia lấn át.

## Kết luận
- **vnl** dương ở vi: +0,02 F1 tại 0,4 %, nằm trong dải +0,01…+0,04 khi FPR 0,2–1 %; 4 / 5 fold dương; cặp 12 so với 3. Đổi lại vu oan vi tăng +2 tệp ở 0,4 % (5 → 7 / 570, tức 0,9 → 1,2 %, vượt mức 1 %).
- en lẫn lộn, nằm trong nhiễu.
- Muốn có tác dụng trên t5 thì phải sửa nhãn cả 7 bản verify.
- Dời đỉnh (vnls): đóng.

## Lệnh đề nghị (agent chính chạy)
```
bash .tmp_v6/wf/run_serial.sh .venv/bin/python -m v6.product.ghep_thu --name p4_vnl --col ghep=experts/P4/oof/vnl.pkl:0 --col xoa=experts/P4/oof/vnl.pkl:1 --f03 0.004 --freg 0.005 --fh 0.0025
bash .tmp_v6/wf/run_serial.sh .venv/bin/python -X utf8 -B experts/P4/bao_3_dong.py --bound gt_p4_vnl --f03 0.004 --out experts/P4/dem/bao_3_dong_p4_vnl_ns004.md
bash .tmp_v6/wf/run_serial.sh .venv/bin/python -X utf8 -B experts/P4/bao_3_dong_en.py --bound gt_p4_vnl --f03 0.004
```
So với fcombo @ f03 0,4 % (`NGANSACH_CHAT.md`: 7a vi (b) 0,622, 7b 0,364, vu oan 5 / 570).

Nếu qua (7b tăng, vu oan ≤ 5 / 570), làm tiếp t5nl. Bước 1 sửa nhãn 6 bản còn lại (mỗi bản ≈ 7 phút qua khoá):
```
for t in ft3b ft3d e3 ebd e5 e4; do
  OMP_NUM_THREADS=8 bash .tmp_v6/wf/run_serial.sh .venv/bin/python -X utf8 -m experts.P4.nhan_lech --ban v${t}nl --p6-tron $t --cham-nat --bo --jobs 16
done
```
Lưu ý: tên OOF ra là `v<tag>nl`; với ft3b / ft3d là `vft3bnl`, `vft3dnl`.

Bước 2 dựng t5nl:
```
.venv/bin/python -m experts.P4.ft3_tron --ten t5nl --ghep vfdt5 --xoa vnl vft3bnl vft3dnl ve3nl vebdnl ve5nl ve4nl
```
Rồi chạy ghep_thu cho t5nl, so với t5_ns004.

**Cập nhật 09/11 (Claude): ĐÃ ĐÓNG theo cổng vu oan** — ghep_thu chính thức p4_vnl_ns004 @ 0,4 %: vi (b) 7b 0,364 → 0,383 nhưng vu oan 5 → 7/570; en 7b 0,356 → 0,369 (CONTEXT #86).
