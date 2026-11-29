# BAO mep_ghep — Req 11 vi (IoU vùng ghép) bằng ĐIỂM KHUNG cột 0, không đổi giải mã

Agent `mep_ghep`, 16/11. Mã: `experts/P4/n1116/mep_ghep/`. Cache: `experts/P4/cache/n1116_mep_ghep/`. Bảng: `experts/P4/dem/N1116_MEP.md`.

## Trạng thái
- [đang] Bước 1 giải phẫu 11g (CPU, `gp.py`).

## 0. Cổng — đặt TRƯỚC khi xem số (ghi 16/11, trước mọi phép đo của bản mới)

Thước cuối `tc.py --thuoc cuoi`, 3 seed (vft4v / vft4vs1 / vft4vs2), so **TR3** (`gt_p4_tr3_<s>_ns005`); cột xoá giữ `oof/h6i8f_<s>.pkl:1`. Bản mới chỉ đổi cột 0 `ghep` (cột 4 không đụng, fspl = 0).
- **11g vi TB ≥ +0,01** và **≥ 2/3 seed tăng**;
- 7a vi TB không giảm > 0,005;
- 10g vi TB không giảm;
- vg vi (tổng 3 seed) ≤ +1;
- 11g en TB không giảm > 0,005.
Báo thêm một dòng cùng cột 0 mới với cột xoá FTBE `oof/h6ftbe_<s>.pkl:1` (không vào cổng).

Mẫu số 11g (`do_dinh_vi.contrib1011`): mỗi thao tác ghép trong tệp không Constraint 04 có ≥ 1 dòng ghép giao (IoU > 0) đóng góp IoU max; 11g = TB. Thao tác không có dòng giao không vào mẫu số.

## 1. Giải phẫu 11g (TR3, thước cuối, A2X @ 0,5 %) — CPU, xong

Mã `experts/P4/n1116/mep_ghep/gp.py` (chạy lại Ctx9 + A2X y hệt `wx.do_bound`, ghi từng thao tác ghép → `cache/n1116_mep_ghep/gp_<bound>.pkl`) + `an.py` (bảng). Tái lập đúng 11g của `tc.py`: vi 0,7972 / 0,8087 / 0,7929, en 0,8558 / 0,8563 / 0,8444.

**Cột 0 của TR3 là chuỗi gai**: điểm chỉ đặt tại khung ứng viên (đỉnh p, hai khung kề 0,7 p — `ra_khung`), còn lại ≈ 0. Đỉnh vượt τ thì gần như bão hoà (1,02–1,03 × τ, τ vi ≈ 0,975–0,983) ⇒ «đỉnh tù / làm nhọn» không có nghĩa trên cột này; mép đỉnh khi có thì đã rất sát mép thật (sai trung vị 0,015 s).

| vi (seed vft4v / vft4vs1 / vft4vs2) | | | |
|---|---|---|---|
| thao tác có dòng giao (mẫu số 11g) | 673 | 659 | 652 |
| IoU < 0,8 | 30,5 % | 27,8 % | 30,5 % |
| — chỉ mép trái sai / chỉ mép phải / sửa riêng mép nào cũng đủ / phải sửa cả hai | 75 / 71 / 35 / 24 | 74 / 57 / 32 / 20 | 73 / 63 / 36 / 27 |
| — dòng là dòng MỘT đỉnh (A1 chọn đề cử) / dòng cặp hai đỉnh / dòng A2X | 158 / 45 / 2 | 145 / 34 / 4 | 154 / 42 / 3 |
| nguyên nhân theo mép sai: mép dòng ≤ 0,5 s nhưng KHÔNG nằm trên đỉnh nào (A1 đoán mép kia) | 136 | 123 | 134 |
| — đỉnh ≥ τ trên mép dòng nhưng lệch (thường là đoạn < 0,3 s: hai mép gộp một đỉnh) | 61 | 46 | 54 |
| — không có đỉnh ≥ τ trong ±0,5 s quanh mép thật | 40 | 44 | 47 |
| — **ghép nhầm cặp** (đỉnh đúng có, dòng lấy mép ở đỉnh khác > 0,5 s) | **13** | **10** | **10** |
| — đỉnh đúng có, dòng lấy mép khác > 0,5 s không trên đỉnh | 14 | 12 | 17 |
| \|sai\| mép xấu (một mép): trung vị / ≤ 0,1 s / > 1 s | 0,15 s / 45 % / 23 % | 0,14 s / 44 % / 23 % | 0,16 s / 41 % / 25 % |

**Theo độ dài đoạn ghép** (n / IoU TB / phần thiếu Σ(1 − IoU)/N):

| vi | < 0,3 s | 0,3–0,6 s | 0,6–2 s | > 2 s | tổng thiếu |
|---|---|---|---|---|---|
| vft4v | 225 / **0,654** / **0,116** | 182 / 0,875 / 0,034 | 221 / 0,881 / 0,039 | 45 / 0,788 / 0,014 | 0,203 |
| vft4vs1 | 211 / **0,674** / **0,104** | 176 / 0,892 / 0,029 | 227 / 0,872 / 0,044 | 45 / 0,797 / 0,014 | 0,191 |
| vft4vs2 | 216 / **0,660** / **0,113** | 177 / 0,875 / 0,034 | 215 / 0,866 / 0,044 | 44 / 0,759 / 0,016 | 0,207 |
| en vft4v | 188 / 0,677 / 0,069 | 194 / 0,894 / 0,023 | 366 / 0,923 / 0,032 | 132 / 0,868 / 0,020 | 0,144 |

- **Một phần ba thao tác vi có dòng giao là đoạn < 0,3 s** (find_peaks `distance` 15 khung = 0,3 s ⇒ hai mép gộp thành MỘT đỉnh; 90–92 % thành dòng một đỉnh), IoU TB 0,65–0,67, chiếm **55 %** phần thiếu 11g vi. Nếu riêng nhóm này đạt IoU ≥ 0,85 thì 11g vi ≈ 0,86–0,87.
- Với đoạn < 0,3 s: đỉnh nằm ở mép đầu 44 %, mép cuối 56 % (gần tung đồng xu); **mép kia KHÔNG có ứng viên nào trong cột 0** (chỉ 9 % có cực đại địa phương trong ±40 ms; cửa sổ 0,06–1 s phía đó thường trống) ⇒ A1 phải đoán phía và độ dài chỉ từ cột 4.
- **Ghép nhầm cặp chỉ ≈ 10–13 mép / seed** (≈ 5 % số dòng < 0,8): với 11g, nguyên nhân chính không phải nhầm cặp (khác 10g ở `BAO_ssl_ghep`), mà là **đoạn ngắn một đỉnh**.

**Hướng chọn (đặt sau giải phẫu, TRƯỚC khi xem số bản mới)**: thêm **đỉnh phụ dưới ngưỡng ở mép kia** của đỉnh một-mình — giá trị α × đỉnh neo (α < 1 ⇒ max mỗi tệp không đổi ⇒ ngưỡng / dòng giải mã / vu oan không đổi; đặt trong ≤ 14 khung quanh đỉnh neo ⇒ `find_peaks(distance 15)` của A2X tự bỏ ⇒ kênh cặp không đổi). Giải mã cố định đã có lối dùng thông tin này: nhánh `gan` của v3 (cực đại cột 0 ≥ 0,2 τ cách 0,1–1 s) và đề cử «cặp với đỉnh phụ» (top-3 mỗi phía) của A1. Hai bước:
- **2a (trần, dùng nhãn — chỉ chẩn đoán, không nộp)**: đặt đỉnh phụ đúng tại mép thật kia của đoạn < 0,3 s, α 0,5 / 0,3; thêm một bản mọi độ dài. Nếu trần 11g vi < +0,02 → dừng hướng này (giải mã không dùng thông tin).
- **2b (bản thật)**: bộ đoán vị trí mép kia (phía + khoảng cách) cho mỗi đỉnh cột 0, OOF 5 fold theo người, từ đặc trưng w2v-BERT 2.0 đóng băng đã trích ở `cache/n1116_ssl_ghep/f_w2vbert.npy` (±25 khung quanh mỗi ứng viên `h32_bag3/ung.pkl`); áp như nhau cho mọi tệp (cả tệp thật) → `ghep_thu` 3 seed → cổng §0.

**Đặt trước cho 2b** (ghi trước khi có số OOF của bộ đoán): α = 0,5 (đỉnh phụ = 0,5 × đỉnh neo, hai khung kề 0,7×), chỉ đặt khi P(«không có mép kia») < 0,5, lệch = argmax; áp cho MỌI cực đại địa phương cột 0 (> 2e-4) của mọi tệp (`assert` max tệp không đổi). Không tinh chỉnh α / ngưỡng sau khi xem số.

## 2a. Trần (oracle, dùng nhãn, seed vft4v) — `orc.py`, xong

Một lần nạp Ctx9 TR3 vft4v; đặt đỉnh phụ tại mép thật kia cho thao tác ghép có đúng MỘT mép có đỉnh ≥ τ (≤ 0,1 s), chỉ tệp nat không thật (ngưỡng / tệp thật không đổi).

| biến thể | đỉnh phụ | 7a vi | 10g vi | **11g vi** | vg vi | 7a en | 10g en | 11g en | vg en |
|---|---|---|---|---|---|---|---|---|---|
| TR3 | — | 0,8045 | 0,6972 | 0,7972 | 3 | 0,8632 | 0,8199 | 0,8558 | 6 |
| đoạn < 0,3 s, α 0,5 | 510 | 0,8045 | 0,6983 | **0,8163 (+0,0191)** | 3 | 0,8642 | 0,8209 | 0,8647 | 6 |
| đoạn < 0,3 s, α 0,3 | 510 | 0,8045 | 0,6983 | 0,8161 (+0,0189) | 3 | 0,8642 | 0,8209 | 0,8632 | 6 |
| mọi độ dài, α 0,5 | 888 | 0,8057 | 0,7051 | 0,8245 (+0,0273) | 3 | 0,8667 | 0,8378 | 0,8794 | 6 |

- Giải mã cố định CÓ dùng đỉnh phụ (vu oan / 7a không đổi như thiết kế), nhưng chỉ một phần: trần cho nhóm < 0,3 s là **+0,019** (so với +0,06 nếu mọi đoạn ngắn đạt IoU 0,85) — A1 (HGB chọn đề cử) không luôn chọn cặp (neo, đỉnh phụ).
- Theo luật 2a (trần < +0,02 → dừng): **biến thể ≤ 14 khung / < 0,3 s TRƯỢT sát nút (+0,0191)**. Bản mọi độ dài +0,027, nhưng bộ đoán chỉ nhìn ±0,5 s (cửa sổ đặc trưng ±25 khung) ⇒ đo thêm trần của đúng biến thể đoán được: **≤ 24 khung / đoạn < 0,5 s** (`orc2`); chỉ chạy 2b nếu trần đó ≥ +0,02.

**orc2 (xong, seed vft4v, cùng cách đo)**: ≤ 24 khung / đoạn < 0,5 s, α 0,5: 11g vi 0,8184 (**+0,0212**), 10g vi 0,6994, 7a / vg không đổi, 11g en 0,8669; đoạn < 0,3 s với đỉnh phụ sát ngưỡng (0,95 × min(neo, τ)): 0,8214 (+0,0242; chỉ tham khảo, α đã khoá 0,5); ≤ 14 khung / < 0,5 s: 0,8155. ⇒ biến thể **_d24** qua luật 2a (sát nút) → chạy 2b với `doi.py --bien _d24`.

## Trạng thái (16/11, phiên điều phối sắp tắt — mọi bước còn lại là job xích, tự chạy)
- Xong: giải phẫu (§1), trần 2a + orc2 (§2a). Chưa có số 2b.
- Chuỗi job (`experts/P4/dem/hang/cho/`, bản gốc ở `experts/P4/n1116/mep_ghep/jobs/`):
  1. `9m_00_orc2.job` (CPU): orc2 đã có log ⇒ chỉ chạy `quyet.py` (luật 2a TRONG job: trần d24 ≥ +0,02 → `cache/n1116_mep_ghep/QUYET = chay`; ngược lại `dung` + ghi lý do vào `experts/P4/dem/N1116_MEP.md`).
  2. `9m_01_doi_hoc.job` (GPU cuda0, 1 800 MiB; DEP: có `QUYET` và smoke CPU `doi.py hoc --lim` đã kết thúc): nếu `QUYET = dung` thì `exit 0`; ngược lại `doi.py hoc --bien _d24` → `cache/n1116_mep_ghep/doi_oof_d24.npy` + in độ chính xác OOF.
  3. `9m_02_bao.job` (CPU; DEP: `xong/9m_01_doi_hoc.job`): nếu `dung` thì `exit 0`; ngược lại `doi.py day --tag _d24 --ra mepd` → `oof/mepd_<s>.pkl` → `ghep_thu` 3 seed `p4_mepd_<s>_ns005` (xoá `h6i8f`) và `p4_mepdf_<s>_ns005` (xoá `h6ftbe`) → `tc.py --thuoc cuoi` (`N1116_MEP_tc.md`) → `bang.py` → **`experts/P4/dem/N1116_MEP.md`** (11g / 7a / 10g / vg theo seed + cổng §0 tự chấm cho MEPD).
- Lệnh chạy tay nếu job lỗi (từ KHO):
  - `.venv/bin/python -X utf8 -B -W ignore experts/P4/n1116/mep_ghep/quyet.py`
  - `.venv/bin/python -X utf8 -B -W ignore experts/P4/n1116/mep_ghep/doi.py hoc --bien _d24` (GPU) rồi `... doi.py bao --tag _d24`
  - `... doi.py day --tag _d24 --ra mepd`, rồi các dòng `ghep_thu` / `tc.py` / `bang.py` trong `jobs/9m_02_bao.job`.
- Chỗ yếu: `doi.py hoc` mới qua selftest + smoke CPU 3 000 tâm (smoke đang chạy lúc xếp job; job GPU chờ nó xong); VRAM 1 800 MiB lấy theo đầu cùng cỡ của `ssl_ghep` (đo 939 MiB allocated), chưa đo riêng. Trần 2a chỉ 1 seed. Đỉnh phụ 15–24 khung có thể vào kênh cặp A2X (find_peaks distance 15 không chặn) — ngưỡng cặp tính lại trên tệp thật (cũng có đỉnh phụ) nên vẫn đúng ngân sách, nhưng vg có thể lệch ±1–2.
