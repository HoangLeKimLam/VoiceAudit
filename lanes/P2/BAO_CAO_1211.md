# P2 — Báo cáo đầu tiên (12/11/2026)

Người làm: Nhật (P2) cùng Claude. Phiên đầu: cài đặt, năm bước của `README.md` mục «Nhật (P2)».

**Tóm tắt.** Baseline tái tạo khớp tài liệu (Req 4 ở ngân sách 3 %: vi 7,0 % · en 3,8 %). Vu oan tiếng Việt trên tệp 01 gốc tập trung ở một nguồn mà mô hình chưa từng thấy (VSS: 31 / 42 ca); bỏ nguồn này còn 2,2 %. Cổng 01 dựng từ thông tin các kênh đã có chỉ đạt AUC 0,78 (vi) / 0,89 (en), so với đích 0,98. Hướng chọn: hiểu nốt vu oan → bộ âm cứng → đo theo cơ chế lành tính → cổng 01 với thông tin mới. Chưa có gói nào nộp; chưa sửa tệp nào ngoài `lanes/P2/` và `lanes/DE_XUAT/`.

Mọi số ở mục 3–4 là **thăm dò trên OOF natvi / naten, chạy một lần, chưa tinh chỉnh** — không phải kết quả nộp.

---

## 1. Hiểu bài toán (bước 1)

### 1.1 Hệ thống và chỗ của P2
VoiceAudit nhận một tệp ghi âm (vi / en, 3 s – 10 phút), trả hồ sơ giám định sơ bộ với nhãn 01 (chưa sửa) / 02 (hậu kỳ: khử ồn, đổi giọng) / 03 (ghép, chèn, xoá, giọng máy) / 04 (không đủ cơ sở). Chuỗi baseline: K1 điều kiện → XLS-R đóng băng (khung 20 ms + vector gộp) → các kênh chuyên gia (6 kênh khung, 3 đầu cả tệp) → cổng 01 (**chưa có**) → K7 giải mã theo ngưỡng → K8 luật nhãn → K9 hồ sơ.

P2 giữ nhãn 01: ghi âm thật, truyền tải qua ứng dụng, cổng 01, kho tệp thật, bộ âm cứng.

### 1.2 Năm câu của `BAT_DAU.md` mục 9
1. **Vấn đề giữ:** V2 (chuyên gia sàng lọc = cổng 01, kho tệp thật; P0 hợp nhất) và cùng P0 phần «tệp dài và ghi âm thật» của V7. P2 không giữ thao tác nào trong 8 thao tác; chỗ cắm là một đầu cả tệp «có dấu vết sửa».
2. **Req chịu và đích:**
   - Req 4 ≤ 3 % trên natvi / naten; vu oan trên ghi âm thật báo riêng, mỗi cơ chế lành tính ≤ 8 %.
   - Cổng 01: AUC ≥ 0,98; ≤ 10 % tệp thật bị cổng báo «có dấu vết»; Req 2 không tụt quá 5 điểm.
   - Kho phân vị tệp thật thay kho 160 tệp VIVOS; mỗi hàng «01 phủ những gì» ≥ 10 tệp, ≥ 5 người nói.
   - Hiện tại: Req 4 vi 7,0 % · en 3,8 % (OOF, ngân sách 3 %); ghi âm cào 13,0 %; tệp dài 15,3 %; cổng chưa có.
3. **Baseline phải vượt:** bảng ở mục 2, lệnh `ghep_thu`.
4. **Ngân sách vu oan:** ghép và xoá 0,5 % mỗi kênh (`--f03 0.005`), khử ồn đoạn và đổi giọng đoạn 0,5 % (`--freg 0.005`), mỗi đầu cả tệp 0,25 % (`--fh 0.0025`), giọng máy tắt. Thời gian chạy của P2 khi nộp: RTF ≤ 0,02.
5. **Bốn rào:** mục tiêu và phạm vi mảng · thước đo (`ghep_thu`, e2e) · hợp đồng H1–H6 · ngân sách và luật cứng. **Tự do:** cách giải, đầu vào của cổng, mô hình, cách thu dữ liệu.

### 1.3 Điều phải giữ khi làm
- Cổng nộp dạng đầu cả tệp H3 `{"ids": [...], "P": (N, 1)}`, OOF đủ id natvi / naten, 5 fold người nói (`detect.person_fold` = crc32(person) % 5; **không** dùng `meta.fold`). Gói: `experts/P2/cong01_<phienban>/`; âm cứng: `experts/P2/am_cung_v<k>/`.
- Ngưỡng chỉ chọn trên OOF / dev. `scrape*`, `long*` là tập kiểm thử của cả nhóm, chỉ để báo cáo.
- Hỏi trước khi: dùng GPU, chạm tập khoá, xoá / chuyển dữ liệu lớn, chạy việc quá 6 giờ máy, đổi chính sách dữ liệu. Gỡ dữ liệu = `_quarantine`, không xoá.
- Dữ liệu mới: CC BY / BY-SA / CC0, kênh YouTube không chuyên, id tiền tố `p2x_`, tự thu ghi `source = "tuthu"`; trước khi nộp `python -m v6.data.kiem_bo <manifest> --moi` ĐẠT và `python -m v6.data.lockbox check <manifest>`.
- Ranh giới với P3 (quyết định 18): khử ồn đơn sơ mặc định của ứng dụng (WebRTC NS mức 0–2) = 01; khử ồn mạnh / chuyên nghiệp / AI (WebRTC mức 3, chế độ «Cao», công cụ) = 02. Mô hình hiện vẫn học nhãn cũ.

### 1.4 Sáu điểm chưa rõ (đã gửi nhóm trưởng ở `lanes/DE_XUAT/1211_P2_cho-cam-cong01-va-cau-hoi-dau.md`)
1. Khử ồn AI bật mặc định trong ứng dụng gọi: 01 hay 02?
2. Chữ «qua cổng» dùng hai nghĩa ngược nhau trong `lanes/P2/CLAUDE.md` (sơ đồ mục 1 so với mục 2).
3. Số nhóm ghi âm cào tiếng Việt: tài liệu ghi 11, gói có 8.
4. Gói P2 không có âm thanh natvi / naten (chỉ manifest, OOF, vector gộp).
5. Bản đề xuất đã nộp ghi cứng «160 tệp VIVOS», trong khi đích của P2 là thay kho này.
6. 75 dòng manifest thiếu tệp âm thanh, đều thuộc `nen_cuc_bo`.

---

## 2. Baseline tái tạo (bước 2)

| Lệnh | | Req 1 | Req 2 | Req 3 | Req 4 | So với tài liệu |
|---|---|---|---|---|---|---|
| `ghep_thu --name nen` (điểm F) | en | 0,682 | 0,655 | 0,976 | 7,3 % | khớp |
| | vi | 0,546 | 0,491 | 0,956 | 10,1 % | khớp |
| `ghep_thu --name ngansach3 --f03 0.005 --freg 0.005 --fh 0.0025` | en | 0,620 | 0,552 | 0,985 | **3,8 %** | khớp |
| | vi | 0,482 | 0,388 | 0,961 | **7,0 %** | khớp |

- Báo cáo tạo lại (`.tmp_v6/results/ghep_thu_nen.md`, `ghep_thu_ngansach3.md`) giống hệt bản trong gói.
- Kiểm cài đặt: `ghep_thu selftest` đạt, `kiem_bo selftest` đạt, `test_scrape` 30/30, `golden` 9/9, mô hình 4/4.
- **Chưa chạy lại e2e.** Số ghi âm cào (13,0 % = 95/732; vi 39/350, en 56/382; 84 tệp bị gán 02) và tệp dài (15,3 %) lấy từ báo cáo có sẵn.

---

## 3. Số đo thăm dò (bước 3–4)

Thiết lập chung: `Ctx9("fuse1", "fuse1", "h2", NAT_SETS)`, ngân sách 3 % như dòng `ngansach3`; 9010 tệp (1618 tệp thật, 7392 tệp sửa). Kịch bản: `lanes/P2/tham_do/vu_oan_theo_nguon.py`, `lanes/P2/tham_do/tham_do_cong01.py`.

### 3.1 Ai bị vu oan

| Nhóm tệp thật | vi | en |
|---|---|---|
| Tất cả | 65/939 = 6,9 % | 25/679 = 3,7 % |
| 01 gốc | 42/800 = 5,2 % | 15/600 = 2,5 % |
| Vừa chuyển sang 01 (WebRTC NS ≤ 2) | 23/139 = 16,5 % | 10/79 = 12,7 % |

Tệp 01 gốc tiếng Việt theo nguồn:

| Nguồn | Vu oan | Số người nói | Fold lớn nhất chiếm (mọi tệp của nguồn) |
|---|---|---|---|
| celeb | 8/233 = 3,4 % | 75 | 31 % |
| vox | 1/71 = 1,4 % | 16 | 29 % |
| vsasv | 2/200 = 1,0 % | 12 | 33 % |
| **vss** | **31/296 = 10,5 %** | 2 | **99 %** (1992/2020 tệp ở fold 0) |

- **Một kênh chiếm 31/42 ca.** 293/296 tệp thật VSS thuộc `vss:nguyenkhangofficial` (chương trình phỏng vấn nhiều tập), toàn bộ ở fold 0. Mô hình fold 0 gần như không học tệp VSS nào, nên 10,5 % là vu oan trên **nguồn chưa từng thấy**.
- **Hai cách báo:** 01 gốc vi 5,2 %; bỏ VSS 11/504 = **2,2 %**.
- **Bỏ VSS chưa đủ đạt đích:** hệ thống vi không VSS: Req 4 4,9 %, Req 2 0,352 (so với 7,0 % và 0,388). Phần còn lại chủ yếu là tệp vừa chuyển nhãn: 19/23 ca do kênh khử ồn đoạn.
- **Phần giải thích được:** 54/65 ca vu oan vi (83 %) thuộc hai nguyên nhân: nguồn VSS (31) và tệp vừa chuyển nhãn mà mô hình còn học nhãn cũ (23).
- **Kênh gây vu oan VSS:** xoá lời 26, ghép 4, đổi giọng đoạn 1. Rải ở 24/112 tập, nhiều nhất 3 ca một tập; tập số 120–149: 19/131, tập 0–29: 4/59.
- **Độ dài** (01 gốc, bỏ VSS): vi < 6 s 0/200, ≥ 6 s 11/304; en < 6 s 2/151, ≥ 6 s 13/449.
- **Tiếng Anh:** 12/15 ca vu oan 01 gốc từ edacc (12/161 = 7,5 %); voxp 3/377; ami 0/62. edacc rải đều các fold, nên không phải cùng nguyên nhân với VSS.

Chưa kiểm: VSS có phải bản đã cắt dựng không (chưa nghe; gói không có âm thanh natvi). Tài liệu ghi 212 tệp chuyển nhãn và 5,3 % / 2,6 %; ở đây đếm được 218 tệp (theo `meta.edits_khong_tinh`) và 5,2 % / 2,5 % — chưa rõ lệch do đâu.

### 3.2 Cổng 01 thăm dò

Hồi quy logistic, 5 fold người nói, học «tệp sửa» so với «tệp thật». Ngưỡng cổng: phân vị 90 % của tệp thật cùng ngôn ngữ ở fold khác. Mô phỏng cắm: tệp dưới ngưỡng cổng và đang bị gán 02 / 03 → 01.

| Cổng | AUC vi / en | Tệp thật bị cổng báo vi / en | Req 4 vi / en | Req 2 vi / en |
|---|---|---|---|---|
| Không cổng | — | — | 7,0 % / 3,8 % | 0,388 / 0,552 |
| A: max 6 kênh + 3 đầu (baseline tài liệu gợi ý) | 0,715 / 0,838 | 21,1 % / 10,0 % | 3,7 % / 1,5 % | 0,244 / 0,422 |
| B: thống kê quỹ đạo điểm + độ dài + 3 đầu | 0,754 / 0,881 | 23,6 % / 10,5 % | 4,7 % / 2,1 % | 0,283 / 0,485 |
| C: vector gộp XLS-R (PCA 128) | 0,713 / 0,807 | 16,0 % / 9,6 % | 2,5 % / 0,8 % | 0,231 / 0,342 |
| D: trung bình logit của B và C | 0,784 / 0,889 | 20,2 % / 10,2 % | 4,1 % / 2,0 % | 0,313 / 0,505 |

- Không bản nào gần AUC 0,98. Bản tốt nhất (D) làm Req 2 tụt 7,5 điểm (vi) và 4,7 điểm (en).
- Ngưỡng «≤ 10 % tệp thật bị báo» giữ được ở tiếng Anh, không giữ được ở tiếng Việt (16–24 %), cùng nguyên nhân VSS ở fold 0.
- Khớp với số cũ của nhóm trưởng (`lanes/P2/Y_TUONG.md`): cổng từ điểm khung 0,786 / 0,829; thêm số đo tay 0,800 / 0,853.
- Kết luận: cổng dùng lại thông tin các kênh đã có thì trần khoảng 0,8–0,9; muốn hơn phải có thông tin mới.

---

## 4. Hướng đã chọn và lý do (bước 3–4)

### 4.1 Ba hướng tự đề xuất trước khi đọc ý tưởng của nhóm trưởng
1. **Đo vu oan theo cơ chế** bằng bộ lành tính ghép cặp (mỗi cơ chế áp riêng lên cùng một tệp chắc chắn 01) + tệp tự thu qua ứng dụng thật.
2. **Cổng 01 dựa trên nhất quán trong tệp:** so vùng bị báo với phần còn lại của chính tệp đó (nền, băng thông, vang, dấu nén).
3. **Hiệu chuẩn ngưỡng theo nhóm và độ dài** (p-value theo nhóm, mỗi người nói một trọng số, chuẩn hoá theo độ dài).

### 4.2 So với `Y_TUONG.md`, `Y_TUONG_CHUNG.md`, `HUONG_PHUONG_PHAP.md`

| Hướng | Bằng chứng của nhóm trưởng | Quyết định |
|---|---|---|
| 1 | Trùng Chặng 1 và 3. Số cũ (mô hình 02/10): rớt gói 2 % → 30 %, tạm dừng 23 %, cổng ồn 3 % | Giữ. Xin mã cũ `build_benign.py`, `eval_benign.py`, `rules.py` |
| 2 | Số đo tay tại mối nối ≤ 0,68 (embedding 0,87–0,98); số đo tay làm cổng 0,598 / 0,657; đặc trưng đo kênh từng cho 97,9 % ảo. Nhưng ΔPSD, ΔRT60 theo đoạn, MDCT nén kép chưa ai đo | Hạ ưu tiên. Thử ở vai bác cảnh báo trên tệp thật; chỉ đo trên chỗ sửa cùng nguồn để tránh số ảo do khác kênh |
| 3 | Ngưỡng theo chế độ điều kiện: ± 3 điểm, không lợi. Trộn bằng mô hình thứ hai: không hơn | Bỏ phần ngưỡng: nguồn đã thấy đã ở 1–3,4 %, nguồn lạ thì hiệu chuẩn không cứu được. Giữ cách báo cáo theo nguồn |

Lấy thêm từ nhóm trưởng: bộ âm cứng đi trước cổng; mô hình «dấu vết bình thường» một lớp theo nguồn (so với hướng 2 trên cùng thước).

### 4.3 Thứ tự làm
1. **Hiểu nốt vu oan.** Nghe 31 tệp VSS bị vu oan; tách cơ chế trên ghi âm cào (cần `scores.npz` từng tệp từ lượt e2e của P0, hoặc tự chạy lại).
2. **Bộ âm cứng v1** (`experts/P2/am_cung_v1/`): đoạn tệp thật làm kênh nổ, từ VSS và dữ liệu cào, chia fold theo nhóm kênh.
3. **Bộ lành tính ghép cặp theo cơ chế** (T2.1–T2.7), thu tệp chắc chắn 01, thêm nguồn tiếng Việt.
4. **Cổng 01.** Nộp bản baseline đúng hợp đồng với số thật; rồi thử tương phản trong tệp và mô hình một lớp, chọn theo AUC và mức tụt Req 2.

Khác thứ tự gợi ý của nhóm trưởng ở một điểm: cổng 01 xếp sau bộ lành tính, vì mục 3.2 cho thấy chưa có thông tin mới thì cổng không đạt đích.

### 4.4 Giả thuyết đang giữ (chưa kiểm)
- Bất thường vu oan tiếng Việt và vu oan 13 % trên ghi âm cào là cùng một hiện tượng: nguồn mô hình chưa thấy (VSS 10,5 % gần bằng cào vi 11,1 %). Suy từ hai con số gần nhau, chưa có phép đo trực tiếp.
- Vu oan VSS do kênh xoá lời có thể là vết cắt dựng thật của chương trình. Cần nghe.

---

## 5. Việc tiếp theo

| Việc | Ai làm | Chờ gì |
|---|---|---|
| Nghe 31 tệp VSS bị vu oan + 31 tệp VSS không bị | Nhật | âm thanh natvi từ P0 |
| Tách cơ chế vu oan trên ghi âm cào | Claude | `scores.npz` từ P0, hoặc Nhật đồng ý chạy e2e vài giờ máy |
| Bộ âm cứng v1 | Claude | hai việc trên |
| Dựng bộ lành tính ghép cặp | Claude | mã cũ từ P0 (nếu không có thì viết mới) |
| Tự thu tệp chắc chắn 01, gửi qua Zalo / Messenger / Telegram / WhatsApp | Nhật + người ghi | — |
| Tìm thêm kênh tiếng Việt không chuyên, giấy phép mở | Claude đề xuất, Nhật duyệt kênh | — |

Đang chờ nhóm trưởng trả lời: `lanes/DE_XUAT/1211_P2_cho-cam-cong01-va-cau-hoi-dau.md`.

---

## 6. Ghi chú môi trường (máy của Nhật, Windows)

- Kho ở `D:\AI002\VoiceAudit`, nhánh `lane/p2`. Gói dữ liệu gốc còn ở `D:\AI002\du_lieu_P2` (đã chép vào kho, chưa xoá).
- `requirements.txt` không cài thẳng được: `deepfense==0.2.2` xung đột với `torch==2.14.0+cpu`; `webrtcvad==2.0.10` và `Resemblyzer` cần trình biên dịch C++. Đã cài: mọi gói trừ ba gói đó, rồi `webrtcvad-wheels`, rồi `pip install --no-deps deepfense==0.2.2 Resemblyzer==0.1.4`. Không sửa `requirements.txt`.
- ffmpeg cài bằng winget, phải đặt `VA_FFMPEG_DIR` và PATH tới thư mục `bin` của nó.
- `python -m v6.product.tai_mo_hinh` có thể báo WinError 1314; chạy lại là xong.
- Chạy Python của kho với `PYTHONIOENCODING=utf-8`; việc nặng qua `bash .tmp_v6/wf/run_serial.sh`.
