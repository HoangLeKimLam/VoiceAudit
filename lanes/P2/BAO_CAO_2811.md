# P2 — Báo cáo 28/11: cào thêm kênh tiếng Việt, bộ `p2x_caovi`

**Tóm tắt:** ghi âm thật tiếng Việt ngoài đời tăng từ 8 lên **36 nhóm kênh** (đích ≥ 30). Bộ mới `p2x_caovi` có 219 tệp bản gốc từ 28 nhóm kênh mới, qua cả hai lệnh kiểm bắt buộc. Trên 28 nhóm mới, hệ thống vu oan (gán 02 / 03) **6,4 %** tệp, so với 12,6 % trên 8 nhóm cũ; hai khoảng tin cậy chồng nhau nên chưa kết luận được là thấp hơn thật. YouTube chặn tải hai lần, còn khoảng 60 tệp chưa tải.

## 1. Giả thuyết và việc đã làm

Giả thuyết: con số vu oan trên ghi âm thật tiếng Việt (11–13 %) đang dựa trên 8 nhóm kênh, trong đó ba kênh chiếm hơn nửa số tệp, nên có thể là đặc điểm của vài kênh chứ không phải của «ghi âm thật» nói chung. Cần thêm nhiều nhóm kênh, mỗi nhóm ít tệp.

Đã làm, theo đúng chuỗi cào `v6/scrape` (không sửa mã chuỗi; giới hạn về kênh mới bằng lớp bọc ở `lanes/P2/cao/`):

| Bước | Kết quả |
|---|---|
| Tìm kênh (16 truy vấn tìm video giấy phép CC) | 1 223 kênh, 670 kênh có tiêu đề tiếng Việt |
| Loại tập khoá (`crc32('yt:<kênh>') % 5 == 0`) | bỏ 144 kênh, không tải, không giữ |
| Chọn tay kênh không chuyên, dưới 10 nghìn đăng ký | **81 kênh** (đợt a 20, đợt b 61); 19 kênh đợt đầu bị gạch vì trên 10 nghìn đăng ký hoặc là kênh chính thức |
| Khám phá + cổng giấy phép (tối đa 6 video / kênh) | 74 kênh có ít nhất một video CC BY qua cổng |
| Tải (chỉ âm thanh, không cookie) | **128 tệp / 72 kênh**, 3,1 GB; YouTube chặn sau 94 tệp (27/11) và sau 34 tệp nữa (28/11, tốc độ 1 MB/s) |
| Kiểm định dạng | 125 tệp qua; 3 tệp bitrate dưới 64 kbps |
| **Lọc nội dung** | **37 tệp / 28 kênh qua (30 %)**, giữ 16,8 giờ lời nói |
| Cắt đoạn, nhận dạng lời, nhận dạng ngôn ngữ (GPU) | 1 042 đoạn chuẩn, 108 đoạn dài |
| Gom giọng nói (36 kênh tiếng Việt, cũ lẫn mới) | không cặp kênh nào bị gộp (ngưỡng 0,95; cặp gần nhất 0,915) |
| Trùng lặp | 0 cặp trùng giữa video mới, 0 trùng với host cũ / host tự nhiên |
| Host | chuẩn 1 019 đoạn, 3,48 giờ; dài 107 đoạn, 2,02 giờ; 28 nhóm |
| Bộ `p2x_caovi` (tối đa 6 tệp / video) | **219 tệp, 0,75 giờ, 28 nhóm, 37 video** |

Lý do tệp bị bộ lọc nội dung loại (một tệp có thể dính nhiều lý do): quá nhiều vết cắt 62 · méo do quá mức 26 · mức âm lượng 16 · ít lời nói 12 · không còn đoạn giữ được 9 · nhạc 7 · quá nhiều người nói 1.

## 2. Bộ `p2x_caovi`

- Chỗ để: `data_labels/v6/p2x_caovi/` (manifest, wav, thẻ bộ `README.md` có bảng 28 kênh kèm lý do chọn và số người đăng ký, và 53 kênh đã chọn nhưng chưa có tệp kèm lý do).
- Chỉ bản gốc, nhãn 01 «có khả năng»; mã tệp `p2x_caovi_nguyen_ban_NNNN`; toàn bộ giấy phép CC BY.
- Nhóm = kênh. Số tệp theo fold người nói: fold 1: 60 · fold 2: 24 · fold 3: 42 · fold 4: 93 (số nhóm 8 · 4 · 5 · 11). Không có fold 0 vì đó là tập khoá.
- `python -m v6.data.kiem_bo … --moi` → **ĐẠT**; `python -m v6.data.lockbox check …` → **ok**.
- Host để dùng tiếp (âm cứng, kho phân vị, bản sửa): `data/scrape/p2x_hosts_vi/hosts.jsonl`, `data/scrape/p2x_hosts_long_vi/hosts.jsonl`.
- Bộ `scrapevi` của nhóm, `hosts_vi/hosts.jsonl`, `spk_groups.json` **không bị đụng tới**. Các tệp trạng thái cào có bản sao trước khi thêm dòng (đuôi `.truoc_2711`).

## 3. Vu oan trên nhóm kênh mới

Chấm bằng hệ thống v9F, điểm F, có ngưỡng theo độ dài, chạy GPU fp32 (cả bộ mới lẫn bộ cũ cùng một đường chấm). «Vu oan» = tệp thật bị gán 02 / 03; 04 «vùng xám» đếm riêng. Khoảng 95 % lấy mẫu lại theo nhóm kênh.

| Bộ | Tệp | Nhóm | Vu oan (02 / 03) | 04 vùng xám | Không ra 01 |
|---|---|---|---|---|---|
| `scrapevi` bản gốc (cũ) | 285 | 8 | 36 = 12,6 % (7,4–19,1) | 41 = 14,4 % | 77 = 27,0 % |
| **`p2x_caovi` (mới)** | 219 | 28 | **14 = 6,4 % (2,6–11,0)** | 26 = 11,9 % | 40 = 18,3 % |
| Gộp | 504 | 36 | 50 = 9,9 % (5,9–13,8) | 67 = 13,3 % | 117 = 23,2 % |

- 14 tệp vu oan của bộ mới đều là 02: khử ồn cả tệp 5, đổi giọng cả tệp 5, khử ồn một đoạn 4. **Không tệp nào bị gán ghép / chèn (03).**
- 24 / 26 tệp 04 vùng xám do đầu «khử ồn cả tệp» (xác suất hiệu chỉnh 0,4–0,6).
- Vu oan dính ở 8 / 28 nhóm mới (bộ cũ: 7 / 8 nhóm). Một kênh (`UCEtEl_tlC3EIR5fkkqMr15w`) có 10 / 12 tệp không ra 01.
- Nguồn số: `.tmp_v6/results/p2_vu_oan_caovi_p2_caovi_gpu.json`; lệnh: `python lanes/P2/cao/vu_oan_caovi.py`.

**Đọc thế nào:** con số gộp 9,9 % trên 36 nhóm là ước lượng đáng tin hơn 12,6 % trên 8 nhóm. Vẫn cao hơn đích: Req 4 ≤ 3 %, mỗi cơ chế lành tính ≤ 8 %. Hai đầu cả tệp (khử ồn, đổi giọng) tiếp tục là nguồn vu oan chính, khớp với hướng đã đề xuất ở `lanes/DE_XUAT/2711_P2_mau-am-that-va-kho-phan-vi.md`.

## 4. Ô tụt, lỗi, giới hạn

- **Bộ lọc nội dung loại 70 % tệp của kênh không chuyên**, phần lớn vì «quá nhiều vết cắt» (trên 4 vết / giờ). Chưa kiểm được bao nhiêu trong đó là loại nhầm (bộ dò vết cắt có thể phản ứng với tiếng động của bản ghi điện thoại). Hệ quả: bộ thật đang lệch về bản ghi sạch kiểu bài giảng (177 / 219 tệp là một người nói chính); loại bản ghi khó nhất cho Req 4 lại bị loại trước khi vào bộ. Tôi giữ nguyên ngưỡng của chuỗi để bộ mới cùng chuẩn với bộ cũ.
- **Vu oan trên bộ mới có thể thấp hơn bộ cũ vì cách lấy mẫu**, không phải vì kênh mới dễ hơn: bộ mới tối đa 6 tệp / video và 12 tệp / kênh; bộ cũ có kênh 66 tệp.
- **YouTube chặn hai lần.** Không dùng cookie theo luật. Kế hoạch còn lại là 61 tệp (39 giờ âm thanh) cho 30 kênh; 53 kênh đã chọn chưa có tệp qua lọc, trong đó 23 kênh đã hết video CC để thử.
- **Chưa nghe tay.** Chưa ai xác nhận «chưa biên tập» trên mẫu nghe.
- **Gom giọng nói không tách tốt:** 45 cặp kênh có độ giống 0,85–0,92 (cả những cặp kênh cũ chắc chắn khác người), nên vùng «cần nghe» không dùng được để kết luận. Năm cặp gần nhất liên quan kênh mới: Fori Center ↔ kênh cũ `UCAd__HpYO1As5vHX5XhZSCg` (0,915) · Chí Bình Bò Tót ↔ Vũ Trọng Long (0,904) · Tư Vấn Du Học Á - Âu ↔ kênh cũ `UCXeQ5kUBh0ST3ttwvoDdVqg` (0,902) · HaLinhIEC Admin ↔ Phượng Hải JSC (0,893) · Chí Bình Bò Tót ↔ Cương Big (0,891).
- **Kiểm trùng lặp với tệp gốc cũ không làm được trên máy này** (gói P2 không kèm tệp gốc của video cũ); chỉ đối chiếu với các đoạn host cũ.
- Điểm chấm bằng fp32 trên GPU, lệch nhẹ so với bản phát hành int8 (`lanes/DE_XUAT/2611_P2_int8-vs-fp32.md`).
- Rà soát mã độc lập tìm ra 1 lỗi làm dừng chuỗi và 7 chỗ thiếu chốt an toàn; đã sửa hết trước khi chạy chính thức (danh sách bước được phép chạy qua lớp bọc, chặn kênh tập khoá ở bước gom giọng, bắt buộc kiểm trùng lặp và gom giọng trước khi dựng host, không chạy lại bước cổng chung).

## 5. Cần nhóm trưởng quyết

1. **Chọn một trong hai:** giữ `p2x_caovi` là bộ riêng, hay gộp các kênh mới vào `scrapevi`. Các kênh mới đã nằm trong whitelist và trạng thái cào chung, nên nếu ai chạy lại `v6.scrape.hosts` / `build_sets` thì chúng tự vào `scrapevi` và trùng với bộ này.
2. **Kênh công ty / trung tâm nhỏ** (dưới 10 nghìn đăng ký, đăng bản ghi hội thảo thô): tôi giữ lại và đánh dấu trong thẻ bộ; nhóm trưởng có quyền gạch.
3. **Ngưỡng vết cắt của bộ lọc** (4 vết / giờ) có nên nới cho kênh không chuyên không. Cần nghe mẫu các tệp bị loại trước khi quyết.

## 6. Bước tiếp

- Tải tiếp phần còn lại theo lô nhỏ (khoảng 30 tệp, cách nhau vài giờ): `P2_CHI_KENH=lanes/P2/cao/kenh_thieu_2811.txt RATE=1M RETRY=1 TAG=c_ bash lanes/P2/cao/tai.sh 4 5 10800`, rồi `bash lanes/P2/cao/sau_tai.sh`. Dựng lại bộ thì chuyển bộ hiện tại đi trước (bộ dựng từ chối ghi đè).
- Nghe mẫu 5 % host mới và 10 tệp bị loại vì «quá nhiều vết cắt».
- Dùng host mới cho bộ âm cứng v2 và kho phân vị tệp thật (thêm 28 nhóm tiếng Việt).
- Dựng bản sửa 02 / 03 từ host mới để đo Req 2 trên nhóm kênh mới.
