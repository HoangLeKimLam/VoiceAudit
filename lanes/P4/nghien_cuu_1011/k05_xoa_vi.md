# k05_xoa_vi — Req 7b xoá tiếng Việt (dòng b): chấm lại kênh xoá (10/11 22:30)

Kết luận ngắn: lỗ 7b vi nằm ở **tầng chấm lại**, và HGB kênh xoá hiện **không có đặc trưng vật lý nào có tác dụng**. Đợt này thử thêm hai nguồn thông tin mới tại ứng viên xoá: probe **whisper-small L4 W06** (+0,094 AUC ở khớp xoá vi, #121) và **lỗ chữ V** (h09). Cả hai vào làm cột của HGB kênh xoá, không chiếm ngân sách riêng. Cột ghép giữ nguyên vft4v.

Đo trên 2 seed FT-4v (ft4v, ft4vs1), có dải đuôi FPR 0,2–2 %. Cổng đã đăng ký trước. Cùng job đo thêm trọng số trộn w và cách chia ngân sách ghép ↔ xoá. **Chưa có số** (job đang chờ trong hàng). Mọi ước lượng dưới đây là **suy đoán**.

Mã: `experts/P4/n1011/k05_xoa_vi/k05.py` (+ `du.sh`). Bảng kết quả do job ghi: `experts/P4/dem/N1011_K05_XOA_VI.md`.

## 1. Chẩn đoán (số có sẵn, đo trên t5 / fcombo / verify_v1 — chưa đo lại riêng cho vft4v)

| quan sát | số | nguồn |
|---|---|---|
| 7b vi (b) @ 0,4 % | vft4v 0,347 / vft4vs1 0,285; fcombo 0,364; đích 0,65 | FT4VS1.md |
| Bị chặn bởi recall | P ≈ 0,69–0,70, R ≈ 0,25–0,29. Giữ P thì cần **R ≥ 0,57–0,62** | h01 §0, h02 §1.1 |
| Phân rã mốc xoá vi | không được đề cử 22–31 %; đề cử nhưng chấm thấp 43–50 %; bắt 25–28 % → **69 % số mốc trượt đã được đề cử** | h01 §1.3, h02 §1.2 |
| Trần chấm lại hoàn hảo trên tập đề cử hiện có | F1 vi **0,73** (R 0,78) | h01 |
| HGB xoá không kiểm chứng vật lý | độ quan trọng: `ratio` +0,051, `T` +0,045, fuse1 +0,021; **mọi đặc trưng từ wav ≤ 0,003**; AUC dương vs âm khó trên tệp thật ≈ **0,50** | h02 §1.5 |
| Công thức trộn đặt trần | xoá = 0,5 logit(HGB) + 0,5 logit(p6). Với p6 = 0,02, HGB phải ≥ 0,992 (vi) mới vượt ngưỡng | h01 (d) |
| Tín hiệu mới | whisper-small L4 W06 khớp xoá vi: AUC 0,728 so với XLS-R 0,634 (**+0,094**, SE 0,026), âm khớp nguồn / ngừng / dB; en không lãi | #121, h05x |
| Lỗ chữ V | biết vị trí: AUC 0,95 (fade). Làm **cột riêng** (max-gộp, chia ngân sách) thì 7b −5 điểm vì nửa ngân sách bị phí; làm **cột của HGB** thì **chưa đo** | h09 §2, §5A(2)(b), §8 |

**Đọc:** thiếu **thông tin tại mối**, không phải thiếu ứng viên hay sai mục tiêu học (h02 đã đóng 7 biến thể loss). Đòn bẩy duy nhất còn mở trong khung verify là đưa vào HGB một nguồn bằng chứng độc lập với fuse1. Thước so điểm tại mối với max của 2–3 tệp thật. Vì vậy chỉ số cần nhìn là **AUC ứng viên dương vs âm trên tệp thật**; job in ra số này cho từng biến thể.

## 2. Ý tưởng, xếp hạng

| # | ý | trạng thái |
|---|---|---|
| **A** | **whv**: + logit probe whisper (chỉ vi; en = NaN) + lỗ chữ V (max ±0,1 s) làm 2 cột HGB kênh xoá | **chính, có cổng** |
| B | wh riêng / v riêng | đo cùng job để tách đóng góp (không mở chuỗi) |
| C | trọng số trộn w ∈ {0,5; 0,75; 1,0} cho base và whv | đo cùng job; chỉ báo, vì m1 (bỏ trộn trên t5) đã thua 0,399 → 0,274 |
| D | chia ngân sách kênh 03: (q ghép, q xoá) = 0,4/0,4 · 0,3/0,5 · 0,2/0,6 · 0,5/0,3 % | đo proxy cùng job. Muốn áp thì P0 phải đổi `fuse9` / `ghep_thu` (một f03 chung cho 2 cột) → nếu có lãi thì viết DE_XUAT |
| E | ASR mốc từ (VietASR Zipformer): khoảng cách ứng viên tới ranh giới token | **không làm đợt này**. RTF cả tệp 0,17 > 0,06 (h14); theo cửa sổ thì ước ≈ 0,02 nhưng chưa đo. h02 §5 cho rằng ranh giới từ / âm vị qua mối hầu như không mang tin. Cửa sổ whisper ±0,6 s đã nhìn thấy ranh giới từ. Chỉ thử nếu A qua cổng |
| F | đề cử sàn 0 / thêm ứng viên | không làm: h01 cho thấy mốc chưa được đề cử có bằng chứng ≈ 0 ở cả 8 nguồn, trần ≤ +0,02 |

## 3. Cơ chế và bằng chứng
- **whisper:** encoder huấn luyện cho ASR. Cửa sổ 1,2 s quanh mối, so 5 khung trái với 5 khung phải ở tầng 4. Nó thấy được cách đồng cấu âm cuối từ trước hướng về âm của từ đã bị xoá, và nhịp / ngữ điệu bị cắt. XLS-R L12 (cột `zd` / `zs` sẵn có) không thấy những thứ này: lặp được ở khớp ghép +0,052 (h03b) và khớp xoá +0,094 (#121). **Bằng chứng mới chỉ ở khớp biết trước**, chưa phải 7b.
- **Probe lồng nhau:** hàng học lấy OOF theo 4 fold học, hàng chấm dùng LR học trên cả 4 fold. HGB vì thế không thấy một cột rò nhãn. Âm học là chính các ứng viên xoá của tệp thật, tức đúng phân bố đặt ngưỡng. h05x dùng âm khớp nhân tạo.
- **Chữ V:** dấu công cụ fade trong lặng (h09). Mốc natvi phần lớn nằm trong lời, nên phần lợi kỳ vọng ở 7b natvi nhỏ. Làm cột HGB thì không trả giá ngân sách như C1.
- **Kiểm tái lập:** biến thể `base` phải trùng cột xoá của oof/vft4v.pkl. Job in ra max |lệch|. Thước được kiểm trong smoke: phải ra 7b vi (b) 0,347.

## 4. Khác gì các hướng đã đóng
- h02 V1–V6 (đổi mục tiêu học) và 8 tín hiệu vật lý: giữ nguyên thông tin, hoặc tín hiệu có AUC có điều kiện 0,35–0,57. Ở đây là encoder **khác loại** (ASR) đã qua probe lặp 2 lần.
- h09 C1 (V làm cột max-gộp): ở đây V là đặc trưng trong HGB, không chia ngân sách.
- **k01_whisper:** đưa whisper vào **cả hai** kênh (`cham_wh --wh lr`, `--wh-kenh 01`). k05 chỉ đổi kênh xoá, giữ cột ghép vft4v, nên **tách được phần đóng góp của xoá**. k05 cũng thêm V, w, chia ngân sách. k05 **dùng chung cache** `cache/n1011_k01_whisper/wh_<bo>.pkl` và `feat_<nen>_nat.pkl`. Job trích của k05 chờ cache k01 tối đa 2 h, sau đó chỉ trích phần còn thiếu vào `cache/n1011_k05_xoa_vi/`.

## 5. Kế hoạch — job đã xếp (`experts/P4/dem/hang/cho/`)

| job | việc | DEP | GPU | ETA |
|---|---|---|---|---|
| `00_k05_xoa_vi_smoke` | selftest; trích whisper 20 tệp vào scratch; `kiem` (tái lập thước vft4v: 7b vi (b) 0,347, en (b1) 0,368); `cong` thử 30 tệp | — | 2000 MiB | 7 phút |
| `10_k05_xoa_vi_a_ext` | vector whisper còn thiếu cho ứng viên natvi vi (nền ft4v + ft4vs1) | smoke xong, và (cache k01 `wh_nat.pkl` có **hoặc** đã chờ 2 h) | 2000 MiB | 1–15 phút |
| `10_k05_xoa_vi_b_cong` | 2 nền × 8 biến thể; 7b vi (b) @ 0,2 / 0,4 / 0,75 / 1 / 2 %; 7a; vu oan (b); en (b1); AUC ứng viên; chia ngân sách; RTF ước → `N1011_K05_XOA_VI.md`, `oof/k05_xoa_vi_{base50,whv50}_{ft4v,ft4vs1}.pkl` | ext xong | 0 (CPU, 1 process) | 60–90 phút |
| `50_k05_xoa_vi_du` | **chỉ được tạo khi cổng ĐẠT** (`k05.py` tự ghi): whisper bộ báo, cột whv cho 9 bộ (catlang B, xoakhop, suatay mô phỏng, vangtruoc, dieukien, dieukien_kenh, suatay_claude (chỉ báo), ICSI, YODAS2); ghep_thu chính thức 2 seed + bao_3_dong (b) + bao_3_dong_en; T4.5; tự ghi CONTEXT | — | 1600 MiB | 90 phút |

**Cổng** (đăng ký trước, `k05.py::dat_cong`; so whv w 0,5 với base w 0,5, cùng nền):
- tb Δ7b vi (b) @ 0,4 % ≥ +0,02, và Δ > 0 ở cả 2 nền;
- tb Δ trên dải 0,2–2 % ≥ +0,015, và ≥ 7/10 ô dương;
- vu oan (b) @ 0,4 % tăng ≤ 1 tệp mỗi nền;
- Δ7a vi ≥ −0,005;
- tb Δ7b en (b1) ≥ −0,02.

Trượt thì job tự ghi CONTEXT và dừng. Các biến thể phụ (wh, v, w, chia ngân sách) **chỉ báo**, không mở chuỗi, để tránh lệch chọn.

**GPU tổng:** ≈ 0,3 GPU-giờ (trích whisper), trong ngân sách 8 GPU-giờ.

**Smoke 22:24 XANH** (`hang/log/00_k05_xoa_vi_smoke.log`):
- selftest đạt;
- trích GPU 20 tệp: 81 vector trong 1 s;
- **thước tái lập đúng** gt_p4_vft4v_ns004: vi (b) 7a 0,698 / 7b 0,347 / vu oan 6/570; en (b1) 7a 0,853 / 7b 0,368 / vu oan 8 (đã xử lý). Khớp FT4VS1.md đến 3 chữ số. Nạp 2 s, giải mã + chấm 1 s mỗi lần, nên dải đuôi rẻ;
- `cong` thử 30 tệp chạy hết đường mã. Số ra `nan` là đúng dự kiến, vì tập thử không có tệp sửa xoá trong 30 tệp giải mã.

## 6. Ước lượng tăng điểm và rủi ro (suy đoán)
- **A:** 7b vi +0,00 … +0,03. Khả năng qua cổng (+0,02) khoảng 1/3. Căn cứ:
  - probe +0,094 AUC là ở âm khớp. Trên âm thật của dải điểm cao, h02 thấy mọi tín hiệu co lại còn 0,35–0,57;
  - HGB hiện ưu tiên vị trí / thứ hạng;
  - để R tăng gấp đôi cần nhảy AUC lớn hơn nhiều.
- **V:** +0 … +0,01 ở natvi (mốc trong lời). Có thể có lợi ở suatay mô phỏng / catlang (chỉ báo, đo ở `du`).
- **Rủi ro:**
  - whisper chỉ có ở vi, nên en có thể đổi do V;
  - probe 768 chiều với khoảng 500 dương vi mỗi fold dễ quá khớp, nên dùng C 0,05 + PCA 32 như h05x;
  - RTF ước ≈ ứng viên xoá / s × 0,117 cpu-s (job in số thật; dự kiến ≪ 0,06 vì sàn 0,02 chỉ để lại ≈ 0,7 ứng viên xoá / tệp);
  - nếu k01 cũng nhận whisper ở kênh xoá thì hai khoá trùng ở đó: so `k01 lr` với `k05 wh` để biết phần nào là của xoá.
- **Nếu A qua:** bước kế là tinh chỉnh whisper L4 (LoRA) trên cửa sổ ứng viên xoá (GPU ≈ 2–3 h) và thử E (ASR cửa sổ). Nếu trượt: kênh xoá vi trong khung verify (ứng viên fuse1 + HGB) có lẽ đã cạn với các encoder đóng băng sẵn có. Muốn đạt 0,65 thì cần mô hình phát hiện xoá học đầu-cuối, không thể chỉ chấm lại.
