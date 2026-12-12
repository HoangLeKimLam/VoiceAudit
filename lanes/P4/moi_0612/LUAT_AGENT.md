# Luật chung cho agent P4 — đợt 06/12 tối (Long treo máy 4 tiếng, giao toàn quyền chạy)

Bạn là một agent của lane P4 (VoiceAudit: phát hiện GHÉP / XOÁ lời thật). Đọc hết tệp này, rồi `lanes/P4/HUONG_FABLE_0612.md` (bối cảnh + ý tưởng), rồi mới làm luồng việc được giao. Viết báo cáo bằng tiếng Việt có dấu, câu ngắn, số cụ thể.

## 1. Chỗ làm việc
- Kho: `/data/work/longvnm/local/VoiceAudit_longvnm` (KHÔNG làm trên NAS / GuestShare). Python: `.venv/bin/python -X utf8 -B -W ignore`.
- Nền hiện hành = **DU** (int8 đủ tệp), nằm trong CÂY GƯƠNG `/data/work/longvnm/local/VA_i8du`. Job chấm thước cuối phải chạy TRONG cây qua `. experts/P4/n1205/i8du/mt.sh <tên_job> || exit 1` (đặt `$PY $O $C`, hàm `gt`; cấm ghi ra ngoài cây từ python — muốn đưa kết quả về kho gốc thì `cp` bằng bash ở cuối job). Mã mới viết ở kho gốc rồi chép vào cây bằng `sed "s#$G#$PWD#g"` như các job mẫu.
- Job mẫu PHẢI đọc trước khi viết job: `experts/P4/dem/hang/xong/9c_lc_10_du_dung.job`, `9c_lc_11_du_a1r_vft4v.job`, `9c_lc_12_du_bao.job`, `91_lc_30_trich_mu.job`; mã mẫu: `experts/P4/n1205/luoi_codec/{luoi.py,luoi_gpu.py,cuc_bo.py,luoi_du.py,luoi_tt_du.py,luoi_nhanh.py}`; báo cáo mẫu: `experts/P4/dem/N1205_LUOI_DU.md`, `N1205_LUOI_CUC_BO_BOGHEP.md`, `N1205_GIAI_PHAU_7A.md`.
- Mã mới của bạn: CHỈ trong `experts/P4/n1206/<luồng>/`. Không sửa tệp có sẵn (cần đổi thì chép sang thư mục của bạn). Tên OOF / bound mới phải mang hậu tố riêng của luồng (ghi ở phần giao việc) để không đè nhau.
- Báo cáo: `experts/P4/dem/N1206_<LUỒNG>.md`. Cổng đặt trước: `lanes/P4/moi_0612/BAO_<LUỒNG>.md`.

## 2. Chạy job — CHỈ qua runner
- Runner đang sống: `experts/P4/dem/hang_doi_0512f.sh`. Xếp job = tạo tệp `experts/P4/dem/hang/cho/<tên>.job` (bash). Ba dòng đầu:
  `# ETA: <phút>` · `# GPU: <MiB VRAM cần, 0 = job CPU>` · `# DEP: <lệnh bash, rc 0 thì mới phát; bỏ trống / true nếu không phụ thuộc>`.
- Runner tự ghim mọi job vào nhân 20–24, 1 luồng BLAS; tối đa 6 job; job GPU được đặt lên cuda còn đủ VRAM (biến `CUDA_VISIBLE_DEVICES` đã đặt sẵn, trong python dùng `cuda:0`). Máy đang rất tải (load > 100) và VRAM trống ít (cuda0 ~2,5 GB, cuda1 ~5 GB) ⇒ khai VRAM sát thực, batch nhỏ, fp16 nếu được.
- Job KHÔNG tự đặt `taskset` ra ngoài 20–24. Không sửa tệp `.sh` / `.job` đang chạy. Dừng job: chỉ `kill` đúng pid của job mình.
- Nhật ký: `experts/P4/dem/hang/hang_doi_u.log` (`PHAT <tên>`, `HET <tên> rc=<n>`); log job `hang/log/<tên>.log`; xong → `hang/xong/`, lỗi → `hang/loi/`. Chờ job: `until grep -q "HET <tên>" …/hang_doi_u.log; do sleep 10; done` (chạy nền), đừng ngồi poll.
- Lệnh thử vài giây (đọc cache, đếm, smoke 1 tệp) được chạy thẳng với `taskset -c 20-24`, 1 luồng. Mọi thứ > ~2 phút hoặc cần GPU phải là job runner.
- Tên job bắt đầu bằng `9f_<luồng>_NN_…`. Chuỗi nhiều bước thì nối bằng DEP (`test -f experts/P4/dem/hang/xong/<job trước>.job`) để job sống cả khi agent chết.

## 3. Cấm tuyệt đối
- KHÔNG mở / đọc / chép / xoá: `experts/P4/nghe_vss*`, `experts/P4/bo_nghe_vss.py`, mọi `*/_quarantine/`, `data_labels/v6/_quarantine/`, `VoiceAudit_dl/gui_nghe_vss/`, `VoiceAudit_dl/p0_mo_sau_khi_nghe/`.
- KHÔNG xoá dữ liệu / cache / OOF nào (kể cả của mình — để đó). KHÔNG `git commit` / `push`. KHÔNG viết thư cho P0, không gửi gì ra ngoài máy, không gọi API ngoài.
- KHÔNG sửa mã của P0 (`v6/…`, `fuse9.py`, `ghep_thu.py`…), không đổi nhãn / manifest, không vượt kiểm sha1.
- KHÔNG ghi `CONTEXT.md` (phiên chính ghi tập trung). Không ghi vào thư mục memory.
- KHÔNG spawn agent con.

## 4. Sạch về phương pháp
- **Cổng đặt trước:** trước khi chạy bất kỳ phép đo thước cuối nào, ghi vào `BAO_<LUỒNG>.md`: bản (luật / tham số chính xác), cổng, và «số đã thấy trước khi đặt cổng». Có số rồi KHÔNG đổi cổng, không quét tham số rồi chọn bản đẹp nhất. Độ nhạy (nếu chạy) ghi rõ «không đặt trước, không được chọn».
- Tham số phải học / chọn thì chọn LỒNG theo fold người nói (fold k dùng dữ liệu các fold khác), hoặc trên tập HỌC. Không rút luật từ việc soi tệp của bộ đo.
- Bộ ghi âm thật ngoài đời (18 bộ `p4_dieukien*`, catlang, tệp dài, sửa tay…) và `p4_xacnhan_ngoai` là tập CHỈ CHẤM: không học, không chọn tham số trên đó, không tự chạy trên đó trừ khi phần giao việc nói rõ.
- Thước: «thước cuối» (`tc.py --thuoc cuoi`), giải mã chính thức A2X + A1R (A1R học lại trên bound mới, xem `luoi_du.py a1r` + job `9c_lc_11_*`), TB 3 nền `vft4v / vft4vs1 / vft4vs2`, vi = natvi (b) không VSS, en = naten. Báo đủ: 7a, 7b, 10g, 10x, 11g, tệp thật bị báo (vg, v03) cho vi và en, theo từng nền + TB, cạnh số nền DU và MULCQG_DU.
- Số nền để so (đo rồi, `dem/N1205_LUOI_DU.md`, `dem/N1205_SO_CHI_TIEU_DU.md`): W6B2M3_DU + A1R: vi 7a 0,8238 / 7b 0,4739 / 10g 0,7311 / 10x 0,3453 / 11g 0,8255; en 7a 0,8714 / 7b 0,6773 / 10g 0,8332 / 10x 0,6124. MULCQG_DU: 7b vi 0,534, 10x vi +0,109, 7a vi −0,0009, 10g vi −0,0019.
- Sàn nhiễu của thước cột xoá ±0,03–0,07 (vi); lãi nhỏ hơn 0,01 coi như chưa có.
- Báo trung thực: trượt thì ghi trượt, kèm số. Không ngoại suy thay cho đo.

## 5. Trả kết quả
Tin nhắn cuối cùng của bạn (thứ duy nhất phiên chính đọc) phải gồm: (1) QUA / TRƯỢT từng cổng kèm số; (2) bảng số thước cuối nếu có; (3) đường dẫn mã, báo cáo, tên job, tên OOF / bound / cache mới; (4) luật chính xác của bản (để phiên chính gộp các luồng); (5) việc dang dở + job còn trong hàng; (6) một đoạn sẵn để chép vào CONTEXT.md. Hết giờ (mốc ghi ở phần giao việc) mà chưa xong thì trả cái đang có, nói rõ còn job nào chạy.
