# P4: brief chung «làm thay phần việc của người» (15/11/2026)

Long không có người, thời gian hay thiết bị để nghe tay, sửa tay hay tự thu, nên giao toàn bộ cho Claude. Việc nào Claude **không làm được về mặt vật lý** (nghe bằng tai, người ngoài nhóm thao tác, ghi âm bằng thiết bị thật) thì làm cách thay thế gần nhất. Mọi thẻ bộ và báo cáo phải ghi **đúng tên** cách thay thế. Không được ghi là «nghe tay», «sửa tay người ngoài» hay «tự thu».

Repo gọi tắt là KHO: `/GuestShare_NAS/WorkingSpace/Personal/longvnm/VoiceAudit_longvnm`.

Đọc trước:
- `PHU_DU_LIEU_5_LANE.md` §1.1–1.8, §2.2–2.6, §7 (P4);
- `lanes/P4/PHU_DU_LIEU_P4_1211.md` §6 (bảng ô thiếu);
- `lanes/P4/cao_1113/BRIEF_CAO.md` §1–2 (luật cứng + tài nguyên, áp nguyên văn ở đây);
- `lanes/P4/cao_1113/NGOAI_LE_GIAY_PHEP_1311.md`.

## Quyết định đã chốt (agent chính, 15/11, Long giao toàn quyền)

1. **A5 — công cụ giữ kín:** khai `meta.giu_kin = true` cho mọi tệp làm bằng «quy trình tay của Claude» (`p4_suatay_claude` và các bộ sửa tay mô phỏng mới). Các bộ này **chỉ để chấm**, không học, không chọn biến thể. Agent `sua_tay_mp` kiểm xem có bộ nào trong số đó đang lọt vào tập học không, rồi báo lại.
2. **`app_zoom`** (tiếng Anh, `data_labels/v6/p4_cao_en_dai_d5`): giữ nguyên là tập con có cờ `tam_loai = chua_nghe_cong_on`, không học, không tính vào ô. Agent `nghe_may` đo thêm và đề xuất bỏ hẳn hay nhận.
3. **Nghe tay** (§2.5 mục 6): thay bằng «nghe máy». Gồm kiểm máy (ASR + người nói + bộ lọc) + Claude xem phổ + **audio-LLM chạy cục bộ** (agent `nghe_may`). Thẻ bộ ghi «Nghe máy — không phải tai người». Thư hỏi P0 xem có nhận cách này không do Long gửi; agent `nghe_may` soạn sẵn.
4. **Không gửi gì cho P0 / bên ngoài.** Mọi thứ cần gửi thì soạn thành tệp để Long gửi.

## Luật cứng (thêm vào luật của BRIEF_CAO)

- GPU: ưu tiên cuda0, không đủ chỗ mới dùng cuda1. Chỉ chạy qua hàng đợi `experts/P4/dem/hang/cho/*.job`, đầu tệp ghi `# GPU: MiB` đo thật cộng lề; mỗi agent tối đa 1 job GPU cùng lúc. Hàng đợi đang có các job HN của agent chính, không động vào.
- **Không sửa mã cũ.** Chép sang thư mục của mình: `experts/P4/thay_nguoi/<agent>/`.
- Tệp mới: `data_labels/v6/p4_<tên>/`. Mọi bộ phải qua `kiem_bo --moi` ĐẠT và `lockbox check`.
- **Không xoá dữ liệu.** Gắn cờ thay vì xoá.
- Không commit, không sửa `CONTEXT.md`, không spawn agent con.
- Không mở / đọc:
  - `experts/P4/nghe_vss*`, `experts/P4/bo_nghe_vss.py`;
  - `*/_quarantine/`;
  - `VoiceAudit_dl/gui_nghe_vss/`, `VoiceAudit_dl/p0_mo_sau_khi_nghe/`.
- Mô hình tải về: kiểm giấy phép trước khi dùng; chỉ chạy cục bộ; **không gửi âm thanh lên API ngoài.** Dữ liệu không CC theo P0_1311 không được phát tán.
- `pgrep -f` / `pkill -f` khớp nhầm cả shell của chính mình. Dùng `ps -eo pid,args | grep "[t]ên"`.
- Báo cáo bằng tiếng Việt: `lanes/P4/thay_nguoi_1115/BAO_<agent>.md`. Báo số thật. Chỗ yếu của cách thay thế phải ghi rõ.
