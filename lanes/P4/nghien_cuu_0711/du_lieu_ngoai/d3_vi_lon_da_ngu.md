# D3 — Kho lớn đa ngôn ngữ có tiếng Việt (tra 08/11/2026)

Mẫu đã tải (≤ 40 MB, chỉ đọc phần đầu shard): `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/dl_ngoai/d3_vi_lon_da_ngu/`.
Tần số lấy mẫu "đã kiểm" nghĩa là đã chạy ffprobe trên mẫu tải về.

| Bộ | Giấy phép (nguyên văn) | Hợp CS | Kiểu lời (vi) | vi (giờ) | SR | Dùng cho |
|---|---|---|---|---|---|---|
| **YODAS2** `espnet/yodas2` vi000/vi100/vi101 | `cc-by-3.0`; "only consisted of videos with CC licenses" | co (phải lọc) | YouTube CC-BY tự phát lẫn tạp: vlog, tin, đọc truyện, game, quảng cáo, **có tôn giáo, giọng TTS, trường học** | vi000 465 shard ≈ 687 GB; vi100+vi101 ≥ 970 shard (≈ nghìn giờ, ước) | **24 kHz đã kiểm**; năng lượng 8–12 kHz thật (−24/−30 dB) | ca_hai (học âm cứng + chấm vu oan) |
| **YODAS** `espnet/yodas` vi000/vi100/vi101 | `cc-by-3.0` | co (phải lọc) | như trên, cắt theo phụ đề 3–10 s | vi000 80 shard ≈ 9 h/shard ≈ 720 h; vi100 ≈ 10 h/shard | 16 kHz đã kiểm | hoc_am (đoạn ngắn, không giữ ranh giới biên tập) |
| **VoxLingua107** vi | "distributed under the Creative Commons Attribution 4.0 International License"; "The copyright remains with the original owners of the video" | chua_ro | YouTube tìm theo từ khoá, đoạn 2–20 s, đa số tự phát; không kiểm kênh | 64 h (6.1 GB) | 16 kHz đã kiểm | hoc_am (dự phòng) |
| **FLEURS** `google/fleurs` vi_vn | `cc-by-4.0` | co | đọc (câu Wikipedia) | 13.3 h (4 212 câu) | 16 kHz đã kiểm | cham (đối chứng giọng đọc) |
| GigaSpeech2 `speechcolab/gigaspeech2` vi | thẻ ghi `apache-2.0` nhưng Terms of Access: "use the Database only for non-commercial research and educational purposes" | khong | YouTube đa miền (podcast, tin, talk) | ~6 000 h refine | 16 kHz (thẻ, chưa kiểm) | khong_dung (tham khảo) |
| MSR-86K vi | CC BY-NC-ND 4.0 | khong | YouTube | 5 957 h | chưa kiểm | khong_dung |
| VietSpeech `NhutP/VietSpeech` | `apache-2.0` (gated auto) | chua_ro (Apache ngoài danh sách CC) | "social resources", nhiều giọng | ~1 100 h | 16 kHz (thẻ, chưa kiểm) | khong_dung tới khi nhóm chốt Apache |
| Bud500 `linhtran92/viet_bud500` | metadata `cc-by-nc-sa-4.0`; README/LICENSE lại là Apache 2.0 — mâu thuẫn | khong | podcast, du lịch, sách, ẩm thực | ~500 h | 16 kHz (thẻ) | khong_dung |
| viVoice `capleaf/viVoice` | "licensed under CC-BY-NC-SA-4.0", research only | khong | YouTube TTS | ~1 000 h | chưa kiểm | khong_dung |
| PhoAudiobook `thivux/phoaudiobook` | không có license; gated: "research or educational purposes only", "not distribute" | khong | sách nói (đọc) | 1 494 h | chưa kiểm | khong_dung |
| Emilia / Emilia-YODAS `amphion/Emilia-Dataset` | Emilia "CC BY-NC 4.0"; Emilia-YODAS `cc-by-4.0` | khong (không có vi) | — | 0 h vi (zh/en/ja/fr/de/ko) | — | khong_dung |
| People's Speech `MLCommons/peoples_speech` | cc-by / cc-by-sa (2.0–4.0) | co (nhưng en) | archive.org, phần lớn chương trình phát thanh đã biên tập — không bảo đảm "chưa sửa" | 0 h vi | chưa kiểm | khong_dung |
| MMS-lab / bible | tôn giáo | khong | đọc Kinh Thánh | — | — | khong_dung |
| viet-youtube-asr-corpus-v2 (nguyenvulebinh) | API trả 401, không tìm thấy công khai | chua_ro | — | — | — | khong_dung |

## Ghi chú quan trọng
- YODAS vi000 shard 0: 291 video, thấy ngay "kênh Lời Sự Sống Đạo" (tôn giáo), quảng cáo tài xỉu, "Azota, thi trực tuyến" (trường học), một video tiếng Anh. **Bắt buộc lọc**: theo từ khoá tiêu đề/transcript (đạo, Chúa, kinh, Phật, trường, lớp…), bộ phát hiện TTS/giọng máy, LID vi.
- YouTube vlog tự nó đã cắt ghép (jump cut). Đó chính là miền đang bị vu oan (talk show đã biên tập), nhưng nhãn "thật" ở đây là "thật đã biên tập", không phải "nguyên bản". Ghi rõ khi trộn vào âm cứng.
- YODAS2 giữ nguyên video dài, 24 kHz, kèm mốc thời gian phụ đề, nên dùng được để chấm vu oan theo cấp tệp.
- Cách tải không cần đăng nhập: `curl -L https://huggingface.co/datasets/espnet/yodas2/resolve/main/data/vi000/audio/00000000.tar.gz` (≈ 1.4 GB/shard; phụ đề ở `data/vi000/text/`, thời lượng ở `data/vi000/duration/`). Để lấy mẫu nhỏ, đọc `-r 0-30000000 | tar xz`.
- Không có dữ liệu "sửa thật" trong góc này.
