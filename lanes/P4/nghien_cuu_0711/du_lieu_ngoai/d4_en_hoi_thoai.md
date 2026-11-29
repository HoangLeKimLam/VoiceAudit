# D4 — Tiếng Anh hội thoại / họp / podcast thật (08/11)

Góc: tệp THẬT không sửa, tiếng Anh tự nhiên (không đọc), để làm âm cứng và chấm vu oan ngoài miền.
Mẫu đã tải ở `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/dl_ngoai/d4_en_hoi_thoai/` (tải dải byte, mỗi tệp ≤ 25 MB).
"Băng" = phần năng lượng trên 4 kHz / 7 kHz đo trên mẫu (≈0 nghĩa là băng điện thoại dù container 16 kHz).

## Hợp chính sách (CC BY / CC BY-SA / CC0, ≥ 16 kHz thật)

| Bộ | Kiểu lời | Giấy phép (nguyên văn) | SR đã kiểm | Giờ | Tải | Dùng |
|---|---|---|---|---|---|---|
| ICSI Meeting Corpus | họp thật, 75 cuộc | "released under the Creative Commons Attribution 4.0 license agreement" | 16 kHz, mono (headset mix Bdb001), >4k 0,6 % | ~72 | `https://groups.inf.ed.ac.uk/ami/ICSIsignals/NXT/<id>.interaction.wav` (~97 MB/cuộc), hoặc HF `argmaxinc/icsi-meetings` (parquet 8 GB). Không đăng nhập | cả hai |
| CHiME-6 (OpenSLR 150) | tiệc tối tại nhà, 4 người, xa mic | "Attribution-ShareAlike 4.0 (CC BY-SA 4.0 International)" | 16 kHz mono (S02_U02.CH1), >4k 10,9 % | ~50 | `https://openslr.org/resources/150/CHiME6_dev.tar.gz` (11 G); train 97 G, eval 12 G. Không đăng nhập. (Bản Sheffield gốc CHiME-5 có giấy phép riêng NC — dùng bản OpenSLR) | cả hai |
| NOTSOFAR-1 (Microsoft) | họp thật trong phòng, 1 thiết bị xa | LICENSE.txt trong repo = "Attribution 4.0 International" (CC BY 4.0); thẻ HF không ghi license | 16 kHz mono (dev MTG_30860 ch0), >4k 5,0 % | chưa kiểm (họp thật dev/eval/train + ~1000 h mô phỏng) | HF `microsoft/NOTSOFAR` → `benchmark-datasets/{dev,eval,train}_set/.../sc_*/ch0.wav` (lấy sc_ = single channel). Không đăng nhập | cả hai |
| People's Speech (MLCommons) | hỗn hợp archive.org: phiên toà, chính quyền, lịch sử truyền miệng, bài nói | thẻ HF: cc-by-2.0…4.0, cc-by-sa-3.0/4.0 ("licensed for academic and commercial usage under CC-BY-SA and CC-BY 4.0") | 16 kHz flac (3 mẫu microset), >7k ≈ 0 → có thể đã lọc thông thấp ~7 kHz | 30.000+ | HF `MLCommons/peoples_speech`, config `microset` (90 MB) / `clean` / `clean_sa`. Không đăng nhập | cả hai (chấm vu oan đa miền; chú ý băng hẹp) |
| YODAS2 en (espnet) | YouTube CC: vlog, podcast, talk show, bài giảng — có biên tập | "license: cc-by-3.0"; "only consisted of videos with CC licenses" | 24 kHz PCM (3 tệp en000), >4k 2–4 % | rất lớn (en000 = 500 tar.gz ~1,4 GB) | HF `espnet/yodas2` `data/en000/audio/*.tar.gz` (000 = phụ đề tay, 100 = tự động). Không đăng nhập. **Có cả `vi000` (687 GB) và `vi100` (738 GB)** — để lane tiếng Việt xem | cả hai — gần miền "talk show đã biên tập" nhất; nhưng phải lọc kênh không chuyên theo luật YouTube → hop = chua_ro |

## Có điều kiện / chưa rõ

| Bộ | Lý do | Giấy phép | SR | Ghi chú |
|---|---|---|---|---|
| Earnings-22 (Rev) | cuộc gọi báo cáo tài chính, hỏi đáp thật | "License: CC BY-SA 4.0" (README GitHub revdotcom/speech-datasets) | container 16 kHz, nhưng 2/4 mẫu >4k = 0 % → băng điện thoại | 119 h; HF `argmaxinc/earnings22-12hours` (wav). Chỉ dùng tệp qua lọc băng thông; phần còn lại vi phạm luật 8 kHz |
| Earnings-21 (Rev) | như trên | "CC BY-SA 4.0"; thẻ HF `Revai/earnings21`: cc-by-sa-4.0 | chưa kiểm (dự đoán giống E22) | 39 h |
| DiPCo (Amazon) | tiệc tối, 4 người | "cdla-permissive-1.0" (Community Data License Agreement – Permissive 1.0) | 16 kHz mono (S02_P05 close-talk, S02_U01.CH1 xa), >4k 0,7 % | ~5 h; HF `huckiyang/DiPCo` wav hoặc Zenodo 8122551. Cho phép rộng nhưng KHÔNG nằm trong danh sách CC → nhóm quyết |
| Emilia-YODAS EN (Amphion) | YODAS đã cắt câu, lọc chất lượng | "Emilia-YODAS dataset under the CC-BY license" (Emilia gốc: CC BY-NC) | chưa kiểm — gated, token hiện tại bị từ chối ("not in the authorized list") | Cần đăng nhập + xin quyền. Là tập con đã làm sạch của YODAS2 → lấy YODAS2 trực tiếp thì không cần |
| VoxConverse (VGG Oxford) | tranh luận, tin tức, talk show YouTube, chồng lời | "Creative Commons Attribution 4.0 International License. The copyright remains with the original owners of the video." | chưa kiểm (zip gốc nay trả 401; HF `diarizers-community/voxconverse` parquet 2,3 + 5 GB) | Đúng miền lỗi nhưng nguồn là kênh chuyên nghiệp → vi phạm luật YouTube không chuyên. Chỉ tham khảo |
| PodcastFillers (Adobe) | 199 tập podcast SoundCloud | audio từng tập CC-BY-3.0 / CC-BY-SA-3.0 / CC-BY-ND-3.0; nhãn/transcript: giấy phép Adobe phi thương mại; bản Zenodo ghi `cc-nc` | 44,1 kHz mp3 theo trang (chưa kiểm) | 25 GB zip chia 4 phần; HF `ylacombe/podcast_fillers_processed` có tập CC_BY_3.0 không kèm nhãn |

## Không hợp chính sách (tham khảo)

| Bộ | Lý do |
|---|---|
| SPGISpeech (Kensho) | giấy phép riêng Kensho ("valuable commercial property…"), gated, phi thương mại |
| GigaSpeech | "use the audio files for non-commercial research" — NC |
| MSP-Podcast (UTD) | Academic License ký bởi trường; thương mại trả phí — không phải CC |
| Fisher / Switchboard (LDC) | LDC trả phí, 8 kHz điện thoại |
| CallHome (`talkbank/callhome`) | cc-by-nc-sa-4.0, 8 kHz |
| Santa Barbara Corpus (SBCSAE) | "Creative Commons Attribution-No Derivative Works 3.0" — ND |
| CANDOR | truy cập theo yêu cầu; giấy phép dữ liệu chưa xác định (bài báo CC BY-NC) |
| DailyTalk | CC-BY-SA 4.0 nhưng là diễn viên đọc kịch bản hội thoại (không phải lời tự nhiên) |
| LibriHeavy | apache-2.0 (nhãn), audio LibriVox phạm vi công cộng — nhưng là ĐỌC, không thuộc góc này. Lưu ý: người đọc LibriVox tự cắt ghép bản thu → không "sạch" làm âm thật |

## Khuyến nghị

1. Âm cứng hội thoại: ICSI (CC BY 4.0, tải từng cuộc ~97 MB, không đăng nhập) + CHiME-6 dev (CC BY-SA, 11 G) + NOTSOFAR sc_* — đều 16 kHz thật, nhiều người, chồng lời, xa mic, không bị biên tập.
2. Miền gần lỗi nhất (talk show/podcast có biên tập): YODAS2 — tiếng Anh en000 và **tiếng Việt vi000/vi100** — CC BY 3.0, 24 kHz, không đăng nhập; điều kiện: lọc kênh không chuyên (+ tôn giáo/trẻ em) trước khi dùng.
3. Chấm vu oan ngoài miền: People's Speech `clean` (đa miền archive.org) + Earnings-22 đã lọc băng > 4 kHz.
4. Dữ liệu sửa thật: góc này không tìm thấy bộ nào có nhãn sửa thật.
