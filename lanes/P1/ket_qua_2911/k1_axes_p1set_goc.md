# Test K1 theo Constraint (tep that, dap an tinh lai luc chay tu bang Constraint + so do doc lap)

Tep goc: 24 (0 vi, 0 en); tep goc bi K1 chan (bo ca cua no): 0 []
Che do K1: thuong (khong k1x)
Canh bao thua huong tu tep goc: ['0,3 s đầu và cuối không được soi']

| Ca | Dap an (quyet dinh / ly do / canh bao phai co) | Dung | Loi thuong gap |
|---|---|---|---|
| dinhdang.wav | accept · - · - | 24/24 |  |
| dinhdang.flac | accept · - · - | 24/24 |  |
| dinhdang.mp3 | accept · - · - | 24/24 |  |
| dinhdang.m4a | accept · - · - | 24/24 |  |
| dinhdang.ogg | accept · - · - | 22/24 | canh bao thua ['có đoạn mất tín hiệu'] |
| dinhdang.opus | accept · - · - | 24/24 |  |
| dinhdang.aac | accept · - · - | 24/24 |  |
| dinhdang.amr_wb | accept · - · - | 24/24 |  |
| dinhdang.m4a_alac | accept · - · - | 24/24 |  |
| dinhdang.WAV_hoa | accept · - · - | 24/24 |  |
| dinhdang.amr_nb_8k | 04 · tần số quá thấp · nén mạnh | 24/24 |  |
| dinhdang.wma_ngoai_danh_sach | 04 · không đọc được tệp · - | 24/24 |  |
| dinhdang.hong_noi_dung | 04 · không đọc được tệp · - | 24/24 |  |
| dinhdang.rong_0_byte | 04 · không đọc được tệp · - | 24/24 |  |
| bitrate.mp3_16k | 04 · băng hẹp · nén mạnh | 24/24 |  |
| bitrate.mp3_24k | 04 · băng hẹp · - | 24/24 |  |
| bitrate.mp3_32k | accept · - · - | 24/24 |  |
| bitrate.mp3_64k | accept · - · - | 24/24 |  |
| bitrate.aac_16k | 04 · băng hẹp · nén mạnh | 24/24 |  |
| bitrate.opus_16k | accept · - · nén mạnh | 24/24 |  |
| bitrate.aac_32k | accept · - · - | 23/24 | canh bao moi khong co o tep goc ['nhiều người nói'] |
| bitrate.opus_32k | accept · - · - | 24/24 |  |
| tanso.16000 | accept · - · - | 24/24 |  |
| tanso.22050 | accept · - · - | 24/24 |  |
| tanso.32000 | accept · - · - | 24/24 |  |
| tanso.44100 | accept · - · - | 24/24 |  |
| tanso.48000 | accept · - · - | 24/24 |  |
| tanso.96000 | accept · - · - | 24/24 |  |
| tanso.11025 | 04 · tần số quá thấp · - | 24/24 |  |
| tanso.8000 | 04 · tần số quá thấp · - | 24/24 |  |
| dosau.16bit | accept · - · - | 24/24 |  |
| dosau.24bit | accept · - · - | 24/24 |  |
| dosau.32bit | accept · - · - | 24/24 |  |
| dosau.float32 | accept · - · - | 24/24 |  |
| dosau.float64 | accept · - · - | 24/24 |  |
| dosau.flac24 | accept · - · - | 24/24 |  |
| dosau.8bit | 04 · độ sâu bit dưới 16 · - | 24/24 |  |
| dosau.alaw | 04 · độ sâu bit dưới 16 · - | 24/24 |  |
| dosau.mulaw | 04 · độ sâu bit dưới 16 · - | 24/24 |  |
| kenh.stereo_giong_nhau | accept · - · - | 24/24 |  |
| kenh.stereo_hai_mic_cung_canh | accept · - · - | 24/24 |  |
| kenh.stereo_mot_kenh_im | accept · - · - | 24/24 |  |
| kenh.stereo_hai_nguon_rieng | 04 · hai kênh là hai nguồn riêng — gửi bản một kênh · - | 24/24 |  |
| kenh.3_kenh | 04 · quá 2 kênh · - | 24/24 |  |
| kenh.4_kenh | 04 · quá 2 kênh · - | 24/24 |  |
| kenh.6_kenh | 04 · quá 2 kênh · - | 24/24 |  |
| tinhieu.bangtan_5k | 04 · băng hẹp · - | 24/24 |  |
| tinhieu.bangtan_7k | accept · - · - | 24/24 |  |
| tinhieu.quanho_-45dBFS | 04 · quá nhỏ · - | 24/24 |  |
| tinhieu.amluong_-30dBFS | accept · - · - | 24/24 |  |
| tinhieu.catdinh_0.5pct | accept · - · - | 24/24 |  |
| tinhieu.catdinh_3pct | accept · - · cắt đỉnh | 22/24 | canh bao moi khong co o tep goc ['nhiều người nói'] |
| tinhieu.catdinh_8pct | 04 · cắt đỉnh nặng · - | 24/24 |  |
| tinhieu.catdinh_3pct_44k | accept · - · cắt đỉnh | 23/24 | canh bao moi khong co o tep goc ['nhiều người nói'] |
| tinhieu.matTH_0.05s | accept · - · - | 24/24 |  |
| tinhieu.matTH_0.3s | accept · - · có đoạn mất tín hiệu | 24/24 |  |
| tinhieu.matTH_0.3s_mp3 | accept · - · có đoạn mất tín hiệu | 21/24 | moc mat tin hieu [(5.16, 5.4)] (mong doi 5.11–5.41 ± 0.04) |
| tinhieu.tiengnoi_15pct | 04 · quá ít tiếng nói · - | 24/24 |  |
| tinhieu.tiengnoi_50pct | accept · - · - | 22/24 | canh bao moi khong co o tep goc ['nhiều người nói'] |
| nguoi.2_nguoi | accept · - · nhiều người nói | 11/24 | thieu canh bao ['nhiều người nói'] |
| nguoi.6_nguoi [KNOWN_FAIL] | 04 · quá 4 người nói · - | 12/24 | quyet dinh canh_bao (mong doi 04) |
| loai.chi_tieng_on | 04 · quá ít tiếng nói / không phải ghi âm lời nói · - | 23/24 | quyet dinh nhan (mong doi 04) |
| loai.am_thuan | 04 · quá ít tiếng nói / không phải ghi âm lời nói · - | 24/24 |  |
| dosau.flac8 | 04 · độ sâu bit dưới 16 · - | 24/24 |  |
| bitrate.opus_20k | accept · - · nén mạnh | 23/24 | canh bao moi khong co o tep goc ['kiểu nói ngoài phạm vi'] |
| bitrate.aac_adts_20k | 04 · băng hẹp · nén mạnh | 24/24 |  |
| bitrate.vorbis_20k | accept · - · nén mạnh | 23/24 | canh bao thua ['có đoạn mất tín hiệu'] |
| bitrate.opus_28k | accept · - · - | 24/24 |  |
| bitrate.aac_adts_28k | accept · - · - | 24/24 |  |
| bitrate.vorbis_28k | accept · - · - | 22/24 | canh bao thua ['có đoạn mất tín hiệu'] |
| bitrate.mp3_vbr_q9 | accept · - · - | 17/24 | canh bao thua ['có đoạn mất tín hiệu'] |
| bitrate.mp3_32k_44k | accept · - · - | 24/24 |  |
| bitrate.aac_24k_48k | accept · - · - | 24/24 |  |
| tanso.opus_tu_8k | 04 · băng hẹp · - | 24/24 |  |
| tanso.192000 | accept · - · - | 24/24 |  |
| kenh.rho_0.25 | 04 · hai kênh là hai nguồn riêng — gửi bản một kênh · - | 24/24 |  |
| kenh.rho_0.35 | accept · - · - | 24/24 |  |
| kenh.lech_40ms | accept · - · - | 24/24 |  |
| kenh.lech_60ms | 04 · hai kênh là hai nguồn riêng — gửi bản một kênh · - | 24/24 |  |
| kenh.gan_giong_0.998 | accept · - · - | 23/24 | canh bao moi khong co o tep goc ['kiểu nói ngoài phạm vi'] |
| kenh.gan_giong_0.9995 | accept · - · - | 24/24 |  |
| kenh.kenh2_1.9s | accept · - · - | 23/24 | canh bao moi khong co o tep goc ['kiểu nói ngoài phạm vi'] |
| kenh.kenh2_2.1s | accept · - · - | 23/24 | canh bao moi khong co o tep goc ['kiểu nói ngoài phạm vi'] |
| tinhieu.g711_len_16k | 04 · băng hẹp · - | 22/24 | quyet dinh nhan (mong doi 04) |
| tinhieu.amrnb_len_16k | 04 · băng hẹp · - | 19/24 | quyet dinh nhan (mong doi 04) |
| tinhieu.g711_on_-80dBFS | 04 · băng hẹp · - | 22/24 | quyet dinh nhan (mong doi 04) |
| tinhieu.g711_on_-60dBFS | 04 · băng hẹp · - | 23/24 | quyet dinh nhan (mong doi 04) |
| tinhieu.amrnb_on_-60dBFS | 04 · băng hẹp · - | 21/24 | quyet dinh nhan (mong doi 04) |
| tinhieu.rong_on_-60dBFS | accept · - · - | 22/24 | canh bao moi khong co o tep goc ['kiểu nói ngoài phạm vi'] |
| tinhieu.bangtan_5.5k | 04 · băng hẹp · - | 24/24 |  |
| tinhieu.catdinh_nen_0pct_mp3 | accept · - · - | 24/24 |  |
| tinhieu.catdinh_nen_1.4pct_mp3 | accept · - · cắt đỉnh | 23/24 | canh bao moi khong co o tep goc ['nhiều người nói'] |
| tinhieu.catdinh_nen_3pct_mp3 | accept · - · cắt đỉnh | 23/24 | canh bao moi khong co o tep goc ['nhiều người nói'] |
| tinhieu.catdinh_nen_8pct_mp3 | 04 · cắt đỉnh nặng · - | 24/24 |  |
| tinhieu.catdinh_nen_0pct_aac | accept · - · - | 24/24 |  |
| tinhieu.catdinh_nen_1.4pct_aac | accept · - · cắt đỉnh | 23/24 | canh bao moi khong co o tep goc ['nhiều người nói'] |
| tinhieu.catdinh_nen_3pct_aac | accept · - · cắt đỉnh | 22/24 | canh bao moi khong co o tep goc ['nhiều người nói'] |
| tinhieu.catdinh_nen_8pct_aac | 04 · cắt đỉnh nặng · - | 24/24 |  |
| tinhieu.catdinh_nen_0pct_opus | accept · - · - | 24/24 |  |
| tinhieu.catdinh_nen_1.4pct_opus | accept · - · cắt đỉnh | 23/24 | canh bao moi khong co o tep goc ['nhiều người nói'] |
| tinhieu.catdinh_nen_3pct_opus | accept · - · cắt đỉnh | 23/24 | canh bao moi khong co o tep goc ['nhiều người nói'] |
| tinhieu.catdinh_nen_8pct_opus | 04 · cắt đỉnh nặng · - | 17/24 | canh bao thua ['cắt đỉnh'] |
| nguoi.noi_chong_2 | accept · - · - | 24/24 |  |
| tinhieu.muc_noi_-41.5dBFS | 04 · quá nhỏ · - | 24/24 |  |
| tinhieu.muc_noi_-38.5dBFS | accept · - · - | 23/24 | canh bao moi khong co o tep goc ['nhiều người nói'] |
| tinhieu.catdinh_0.7pct | accept · - · - | 24/24 |  |
| tinhieu.catdinh_1.4pct | accept · - · cắt đỉnh | 23/24 | canh bao moi khong co o tep goc ['nhiều người nói'] |
| tinhieu.catdinh_4.6pct | accept · - · cắt đỉnh | 22/24 | canh bao moi khong co o tep goc ['nhiều người nói'] |
| tinhieu.catdinh_5.6pct | 04 · cắt đỉnh nặng · - | 22/24 | canh bao thua ['cắt đỉnh'] |
| tinhieu.catdinh_5.6pct_48k | 04 · cắt đỉnh nặng · - | 24/24 |  |
| tinhieu.matTH_0.09s | accept · - · - | 24/24 |  |
| tinhieu.matTH_0.12s | accept · - · có đoạn mất tín hiệu | 24/24 |  |
| tinhieu.matTH_1.0s | accept · - · có đoạn mất tín hiệu | 24/24 |  |
| tinhieu.matTH_0.3s_aac32k | accept · - · có đoạn mất tín hiệu | 21/24 | moc mat tin hieu [(8.05, 8.29)] (mong doi 8.00–8.30 ± 0.04) |
| tinhieu.matTH_0.3s_opus24k [KNOWN_FAIL] | accept · - · có đoạn mất tín hiệu | 6/24 | thieu canh bao ['có đoạn mất tín hiệu'] |
| tinhieu.tiengnoi_1.4s | 04 · quá ít tiếng nói · - | 24/24 |  |
| tinhieu.tiengnoi_3.0s | accept · - · - | 24/24 |  |
| tinhieu.tiengnoi_20pct | 04 · quá ít tiếng nói · - | 20/24 | quyet dinh nhan (mong doi 04) |
| tinhieu.tiengnoi_40pct | accept · - · - | 22/24 | canh bao moi khong co o tep goc ['nhiều người nói'] |

**Tong: 2743/2856 tep dung** (96 %). Ca lech: bitrate.aac_32k, bitrate.mp3_vbr_q9, bitrate.opus_20k, bitrate.vorbis_20k, bitrate.vorbis_28k, dinhdang.ogg, kenh.gan_giong_0.998, kenh.kenh2_1.9s, kenh.kenh2_2.1s, loai.chi_tieng_on, nguoi.2_nguoi, nguoi.6_nguoi, tinhieu.amrnb_len_16k, tinhieu.amrnb_on_-60dBFS, tinhieu.catdinh_1.4pct, tinhieu.catdinh_3pct, tinhieu.catdinh_3pct_44k, tinhieu.catdinh_4.6pct, tinhieu.catdinh_5.6pct, tinhieu.catdinh_nen_1.4pct_aac, tinhieu.catdinh_nen_1.4pct_mp3, tinhieu.catdinh_nen_1.4pct_opus, tinhieu.catdinh_nen_3pct_aac, tinhieu.catdinh_nen_3pct_mp3, tinhieu.catdinh_nen_3pct_opus, tinhieu.catdinh_nen_8pct_opus, tinhieu.g711_len_16k, tinhieu.g711_on_-60dBFS, tinhieu.g711_on_-80dBFS, tinhieu.matTH_0.3s_aac32k, tinhieu.matTH_0.3s_mp3, tinhieu.matTH_0.3s_opus24k, tinhieu.muc_noi_-38.5dBFS, tinhieu.rong_on_-60dBFS, tinhieu.tiengnoi_20pct, tinhieu.tiengnoi_40pct, tinhieu.tiengnoi_50pct

Han che da biet (KNOWN_FAIL, tinh vao 'lech' o tren, khong an di): nguoi.6_nguoi: dem nguoi resemblyzer chi ra > 4 o ~55 % tep ghep 6 nguoi (12/10, spk_diag: 11/20); luat nhay hon lam doi so dem tren bien the cung noi dung / tren AMI that (.tmp_v6/results/wp2_diag/spk_diag.py eval); tinhieu.matTH_0.3s_opus24k: Opus 24k lap doan so 0 bang nhieu ~ -85 dBFS (dinh toi 1e-3) -> nguong |y| < 3e-5 chi bat ~55 %; noi nguong (RMS 10 ms < -85 dBFS) bat 100 % nhung bao sai > 0,1 s tren 2,3 % tep nen khong co mat tin hieu (0,2 % voi nguong hien tai) - .tmp_v6/results/wp2_diag/diag3.py; giu nguong. He qua phu: khi doan do KHONG bi bat, cua so dem nguoi chua no khong bi bo (nhieu Opus khong phai so 0) -> nhung lech -> 'nhieu nguoi noi' gia (tep goc vi 0009, 12/10)

## Phu dong Constraint (dong nao kiem o dau)

| Dong Constraint | Kiem o dau |
|---|---|
| Số tệp: đúng 1 | unit test vaudit.k1 (thu muc / danh sach 2 tep / chuoi rong / tep khong ton tai -> tu_choi); khong co 'tep' de dung ca; ma thoat 2 cua CLI san pham thuoc WP3 |
| Dung lượng ≤ 250 MB | tep that o day (dungluong.vuot_nguong: ha MAX_BYTES = kich thuoc - 1 luc chay) + unit test test_size_limit_before_decode (MB theo SI = 250 000 000 byte; dung bang nguong -> nhan) |
| Định dạng / mã hoá | tep that o day (dinhdang.*: 8 duoi, ALAC trong .m4a, duoi viet hoa, .wma, noi dung hong, 0 byte) + robust_inputs (cut cut, MP3 mang duoi .wav); DRM: KHONG kiem - khong co tep DRM mau |
| Tốc độ bit nén < 24 kbps -> cảnh báo | tep that o day (bitrate.*: MP3 16/24/32/64 + VBR + 44,1 kHz, AAC m4a 16/32 + 48 kHz, AAC ADTS / Opus / Vorbis 20 & 28 kbps; toc do KHAI doc bang ffprobe; xem diem lech bang tan o tren) |
| Tần số lấy mẫu ≥ 16 kHz | tep that o day (tanso.* 8 k-192 kHz; tanso.opus_tu_8k: Opus luon khai 48 kHz -> chi dong bang tan bat duoc) |
| Độ sâu bit ≥ 16 | tep that o day (dosau.*: PCM 8 bit / A-law / mu-law, FLAC 8 bit theo bits_per_raw_sample, 16-32 bit, float) |
| Số kênh / hai kênh | tep that o day (kenh.*: 3/4/6 kenh; hai kenh giong / gan giong 0,998-0,9995 / hai mic / lech 40-60 ms / tuong quan 0,25-0,35 / mot kenh im / kenh phai 1,9 & 2,1 s tieng noi / hai nguon) + unit test test_two_channel_correlation_rule; 0 kenh: khong tao duoc tep |
| Độ dài 3 giây – 10 phút | tep that o day (dodai.*: 2,5 / 2,9 / 3,0 / 3,0 MP3 / 3,2 s; 120-615 s gom 599,5 / 600,5 s chi khi --long) |
| Dải tần thực ≥ 6 kHz | tep that o day (tinhieu.bangtan_* 5 / 5,5 / 7 kHz, G.711 va AMR-NB nang len 16 kHz - co / khong san on trang -80 / -60 dBFS, doi chung bang rong + on -60 dBFS, bitrate.*, tanso.opus_tu_8k); han che: bang rong + on trang phang rat to (-40 dBFS) co the bi goi bang hep |
| Âm lượng tiếng nói ≥ −40 dBFS | tep that o day (tinhieu.quanho / amluong / muc_noi -41,5 & -38,5 dBFS theo muc tieng noi do doc lap) |
| Cắt đỉnh ≤ 1 % / > 5 % -> 04 | tep that o day (tinhieu.catdinh_* 0,5 / 0,7 / 1,4 / 3 / 4,6 / 5,6 / 8 %, 3 % o 44,1 kHz, 5,6 % o 48 kHz); tep NEN: tinhieu.catdinh_nen_* (MP3 128k / AAC 128k / Opus 48k x 0 / 1,4 / 3 / 8 %) - K1 chi UOC LUONG theo duoi bien do (binh nguyen vo khi giai ma; sai so ~ +-1 diem %, Opus vot dinh lon do thieu); not_impl cua tep nen ghi gioi han nay |
| Mất tín hiệu | tep that o day (tinhieu.matTH_* 0,05 / 0,09 / 0,12 / 0,3 / 1,0 s, 0,3 s trong MP3 64k / AAC 32k / Opus 24k; kiem ca moc) |
| Lượng tiếng nói ≥ 2 s và ≥ 30 % | tep that o day (tinhieu.tiengnoi_*, dodai.3.2s, loai.chi_tieng_on, loai.am_thuan) |
| Số người nói ≤ 4 | tep that o day (nguoi.*); nguoi.6_nguoi la KNOWN_FAIL |
| Loại âm thanh: lời nói ghi âm (không nhạc / podcast / phát thanh) | mot phan o day (loai.chi_tieng_on, loai.am_thuan: on / am thuan -> 04); doan THAT (python -m vaudit.events real, 28 doan archive.org CC BY / BY-SA / PD dung duoc, k1_events_real.md; 16 doan NC / ND cu 'khong_dung'): bai hat co loi 12/12 -> 04, nhac KHONG loi chi 3/6 (ambient / piano: music TB 0,29-0,60 < 0,6); sach noi 0/5, phat thanh cu 0/4, podcast 0/1 -> KHONG chan (AST nghe la loi noi; ghi trong not_impl); tieng noi hop le natvi / naten 0/40 bi 04 |
| Kiểu nói: không hát / thì thầm / la hét; người lớn | KHONG o day: chua co du lieu that thi tham / la het; ca tong hop WORLD (thi tham / hat / la het) AST van nghe la 'Speech' -> khong dung lam ca duong (events.py docstring); bai hat THAT co loi: nhom 'sing' max trung vi 0,07 (12 doan CC) / 0,10 (10 doan NC cu) < 0,5 -> phan 'hat' KHONG kich hoat; tre em chi ghi so do |
| Ngôn ngữ vi / en; Nói chồng ≤ 10 % | tep that o day KHI run --extended (che do mac dinh cua san pham; vaudit/k1x.py whisper-small LID + pyannote chong lan): must_not 'ngôn ngữ khác' / 'nói chồng' tren moi ca vi / en, ca duong nguoi.noi_chong_2; ca duong ngon ngu khac: 7 doan sach noi LibriVox PD (de / fr / es / it / ja / zh, data_labels/v6/k1axes/lang_real, python -m v6.coverage.k1_axes lang) |
| SNR ≥ 10 dB; nền ≤ 10 %; RT60 ≤ 1,0 s | vaudit.cond trong pipeline (XLS-R), KHONG o K1 -> khong kiem o day; so lieu: cond_calib.md |
| Cách ghi (một lần, một thiết bị, micro ≤ 2 m); tốc độ phát ± 5 % | khong tu kiem duoc (ghi trong not_impl) |
| Đầu và cuối tệp 0,3 s | tep that o day: canh bao '0,3 s đầu và cuối không được soi' bat buoc tren moi tep duoc nhan |
