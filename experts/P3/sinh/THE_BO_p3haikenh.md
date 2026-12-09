# Thẻ bộ `p3haikenh` — tệp hai kênh có thao tác 02 (P3, 22/11/2026)

- **Ai làm / ngày:** P3 (Khôi), mã `experts/P3/sinh/sinh_hai_kenh.py` (seed 3). 300 bản ghi stereo 16 kHz.
- **Nguồn:** tệp đã sửa của `p3nen`, `p3giong`, `p3vc` (giữ nguyên nhãn, mốc, công cụ, `giu_kin`, person → cùng fold) và bản gốc thật natvi / naten làm đối chứng 01.
- **Ba kiểu (PHU_DU_LIEU mục 1.6):** `giong_het` (hai kênh y hệt, `ben = ca_hai`); `hai_micro` sửa **một** kênh (trái = tệp đã sửa, phải = bản gốc qua «micro thứ hai»: trễ 5–50 ms, lệch mức 1–6 dB, ồn riêng 25–35 dB; `ben = trai`); `hai_micro` sửa **cả hai** (phải = chính tệp đã sửa qua micro thứ hai; `ben = ca_hai`). Thông số kênh phải ở `meta.kenh_phai`.
- **Phân tầng:** mỗi (thao tác × kiểu hai kênh × ngôn ngữ) 10 tệp. Bản đầu chọn theo bộ nguồn (thiếu ô) → `_quarantine/p3haikenh_2211a`.
- **Giới hạn:** chưa có tệp hai kênh ghi thật (P2 giữ đối chứng thật); hệ thống hiện chấm một kênh — bộ này để phủ và đo khi P0 / P1 có đường hai kênh.

- **Kiểm máy (tự động, lúc tạo thẻ):** `kiem_bo --moi` → `=> DAT`; `lockbox check` → `{ "ok": true }`.

## Số tệp / số người theo ô

| nhãn | kiểu | công cụ | tham số | giữ kín | hai kênh | vi (tệp / người) | en (tệp / người) |
|---|---|---|---|---|---|---|---|
| 01 | nguyen_ban | - | - |  | giong_het/- | 15 / 8 | 15 / 14 |
| 01 | nguyen_ban | - | - |  | hai_micro/- | 15 / 8 | 15 / 15 |
| 02 | giong_cuc_bo | asetrate | 2 nc | giu kin | hai_micro/ca_hai | 0 / 0 | 1 / 1 |
| 02 | giong_cuc_bo | asetrate | 2.5 nc | giu kin | hai_micro/ca_hai | 0 / 0 | 1 / 1 |
| 02 | giong_cuc_bo | asetrate | 3 nc | giu kin | hai_micro/trai | 1 / 1 | 0 / 0 |
| 02 | giong_cuc_bo | freevc24 | - |  | giong_het/ca_hai | 0 / 0 | 1 / 1 |
| 02 | giong_cuc_bo | freevc24 | - |  | hai_micro/trai | 0 / 0 | 2 / 2 |
| 02 | giong_cuc_bo | openvoice_v2 | - |  | giong_het/ca_hai | 0 / 0 | 2 / 2 |
| 02 | giong_cuc_bo | openvoice_v2 | - |  | hai_micro/ca_hai | 0 / 0 | 1 / 1 |
| 02 | giong_cuc_bo | openvoice_v2 | - |  | hai_micro/trai | 0 / 0 | 1 / 1 |
| 02 | giong_cuc_bo | pedalboard | 2 nc |  | giong_het/ca_hai | 1 / 1 | 0 / 0 |
| 02 | giong_cuc_bo | pedalboard | 2.5 nc |  | hai_micro/trai | 1 / 1 | 0 / 0 |
| 02 | giong_cuc_bo | pedalboard | 3 nc |  | hai_micro/ca_hai | 2 / 2 | 0 / 0 |
| 02 | giong_cuc_bo | pedalboard | 4 nc |  | giong_het/ca_hai | 1 / 1 | 0 / 0 |
| 02 | giong_cuc_bo | pedalboard | 4 nc |  | hai_micro/ca_hai | 1 / 1 | 0 / 0 |
| 02 | giong_cuc_bo | psola | 2 nc |  | giong_het/ca_hai | 1 / 1 | 1 / 1 |
| 02 | giong_cuc_bo | psola | 2.5 nc |  | giong_het/ca_hai | 0 / 0 | 1 / 1 |
| 02 | giong_cuc_bo | psola | 2.5 nc |  | hai_micro/ca_hai | 1 / 1 | 0 / 0 |
| 02 | giong_cuc_bo | psola | 2.5 nc |  | hai_micro/trai | 0 / 0 | 1 / 1 |
| 02 | giong_cuc_bo | psola | 3 nc |  | giong_het/ca_hai | 1 / 1 | 0 / 0 |
| 02 | giong_cuc_bo | psola | 4 nc |  | hai_micro/ca_hai | 1 / 1 | 1 / 1 |
| 02 | giong_cuc_bo | pv | 2 nc | giu kin | hai_micro/ca_hai | 1 / 1 | 0 / 0 |
| 02 | giong_cuc_bo | pv | 2.5 nc | giu kin | hai_micro/trai | 2 / 2 | 0 / 0 |
| 02 | giong_cuc_bo | pv | 4 nc | giu kin | hai_micro/trai | 1 / 1 | 0 / 0 |
| 02 | giong_cuc_bo | rubberband | 2 nc |  | giong_het/ca_hai | 1 / 1 | 0 / 0 |
| 02 | giong_cuc_bo | rubberband | 2 nc |  | hai_micro/ca_hai | 0 / 0 | 1 / 1 |
| 02 | giong_cuc_bo | rubberband | 2 nc |  | hai_micro/trai | 1 / 1 | 0 / 0 |
| 02 | giong_cuc_bo | rubberband | 2.5 nc |  | hai_micro/ca_hai | 0 / 0 | 1 / 1 |
| 02 | giong_cuc_bo | rubberband | 3 nc |  | hai_micro/trai | 0 / 0 | 1 / 1 |
| 02 | giong_cuc_bo | rubberband | 4 nc |  | giong_het/ca_hai | 0 / 0 | 2 / 2 |
| 02 | giong_cuc_bo | rubberband | 4 nc |  | hai_micro/trai | 0 / 0 | 1 / 1 |
| 02 | giong_cuc_bo | signalsmith | 2 nc |  | giong_het/ca_hai | 0 / 0 | 1 / 1 |
| 02 | giong_cuc_bo | signalsmith | 2 nc |  | hai_micro/ca_hai | 0 / 0 | 1 / 1 |
| 02 | giong_cuc_bo | signalsmith | 2 nc |  | hai_micro/trai | 0 / 0 | 3 / 3 |
| 02 | giong_cuc_bo | signalsmith | 2.5 nc |  | giong_het/ca_hai | 1 / 1 | 0 / 0 |
| 02 | giong_cuc_bo | signalsmith | 2.5 nc |  | hai_micro/trai | 2 / 2 | 0 / 0 |
| 02 | giong_cuc_bo | signalsmith | 3 nc |  | giong_het/ca_hai | 3 / 3 | 0 / 0 |
| 02 | giong_cuc_bo | signalsmith | 3 nc |  | hai_micro/ca_hai | 1 / 1 | 0 / 0 |
| 02 | giong_cuc_bo | signalsmith | 4 nc |  | hai_micro/ca_hai | 1 / 1 | 2 / 2 |
| 02 | giong_cuc_bo | world | 2 nc |  | hai_micro/ca_hai | 1 / 1 | 0 / 0 |
| 02 | giong_cuc_bo | world | 2 nc |  | hai_micro/trai | 1 / 1 | 0 / 0 |
| 02 | giong_cuc_bo | world | 2.5 nc |  | giong_het/ca_hai | 1 / 1 | 2 / 2 |
| 02 | giong_cuc_bo | world | 2.5 nc |  | hai_micro/ca_hai | 1 / 1 | 0 / 0 |
| 02 | giong_cuc_bo | world | 2.5 nc |  | hai_micro/trai | 0 / 0 | 1 / 1 |
| 02 | giong_cuc_bo | world | 3 nc |  | hai_micro/trai | 1 / 1 | 0 / 0 |
| 02 | giong_cuc_bo | world | 4 nc |  | hai_micro/ca_hai | 0 / 0 | 1 / 1 |
| 02 | giong_toan_cuc | asetrate | 2.5 nc | giu kin | giong_het/ca_hai | 1 / 1 | 1 / 1 |
| 02 | giong_toan_cuc | asetrate | 4 nc | giu kin | giong_het/ca_hai | 1 / 1 | 0 / 0 |
| 02 | giong_toan_cuc | freevc24 | - |  | giong_het/ca_hai | 0 / 0 | 2 / 2 |
| 02 | giong_toan_cuc | openvoice_v2 | - |  | giong_het/ca_hai | 0 / 0 | 1 / 1 |
| 02 | giong_toan_cuc | openvoice_v2 | - |  | hai_micro/ca_hai | 0 / 0 | 3 / 3 |
| 02 | giong_toan_cuc | openvoice_v2 | - |  | hai_micro/trai | 0 / 0 | 1 / 1 |
| 02 | giong_toan_cuc | pedalboard | 2 nc |  | giong_het/ca_hai | 0 / 0 | 1 / 1 |
| 02 | giong_toan_cuc | pedalboard | 2 nc |  | hai_micro/ca_hai | 2 / 2 | 1 / 1 |
| 02 | giong_toan_cuc | pedalboard | 2.5 nc |  | giong_het/ca_hai | 2 / 2 | 0 / 0 |
| 02 | giong_toan_cuc | pedalboard | 2.5 nc |  | hai_micro/trai | 1 / 1 | 0 / 0 |
| 02 | giong_toan_cuc | pedalboard | 3 nc |  | hai_micro/ca_hai | 1 / 1 | 0 / 0 |
| 02 | giong_toan_cuc | pedalboard | 3 nc |  | hai_micro/trai | 2 / 2 | 0 / 0 |
| 02 | giong_toan_cuc | pedalboard | 4 nc |  | giong_het/ca_hai | 1 / 1 | 0 / 0 |
| 02 | giong_toan_cuc | pedalboard | 4 nc |  | hai_micro/ca_hai | 1 / 1 | 0 / 0 |
| 02 | giong_toan_cuc | psola | 2 nc |  | giong_het/ca_hai | 2 / 2 | 1 / 1 |
| 02 | giong_toan_cuc | psola | 2 nc |  | hai_micro/trai | 0 / 0 | 1 / 1 |
| 02 | giong_toan_cuc | psola | 2.5 nc |  | hai_micro/ca_hai | 1 / 1 | 0 / 0 |
| 02 | giong_toan_cuc | psola | 2.5 nc |  | hai_micro/trai | 0 / 0 | 1 / 1 |
| 02 | giong_toan_cuc | psola | 4 nc |  | hai_micro/ca_hai | 0 / 0 | 2 / 2 |
| 02 | giong_toan_cuc | psola | 4 nc |  | hai_micro/trai | 0 / 0 | 1 / 1 |
| 02 | giong_toan_cuc | pv | 3 nc | giu kin | giong_het/ca_hai | 0 / 0 | 1 / 1 |
| 02 | giong_toan_cuc | pv | 3 nc | giu kin | hai_micro/trai | 0 / 0 | 1 / 1 |
| 02 | giong_toan_cuc | pv | 4 nc | giu kin | hai_micro/ca_hai | 1 / 1 | 0 / 0 |
| 02 | giong_toan_cuc | rubberband | 2 nc |  | giong_het/ca_hai | 1 / 1 | 0 / 0 |
| 02 | giong_toan_cuc | rubberband | 2 nc |  | hai_micro/trai | 2 / 1 | 0 / 0 |
| 02 | giong_toan_cuc | rubberband | 3 nc |  | hai_micro/ca_hai | 1 / 1 | 1 / 1 |
| 02 | giong_toan_cuc | rubberband | 3 nc |  | hai_micro/trai | 1 / 1 | 0 / 0 |
| 02 | giong_toan_cuc | rubberband | 4 nc |  | hai_micro/ca_hai | 1 / 1 | 0 / 0 |
| 02 | giong_toan_cuc | signalsmith | 2 nc |  | giong_het/ca_hai | 1 / 1 | 0 / 0 |
| 02 | giong_toan_cuc | signalsmith | 2 nc |  | hai_micro/ca_hai | 0 / 0 | 2 / 2 |
| 02 | giong_toan_cuc | signalsmith | 2 nc |  | hai_micro/trai | 1 / 1 | 0 / 0 |
| 02 | giong_toan_cuc | signalsmith | 2.5 nc |  | giong_het/ca_hai | 0 / 0 | 1 / 1 |
| 02 | giong_toan_cuc | signalsmith | 2.5 nc |  | hai_micro/trai | 0 / 0 | 1 / 1 |
| 02 | giong_toan_cuc | signalsmith | 3 nc |  | giong_het/ca_hai | 0 / 0 | 1 / 1 |
| 02 | giong_toan_cuc | signalsmith | 3 nc |  | hai_micro/ca_hai | 1 / 1 | 0 / 0 |
| 02 | giong_toan_cuc | signalsmith | 3 nc |  | hai_micro/trai | 1 / 1 | 0 / 0 |
| 02 | giong_toan_cuc | signalsmith | 4 nc |  | giong_het/ca_hai | 0 / 0 | 1 / 1 |
| 02 | giong_toan_cuc | signalsmith | 4 nc |  | hai_micro/ca_hai | 1 / 1 | 0 / 0 |
| 02 | giong_toan_cuc | signalsmith | 4 nc |  | hai_micro/trai | 0 / 0 | 3 / 3 |
| 02 | giong_toan_cuc | world | 2 nc |  | hai_micro/ca_hai | 0 / 0 | 1 / 1 |
| 02 | giong_toan_cuc | world | 2 nc |  | hai_micro/trai | 1 / 1 | 0 / 0 |
| 02 | giong_toan_cuc | world | 2.5 nc |  | giong_het/ca_hai | 1 / 1 | 0 / 0 |
| 02 | giong_toan_cuc | world | 3 nc |  | hai_micro/trai | 1 / 1 | 0 / 0 |
| 02 | giong_toan_cuc | world | 4 nc |  | hai_micro/trai | 0 / 0 | 1 / 1 |
| 02 | khu_vang | wpe | - |  | giong_het/ca_hai | 0 / 0 | 1 / 1 |
| 02 | khu_vang | wpe | - |  | hai_micro/ca_hai | 0 / 0 | 1 / 1 |
| 02 | khu_vang | wpe | - |  | hai_micro/trai | 2 / 2 | 0 / 0 |
| 02 | nen_cuc_bo | afftdn | - |  | giong_het/ca_hai | 0 / 0 | 3 / 3 |
| 02 | nen_cuc_bo | afftdn | - |  | hai_micro/ca_hai | 1 / 1 | 0 / 0 |
| 02 | nen_cuc_bo | afftdn | - |  | hai_micro/trai | 1 / 1 | 1 / 1 |
| 02 | nen_cuc_bo | afwtdn | - | giu kin | giong_het/ca_hai | 1 / 1 | 0 / 0 |
| 02 | nen_cuc_bo | afwtdn | - | giu kin | hai_micro/trai | 1 / 1 | 0 / 0 |
| 02 | nen_cuc_bo | anlmdn | - | giu kin | hai_micro/ca_hai | 1 / 1 | 0 / 0 |
| 02 | nen_cuc_bo | noisereduce | - |  | giong_het/ca_hai | 1 / 1 | 2 / 2 |
| 02 | nen_cuc_bo | noisereduce | - |  | hai_micro/ca_hai | 2 / 2 | 3 / 3 |
| 02 | nen_cuc_bo | noisereduce | - |  | hai_micro/trai | 2 / 2 | 3 / 3 |
| 02 | nen_cuc_bo | rnnoise | - |  | giong_het/ca_hai | 1 / 1 | 1 / 1 |
| 02 | nen_cuc_bo | rnnoise | - |  | hai_micro/ca_hai | 1 / 1 | 0 / 0 |
| 02 | nen_cuc_bo | rnnoise | - |  | hai_micro/trai | 4 / 4 | 1 / 1 |
| 02 | nen_cuc_bo | webrtc | 3 |  | giong_het/ca_hai | 7 / 7 | 4 / 4 |
| 02 | nen_cuc_bo | webrtc | 3 |  | hai_micro/ca_hai | 5 / 5 | 7 / 7 |
| 02 | nen_cuc_bo | webrtc | 3 |  | hai_micro/trai | 2 / 2 | 5 / 5 |
| 02 | nen_toan_cuc | afftdn | - |  | giong_het/ca_hai | 1 / 1 | 1 / 1 |
| 02 | nen_toan_cuc | afftdn | - |  | hai_micro/ca_hai | 3 / 3 | 2 / 2 |
| 02 | nen_toan_cuc | afftdn | - |  | hai_micro/trai | 3 / 3 | 1 / 1 |
| 02 | nen_toan_cuc | afwtdn | - | giu kin | giong_het/ca_hai | 1 / 1 | 1 / 1 |
| 02 | nen_toan_cuc | afwtdn | - | giu kin | hai_micro/ca_hai | 0 / 0 | 1 / 1 |
| 02 | nen_toan_cuc | anlmdn | - | giu kin | giong_het/ca_hai | 1 / 1 | 0 / 0 |
| 02 | nen_toan_cuc | anlmdn | - | giu kin | hai_micro/ca_hai | 0 / 0 | 1 / 1 |
| 02 | nen_toan_cuc | noisereduce | - |  | giong_het/ca_hai | 3 / 3 | 3 / 3 |
| 02 | nen_toan_cuc | noisereduce | - |  | hai_micro/ca_hai | 2 / 2 | 2 / 2 |
| 02 | nen_toan_cuc | noisereduce | - |  | hai_micro/trai | 3 / 3 | 5 / 5 |
| 02 | nen_toan_cuc | rnnoise | - |  | giong_het/ca_hai | 2 / 2 | 0 / 0 |
| 02 | nen_toan_cuc | rnnoise | - |  | hai_micro/ca_hai | 2 / 2 | 0 / 0 |
| 02 | nen_toan_cuc | rnnoise | - |  | hai_micro/trai | 1 / 1 | 2 / 2 |
| 02 | nen_toan_cuc | webrtc | 3 |  | giong_het/ca_hai | 2 / 2 | 4 / 4 |
| 02 | nen_toan_cuc | webrtc | 3 |  | hai_micro/ca_hai | 3 / 3 | 3 / 3 |
| 02 | nen_toan_cuc | webrtc | 3 |  | hai_micro/trai | 1 / 1 | 2 / 2 |
