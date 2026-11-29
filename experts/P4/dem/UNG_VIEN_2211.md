# Ứng viên P4 từ 22/11/2026: FBGME3_W6B2M3

Long nhận 22/11 (CONTEXT #392–#393). Thay FBGME3_FTBE3 (18/11, #335).
Kho chạy: `/data/work/longvnm/local/VoiceAudit_longvnm` (local, RAID0 — **chưa có bản sao code trên GitHub**, xem mục 5).

## 1. Số (thước cuối P0: A2X, phân vị «higher», tách dòng xoá, @ 0,5 %/kênh; TB 3 nền vft4v / vft4vs1 / vft4vs2)

| | 7a | 7b | 10g | 10x | 11g | Req 4 (natvi, hệ thống) | vg / v03 (tổng 3 nền) |
|---|---|---|---|---|---|---|---|
| vi (b, không VSS) | 0,817 | 0,469 | 0,713 | 0,342 | 0,810 | 5,6 % | 9 / 20 |
| en | 0,860 | **0,678** | 0,831 | 0,618 | 0,852 | 3,0 % | 15 / 25 |

7b en theo nền 0,674 / 0,701 / 0,660. Ứng viên cũ: vi 7b 0,461, en 7b 0,617, 10x en 0,530.
Bảng: `experts/P4/dem/N1121_B3_TC.md`; bộ thực tế: `experts/P4/dem/N1121_B3_THUC_TE.md`; cổng đặt trước: `lanes/P4/moi_1116/BAO_B3.md`.

## 2. Cấu tạo

- **Cột 0 (ghép):** `experts/P4/oof/fbgme3_<s>.pkl` — không đổi so với ứng viên cũ (vi: TR3 + bg + MEPD; en: TR3 W + 0,5·z(bg) tại đỉnh + MEPD). Dựng: `experts/P4/n1116/ket_hop/kh.py oof/fbg/mep` → `experts/P4/n1116/ghep_en/ge.py nat` (job mẫu `hang/xong/9j_40_kh3_xn.job`, `9e_01_ge_nat.job`).
- **Cột 1 (xoá):** `experts/P4/oof/h6w6b2m3_<s>.pkl` = H6 (a2z, x1x, x1g) + cột ft = **TB logit 3 seed LoRA w2v-BERT đoạn 6 s học thêm mẫu âm B2**:
  - học: `experts/P4/n1116/vong_1118/ssl_ft8.py hoc --fold f --tag _w6b2` với `FT_SEED ∈ {0,1,2}`, `FT8_K=6 FT8_DOAN=6 FT8_TAM=0.75 FT8_ONLINE=1 FT8_HOP=2`, `FT8_BANG=experts/P4/cache/n1120_b2/tam_b2.pkl` (job `hang/xong/9b2_2*`, `9b3_1*`);
  - bảng học `tam_b2.pkl` = `tam_hn.pkl` + nhóm d (N1 1 741 bản rút lặng lành tính, N2 3 645 đỉnh W6 trên `p4_hoc_am_mien`): `experts/P4/n1118/b2/b2.py rl / bang`;
  - gộp: `experts/P4/n1118/b2/b3.py gop_oof` → `cache/n1118_vong/ft8/oof_ft_w6b2m3.npy`; cột: `FT_CD=experts/P4/cache/n1118_vong/ft8 FT_TAG=_w6b2m3 h6ft8.py --vi a2z,x1x,x1g,ft --en --enm ft --ra h6w6b2m3`.
- **Ghép thử:** `python -m v6.product.ghep_thu --name p4_w6b2m3_<s>_ns005 --col ghep=experts/P4/oof/fbgme3_<s>.pkl:0 --col xoa=experts/P4/oof/h6w6b2m3_<s>.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025`.

## 3. Hiện vật cần giữ

| Hiện vật | Đường dẫn | Ghi chú |
|---|---|---|
| 15 mô hình LoRA (3 seed × 5 fold, 333 MB) | `experts/P4/cache/n1118_vong/ft8/m_w6b2{,_s1,_s2}_f{0..4}.pt` | |
| OOF cột ft | `experts/P4/cache/n1118_vong/ft8/oof_ft_w6b2{,_s1,_s2,m3}.npy` | |
| Bảng học B2 + wav rút lặng | `experts/P4/cache/n1120_b2/` (tam_b2.pkl, rl/, rl.json) | |
| Điểm dày bộ thực tế | `experts/P4/cache/n1116_thuc_te/ft/day_ft_w6b2m3_<bo>.pkl`, hằng số `hs_ft_w6b2m3.json` | |
| Cột 0 + mọi thành viên ứng viên cũ | như ứng viên cũ (`n1116_ft_ben`, `n1117_ket_hop`, `n1115_tr_zip`, `n1116_mep_ghep`, `n1111_m01_nen_vi`, `n1111_q03_xoa_tvien`, `h6i8_v1`) | đã kiểm dựng lại khớp bit 20/11 (`N1120_KIEM_TAI_LAP.md`) |

## 4. Bộ thực tế (nền vft4v, gộp mọi bộ)

Xoá en 258 → **338 / 901**; vu oan en 2,1 → 2,2 %, vi 2,6 → 2,7 %; catlang_B en vu oan 2/23, ICSI 5/100; không ô bắt nào tụt quá 2 điểm % và 1 tệp.

## 5. Rủi ro còn treo

- `experts/` (≈ 5 200 tệp .py) và `CONTEXT.md` **không có trong git** (commit cuối 21/10); ổ local md0 là RAID0. Long cần commit + push.
- Đóng gói sản phẩm (score.py / card / RTF) chưa làm lại cho cột xoá mới: 3 LoRA thay 1 ⇒ RTF cột ft ×3.
