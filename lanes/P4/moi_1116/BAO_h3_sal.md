# BAO h3_sal — H3: công thức SAL (nhãn vị trí + CSM) cho cột ghép, nhắm Req 10g vi

Agent P4 `h3_sal`, 18/11 tối. Mã: `experts/P4/n1118/h3_sal/h3_sal.py`, job gốc `experts/P4/n1118/h3_sal/jobs/`. Cache: `experts/P4/cache/n1118_h3/` (trần 15 GB). Job `9w3_*`.
Giao việc: `lanes/P4/moi_1116/BRIEF_1811_3H.md`, `lanes/P4/NGHIEN_CUU_1811.md` §2 H3.

## §0. Tài liệu, giấy phép, quyết định chép / viết lại

- Bài: Mao, Huang, Qian, «Localizing Speech Deepfakes Beyond Transitions via Segment-Aware Learning», ICASSP 2026, arXiv 2601.21925. Mã: https://github.com/SentryMao/SAL.
- **Giấy phép repo: MIT** (`LICENSE`: «MIT License, Copyright (c) 2026 Yuchen Mao»; GitHub API `license.spdx_id = MIT`). ⇒ được chép, có ghi nguồn.
- Bài nói gì:
  - SPL: mỗi khung một trong 8 lớp = (giả F | thật T) × (đầu S | giữa M | cuối E | đoạn 1 khung U). Là **đầu phụ**; loss = BCE + λ·CE_SPL, λ = 0,1. Đầu nhị phân vẫn là đầu ra quyết định.
  - CSM: x̃ = M⊙x_A + (1 − M)⊙x_B trên **dạng sóng**, nhãn trộn theo cùng mặt nạ, p 0,2, cắt U[0,2; 0,8] độ dài; 2 vòng tốt nhất trên PS (EER 3,32 vs 3,50 không CSM), nhưng trên LPS (chéo bộ) bản không CSM (S5) lại tốt nhất (35,33 vs 35,52).
- Đọc mã (`src/trainers/label_generators.py`, `sal_trainer.py`, `configs/experiment/S7.yaml`):
  - SPL: biên = đúng 1 ô nhãn (ô 160 ms ở PS); loss trong mã = CE_SPL + 10·BCE (≡ BCE + 0,1·CE_SPL).
  - **Phát hiện: CSM trong mã công bố là phép đồng nhất.** `_mixup_batch` lấy `shuffled_inputs = inputs[mixup_indices]` rồi ghép `inputs[mixup_indices[i], :cut]` với `shuffled_inputs[i, cut:]` — cùng một mẫu, không có hoán vị thứ hai ⇒ đầu vào và nhãn không đổi. Bằng chứng cho CSM (+0,18 EER PS) vì vậy yếu (có thể là nhiễu seed).
- **Quyết định:** chép LOGIC nhãn 8 lớp (`SPLLabelGenerator.seg2bd_label_new`) và tỉ lệ loss, viết gọn lại bằng numpy (`h3_sal.spl`); **viết lại CSM theo bài** (dạng sóng), không theo mã. Không cài gói mới, không dùng trọng số SAL (miền TTS).

## §1. Thiết kế (chọn TRƯỚC khi chạy, 18/11 ~20:10)

**Giữ nguyên công thức bg** (`ket_hop/ft_ben_s.py hoc --cot ghep`):
- 3 khối hàng: bảng ghép `ssl_ghep/tam.pkl` (31 641) + âm ngẫu nhiên bảng xoá (22 624) + hàng mới tệp dài (6 123, lặp ×2);
- tăng cường sau sửa p 0,5. Âm tăng cường sinh lại bằng chính `ft_ben._tang_tep`, cùng seed theo hàng (13 / 11 / 12) ⇒ cùng biến thể như bg;
- LoRA r16 tầng 13–18, đầu `ssl_lon.dau`, 2 epoch, bs 32, lr 3e-4, thứ tự lô và cờ tăng cường cùng rng như bg;
- đầu ra = điểm đầu chính tại khung p ⇒ `oof_ft_<tag>.npy` cùng hàng bảng `ssl_ghep` ⇒ gộp muộn như bg.

**Khác bg:**
0. **hs[12] tính trực tuyến** từ âm mỗi bước (12 tầng đóng băng, fp16). Lý do: cache `f12_*` / `cl_*` / `au_*` của bg đã bị xoá khi dọn quota 18/11 (CONTEXT #332); dựng lại cần ~37 GB > trần 15 GB. Chỉ cache âm int16 (sạch + tăng cường, ~11,7 GB). Về số học tương đương cache fp16.
1. **SPL — chọn: MỘT đầu đa lớp 8 lớp** (đúng SAL), không dùng nhiều đầu nhị phân.
   - Đầu = LayerNorm + Linear(1024 → 8) trên hs[18], trung bình 5 khung ⇒ ô 100 ms, 30 ô / đoạn 3 s.
   - Lớp «sửa» F = khung trong đoạn ghép `[start, end]` (edits `03`, không `cat_bo`). Mốc xoá là điểm, không có đoạn ⇒ thuộc T (đúng luật SAL «hai phía cùng lớp ⇒ giữa»).
   - Biên = 1 ô (như SAL). Loss = BCE + 0,1·CE (ignore = hàng không rõ meta; thực tế 0 hàng thiếu meta).
2. **CSM** (bài: p 0,2, 2 vòng):
   - Mỗi lô chọn int(0,2 · 32) = 6 hàng. «2 vòng» = 2 điểm cắt a < b ~ U[0,2; 0,8] đoạn (b − a ≥ 0,1 s). x[a:b] := đoạn tiếng THẬT ⇒ hai mối ghép, đoạn giữa là F — đúng dạng «ghép thay».
   - Nguồn: tệp `nguyen_ban` natvi / naten gốc, thật, **bỏ VSS** (904 tệp: vi 304, en 600; 340 người). Cùng ngôn ngữ, **fold ≠ fold đang học** (fold theo người, `person_fold`; có assert), khác tệp và khác host.
   - 50 % cùng người («khác câu»), 50 % khác người.
   - RMS khớp đoạn nền ±2 dB (như `sinh_hoc_bien.lam_csm`). Crossfade nửa-cosine 0 / 5 / 20 / 30 / 50 ms theo phân bố `fade_ms` của natvi + naten (0,39 / 0,21 / 0,27 / 0,07 / 0,06).
   - Hàng CSM dùng âm sạch (không tăng cường lại được trực tuyến).
   - Nhãn chính tại p: 1 nếu cách a hoặc b ≤ 5 khung (0,1 s); 0 nếu p trong [a, b) (tiếng thật của đoạn cho); còn lại giữ nhãn cũ.
3. Kiểm fold: mọi hàng của 3 khối có `fold == person_fold(meta)` (CPU 18/11: lệch 0 / 31 641, 0 / 22 624, 0 / 6 123; không hàng thiếu meta).

**Cột 0** (`cot0`, KHÔNG dò lại):
- vi = `day.py day` với thành viên `wh, zf, w2b = H3`, bí danh nền `<s>h_sal` (như FBGM3);
- en = KBE như `ge.nat` (0,5·z, g 0,1);
- rồi MEPD (`kh.mep`, bộ đoán d24 đã học) ⇒ `oof/salm<R>_<s>`.

Cột 1 giữ `h6ftbe3_<s>`. ghep_thu `--f03 0.005 --freg 0.005 --fh 0.0025`.

## §2. Cổng đặt trước (ghi 18/11 ~20:10, TRƯỚC mọi số của H3; không đổi sau khi thấy số)

So **FBGME3_FTBE3** (`gt_p4_ge_fbgme3f3_<s>_ns005`), thước cuối `tc.py --thuoc cuoi`, 3 nền vft4v / vft4vs1 / vft4vs2.

**Sàng lọc** (H3 LoRA seed 0 trên cả 3 nền, `H3S0_FTBE3` = `gt_p4_sal_m0f3_<s>_ns005`; TB 3 nền):
- 10g vi ≥ +0,02;
- 7a vi ≥ −0,005; 11g vi ≥ −0,005;
- 7a en ≥ −0,005; 10g en ≥ −0,005;
- vu oan natvi: **mỗi** chỉ số vg vi, v03 vi, vg en, v03 en (tổng 3 nền) ≤ +1.

Job `9w3_20` ghi `cache/n1118_h3/QUA` hoặc `TRUOT`.

**Xác nhận** (3 seed LoRA ghép cặp nền: vft4v ↔ seed 0, vft4vs1 ↔ seed 1, vft4vs2 ↔ seed 2; `H3_FTBE3` = `gt_p4_sal_m3f3_<s>_ns005`):
- mọi điều kiện sàng lọc trên TB 3 seed;
- VÀ 10g vi H3 − FBGME3 > 0 ở riêng nền vft4vs1 (seed 1) và riêng vft4vs2 (seed 2) — seed chưa xem;
- VÀ bộ thực tế `bao_kv.py` (τ vi bỏ VSS, seed vft4v, chế độ sản phẩm, không MEPD), `SALE_FTBE − FBGE_FTBE` (FBGE = bg vi + en dày, như `ge.tt`):
  - không ô (bộ / bộ:điều kiện × ngôn ngữ × thay / chèn / xoá) tụt > 2 điểm % **và** > 1 tệp; ô vu oan tăng > 2 điểm % và > 1 tệp cũng tính là tụt;
  - vu oan (vi + en) của mỗi bộ `p4_that_ngoai_*`, `p4_tepdai_dev_*` tăng ≤ 1 tệp.

Job `9w3_52` ghi `XN_QUA` hoặc `XN_TRUOT`.

## §3. Chuỗi job (xếp 18/11, bản gốc `experts/P4/n1118/h3_sal/jobs/`)

| job | hàng | việc | DEP | ra |
|---|---|---|---|---|
| `9w3_00_smoke` | cho1 (GPU 4000) | selftest + `am --lim 64` + `hoc --fold 0 --lim 64 --steps 20` | — | log |
| `9w3_01_kiem` | cho (CPU) | `cot0` với OOF **bg** seed 0 phải tái lập `fbgme3_vft4v` (max\|Δ\| < 1e-3); `bang` thử (`--cong kiem`) | — | `cache/n1118_h3/kiem_bang.md` |
| `9w3_02_am` | cho (CPU, 4 tiến trình) | âm sạch + tăng cường 3 khối + ngân hàng nguyen_ban | xong 9w3_00 | `cache/n1118_h3/{cl,au}_*.npy`, `hang.pkl`, `bank.npy` |
| `9w3_10..14_h3_f{0..4}` | f0, f2, f4: cho1; f1, f3: cho | học seed 0 | xong 9w3_02 | `m_h3_f*.pt`, `oof_h3_f*.npz` |
| `9w3_20_sang` | cho (CPU) | oof → cot0 `salm0` × 3 nền → ghep_thu → tc → bang + **cổng sàng lọc** | xong 9w3_1* + 9w3_01 | `experts/P4/dem/N1118_H3_SANG.md`, `QUA` / `TRUOT`; TRƯỢT ⇒ chép sang `N1118_H3_TC.md` |
| `9w3_30..34_h3s1_f*`, `9w3_35..39_h3s2_f*` | f chẵn cho1, f lẻ cho | học seed 1, 2 (TRUOT ⇒ thoát 0) | `QUA` ∨ `TRUOT` | `m_h3_s{1,2}_f*.pt` |
| `9w3_40_day` | cho1 (GPU 2300) | chấm dày seed 0 trên tệp vi + en của 18 bộ + `p4_dieukien_kenh__goc` | `QUA` ∨ `TRUOT` | `day_h3_<bo>.pkl` |
| `9w3_50_tc3` | cho (CPU) | oof s1, s2 → cot0 `salm3` → ghep_thu → tc 3 seed → bang (`--cong xn`) | xong 9w3_3* | `experts/P4/dem/N1118_H3_TC.md`, `CONG_xn.json` |
| `9w3_51_kv` | cho (CPU) | `bao_kv` FBGE_FTBE vs SALE_FTBE + cổng thực tế | xong 9w3_40 | `experts/P4/dem/N1118_H3_THUC_TE.md`, `CONG_tt.json` |
| `9w3_52_cong_xn` | cho (CPU) | **cổng xác nhận** | xong 9w3_50, 9w3_51 | thêm kết luận vào `N1118_H3_TC.md`; `XN_QUA` / `XN_TRUOT` |

**ETA** (ước, phụ thuộc hàng đợi chung 6 job):
- `am` ~2,5–3 h ⇒ ~23:00 18/11;
- 5 fold seed 0 trên 2 cuda ~4–6 h ⇒ sàng lọc ~05:00 19/11. TRƯỢT thì dừng ở đây, `N1118_H3_TC.md` ghi lý do.
- QUA thì thêm 10 fold seed 1, 2 (~8–10 h) + chấm dày ~1 h song song ⇒ tc 3 seed + bao_kv + cổng xác nhận ~15:00–17:00 19/11.

**Chạy tay** (từ KHO, env như job: `HF_HOME=…/VoiceAudit_dl/.cache/hf HF_HUB_OFFLINE=1`, `.venv/bin/python -X utf8 -B -W ignore`):
- `experts/P4/n1118/h3_sal/h3_sal.py {selftest | am | hoc --fold f | oof --tag T | cot0 --tags … --s … --ra R | bang … | day --bo … | tt --md M --bo … | xn --md M}`;
- `FT_SEED=1|2` cho seed xác nhận. Dòng lệnh đầy đủ ở từng `.job`.

## §4. Kiểm / smoke

- CPU (tay): `selftest` ĐẠT (nhãn 8 lớp, ô 1 khung, crossfade, nhãn chính sau CSM, mặt nạ đoạn ghép).
- CPU (tay): kiểm meta / fold 3 khối (§1.3).
- **`9w3_00_smoke` rc 0** (cuda1, 18/11 ~19:55–20:00; log `experts/P4/dem/hang/log/9w3_00_smoke.log`):
  - selftest ĐẠT;
  - `am --lim 64`: 3 khối, 0 hàng thiếu meta, fold lệch 0; âm 64 hàng / 10–17 s với 2 tiến trình; ngân hàng smoke 37 tệp;
  - `hoc` 2 bước (lô 62 hàng) + chấm: loss chính 0,684 → 0,679, SPL 2,23 → 2,20 (≈ ln 8 lúc khởi tạo, đúng); CSM 12 hàng / lô;
  - VRAM đỉnh 2 485, reserved 2 650 MiB ⇒ job học khai `# GPU: 3000`.
  - Smoke chỉ đủ 2 bước nên **chưa đo được s/bước ổn định**. Ước ~1,5 s/bước: hs[12] ~30 hàng/s theo `9b_12`, cộng 6 tầng LoRA ⇒ ~2 h / fold (bg cache: 20–40 phút). Job học khai ETA 120.
- **`9w3_01_kiem` rc 0** (CPU): `cot0` với OOF **bg** seed 0 tái lập `fbgme3_vft4v` **max|Δ| 0,0** (0 tệp khác, kể cả tệp nat gốc). `bang` chạy đúng; KIEM ≡ FBGME3: 10g vi 0,7126, 7a vi 0,8168, 11g vi 0,8102, 10g en 0,8318 — khớp `N1118_GHEP_EN.md`. ⇒ đường cột 0 / ghep_thu / tc / bảng của H3 là đúng đường FBGME3, chỉ khác thành viên.
- `9w3_02_am` đang chạy từ ~20:02 (4 tiến trình, CPU chung 6 job).

## §5. Chỗ yếu, chưa đo

- CSM ghép tiếng thật **giữa lời**: điểm cắt đều theo SAL, không bám ranh giới từ / khoảng lặng như bộ sinh natvi (cắt theo từ) hay người sửa thật (84–97 % trong lặng). Nửa «khác người» dễ hơn ca thật ⇒ có thể dạy «đổi người ⇒ ghép» ⇒ rủi ro vu oan ở hội thoại. Cổng thực tế (vu oan `p4_that_ngoai_*`, tệp dài) là chỗ bắt.
- Hàng CSM không tăng cường kênh (codec chạy ffmpeg, không kịp trực tuyến).
- hs[12] trực tuyến khác cache bg ở sai số fp16; tốc độ / bước chậm hơn bg (đo ở smoke).
- `tt` (bộ thực tế) chưa chạy thử trước. Là bản chép gần nguyên `ge.tt_bang` sang `bao_kv`; lỗi ở đó chỉ chặn bước xác nhận, chạy lại tay được.
- Phần lợi của CSM theo chính bài là yếu (mã công bố không trộn gì; LPS: bản không CSM tốt nhất).

## §6. (ĐÃ THAY bởi §7) Đổi luật xác nhận theo tin điều phối 21:45 — đính chính 21:55 cho biết hiểu sai ý Long

- **Sàng lọc: giữ nguyên** (§2, job `9w3_20`).
- **Xác nhận chỉ dùng thêm seed 1** (FT_SEED=1, đủ 5 fold, `9w3_30..34`).
  - Chấm bản seed 1 (chưa xem) trên cả 3 nền: `H3S1_FTBE3` = `gt_p4_sal_m1f3_<s>_ns005`, oof `salm1_<s>`, LoRA `h3_s1` trên cả vft4v / vft4vs1 / vft4vs2.
  - Ngưỡng y như sàng lọc (TB 3 nền, so FBGME3_FTBE3), **cộng thêm: 10g vi H3S1 − FBGME3 > 0 ở ≥ 2/3 nền**.
  - Thay điều kiện cũ «dương ở riêng seed 1 và seed 2».
- **Bộ thực tế** (`9w3_40_day`, `9w3_51_kv`): dùng **LoRA seed 0** (mã sẵn có), nền vft4v; cổng thực tế giữ nguyên.
- **Seed 2:** `9w3_35..39` chuyển sang `experts/P4/dem/hang/hoan/`, không xoá, chạy sau khi GPU rảnh. Không còn job nào phụ thuộc seed 2.
- **Đã sửa:**
  - `9w3_50_tc3`: DEP chỉ chờ 5 fold seed 1; `oof --tag h3_s1`; `cot0 --tags h3_s1 ×3 --ra 1`; ghep_thu `p4_sal_m1f3`; tc 3 arm FBGME3 / H3S0 / H3S1; `bang --cong xn --moi H3S1_FTBE3`.
  - Chú thích `9w3_51_kv`, `9w3_52_cong_xn`.
  - `h3_sal.py` hàm `bang` (nhánh xn: điều kiện ≥ 2/3 nền) và `xn` (tiêu đề).
  - Các job đã được chuyển ra khỏi `cho/` trước khi sửa, sửa xong chuyển lại. `bash -n` ĐẠT cho mọi job 9w3 trong `cho/` và `hoan/`; selftest ĐẠT. Không đụng `9w3_02_am` đang chạy.
- **Hàng đợi:** mọi job GPU H3 nằm ở `cho/` (cuda0, `hang_doi_1811p.sh`), kể cả `9w3_40_day`.
- **ETA mới** (cuda0 dùng chung, ưu tiên `9v_`): am xong ~23:00 18/11 → 5 fold seed 0 nối tiếp ~2 h/fold ⇒ sàng lọc ~09:00 19/11 (TRƯỢT thì dừng). QUA ⇒ 5 fold seed 1 ~10 h + chấm dày ~1 h ⇒ cổng xác nhận ~20:00 19/11. Nếu cuda1 nhận bớt job thì sớm hơn.

## §7. ĐÍNH CHÍNH (Long 18/11 21:55) — bỏ hẳn bước xác nhận seed; sửa chuỗi ~22:10, TRƯỚC khi có số H3

- **Chỉ 1 seed LoRA (seed 0), đủ 5 fold** (`9w3_10..14`).
- **Cổng nhận = cổng sàng lọc đặt trước ở §2** (TB 3 nền, so FBGME3_FTBE3), **VÀ** cổng bộ thực tế §2 (bao_kv, LoRA seed 0, nền vft4v): không ô tụt > 2 điểm % và > 1 tệp; vu oan mỗi bộ `that_ngoai` / `tepdai` tăng ≤ 1 tệp.
  - Điều kiện «10g vi dương theo seed / nền» của bước xác nhận bị bỏ cùng bước đó.
- **Chuỗi mới:**
  - `9w3_20_sang` (natvi + `CONG_sang.json` + `QUA` / `TRUOT`; TRƯỢT ⇒ ghi luôn `N1118_H3_TC.md`, dừng);
  - → (QUA) `9w3_40_day` (chấm dày seed 0, GPU, `cho/`);
  - → `9w3_51_kv` (`N1118_H3_THUC_TE.md`, `CONG_tt.json`);
  - → `9w3_52_cong_xn` = **cổng nhận**: chép `N1118_H3_SANG.md` → `N1118_H3_TC.md`, `xn` gộp `CONG_sang.json` + `CONG_tt.json`, nối kết luận, ghi `XN_QUA` / `XN_TRUOT`.
- **Chuyển sang `experts/P4/dem/hang/hoan/` (không xoá):** `9w3_30..34` (seed 1), `9w3_35..39` (seed 2), `9w3_50_tc3` (tc theo seed 1).
- **Đã sửa:**
  - `9w3_52_cong_xn`: DEP chỉ `xong/9w3_51_kv.job`.
  - `h3_sal.py xn`: đọc `CONG_sang.json` thay `CONG_xn.json`, tiêu đề «Cổng nhận».
  - Job được chuyển ra khỏi `cho/` trước khi sửa. `bash -n` ĐẠT mọi job 9w3 trong `cho/` và `hoan/`; selftest ĐẠT. Không đụng `9w3_02_am`.
- **ETA:** am ~23:00 18/11 → 5 fold seed 0 trên cuda0 (~2 h / fold, chung hàng ưu tiên `9v_`) ⇒ sàng lọc ~09:00 19/11 → QUA ⇒ chấm dày ~1 h + bao_kv ~10 phút ⇒ cổng nhận ~10:30 19/11.
