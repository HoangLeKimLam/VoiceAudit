# N1011 k01_whisper — whisper-small L4 W06 vào verify (vi), nền vft4v (10/11 22:35, job tự ghi)

## Dải đuôi vi (proxy h10) — nền ft4v
  kiem tai lap none vs vft4v: max |lech| = 0.0002441 tren 9010 tep
  nat: ung vien vi 15185, thieu vector whisper 0
| vi kenh | arm | dai duoi | Δ vs k01_whisper_ft4v_none | SE Δ (boot nguoi) | P(Δ>0) |
|---|---|---|---|---|---|
| ghep | k01_whisper_ft4v_none | 0.659 | | | |
| ghep | k01_whisper_ft4v_p8 | 0.669 | +0.010 | 0.023 | 0.65 |
| ghep | k01_whisper_ft4v_p16 | 0.673 | +0.014 | 0.023 | 0.74 |
| ghep | k01_whisper_ft4v_lr | 0.644 | -0.015 | 0.009 | 0.08 |
| xoa | k01_whisper_ft4v_none | 0.262 | | | |
| xoa | k01_whisper_ft4v_p8 | 0.265 | +0.003 | 0.021 | 0.69 |
| xoa | k01_whisper_ft4v_p16 | 0.268 | +0.005 | 0.023 | 0.72 |
| xoa | k01_whisper_ft4v_lr | 0.253 | -0.009 | 0.012 | 0.22 |

## Dải đuôi vi (proxy h10) — nền ft4vs1
  kiem tai lap none vs vft4vs1: max |lech| = 0.0002441 tren 9010 tep
  nat: ung vien vi 15353, thieu vector whisper 0
| vi kenh | arm | dai duoi | Δ vs k01_whisper_ft4vs1_none | SE Δ (boot nguoi) | P(Δ>0) |
|---|---|---|---|---|---|
| ghep | k01_whisper_ft4vs1_none | 0.671 | | | |
| ghep | k01_whisper_ft4vs1_p8 | 0.660 | -0.011 | 0.012 | 0.20 |
| ghep | k01_whisper_ft4vs1_p16 | 0.664 | -0.006 | 0.014 | 0.33 |
| ghep | k01_whisper_ft4vs1_lr | 0.660 | -0.011 | 0.009 | 0.15 |
| xoa | k01_whisper_ft4vs1_none | 0.205 | | | |
| xoa | k01_whisper_ft4vs1_p8 | 0.217 | +0.012 | 0.010 | 0.83 |
| xoa | k01_whisper_ft4vs1_p16 | 0.220 | +0.015 | 0.012 | 0.89 |
| xoa | k01_whisper_ft4vs1_lr | 0.209 | +0.004 | 0.010 | 0.74 |

## Chọn: v* = p16, kênh whisper = 01 (01 = ghép + xoá, 0 = chỉ ghép) — Δghep=+0.014/-0.006;Δxoa=+0.005/+0.015; bước 1 (Δ ghép > 0 cả 2 seed, TB ≥ 0,015): 0

### gt_p4_vft4v_ns004 @ 0,4 %
| (b) không VSS | 6/570 = 1.1 % | 3 | 3 | 0.547 | 0.462 | 0.974 | 0.054 | 0.698 | 0.347 |
| (b1) giữ ngưỡng (a), tách vu oan | thô 0/53 = 0.0 % · đã xử lý 8/607 = 1.3 % | 0.651 | 0.593 | 0.988 | 0.032 | 0.853 | 0.368 |

### gt_p4_k01_whisper_ft4v_p16_ns004 @ 0,4 %
| (b) không VSS | 6/570 = 1.1 % | 3 | 3 | 0.550 | 0.466 | 0.974 | 0.054 | 0.705 | 0.351 |
| (b1) giữ ngưỡng (a), tách vu oan | thô 0/53 = 0.0 % · đã xử lý 8/607 = 1.3 % | 0.651 | 0.593 | 0.988 | 0.032 | 0.853 | 0.368 |

### gt_p4_vft4vs1_ns004 @ 0,4 %
| (b) không VSS | 8/570 = 1.4 % | 4 | 4 | 0.535 | 0.442 | 0.971 | 0.058 | 0.698 | 0.285 |
| (b1) giữ ngưỡng (a), tách vu oan | thô 0/53 = 0.0 % · đã xử lý 8/607 = 1.3 % | 0.650 | 0.589 | 0.989 | 0.030 | 0.836 | 0.455 |

### gt_p4_k01_whisper_ft4vs1_p16_ns004 @ 0,4 %
| (b) không VSS | 7/570 = 1.2 % | 4 | 3 | 0.535 | 0.442 | 0.972 | 0.056 | 0.688 | 0.324 |
| (b1) giữ ngưỡng (a), tách vu oan | thô 0/53 = 0.0 % · đã xử lý 8/607 = 1.3 % | 0.650 | 0.589 | 0.989 | 0.030 | 0.836 | 0.455 |

## CỔNG: bước 1 = 0, bước 2 = 1 (7a_vi_TB=0.696_vs_0.698;vu_oan=[6, 7]_vs_[6, 8]) ⇒ TRƯỢT
