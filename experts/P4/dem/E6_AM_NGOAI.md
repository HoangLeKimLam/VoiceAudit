# E6 — học thêm âm cứng từ tệp thật ngoài (amcombo) + E4b vu oan hội thoại (08/11/2026 18:09)

amcombo = verify_v1 (fcombo) + học thêm p4_hoc_am_ngoai (2 336 tệp thật CV vi train/other, FOSD 1, VLSP 1-2, CV en dev; chỉ làm âm). Bộ chấm tách hẳn.

## Clip sạch (ghep_thu ngansach3)
| v6naten | nen | 0.620 | 0.552 | 0.985 | 0.038 | 0.000 | 0.784 | 0.348 | 0.000 | nan |
| v6naten | MOI | 0.653 | 0.600 | 0.986 | 0.038 | 0.000 | 0.819 | 0.398 | 0.000 | nan |
| v6natvi | nen | 0.482 | 0.388 | 0.961 | 0.070 | 0.000 | 0.598 | 0.197 | 0.000 | 0.000 |
| v6natvi | MOI | 0.506 | 0.423 | 0.966 | 0.067 | 0.000 | 0.640 | 0.267 | 0.000 | 0.000 |
| v6naten | nen_cuc_bo | 322 | 0.22 | 0.22 |  |
| v6naten | nen_cuc_bo_ky | 37 | 0.81 | 0.81 |  |
| v6naten | nen_toan_cuc | 376 | 0.23 | 0.23 |  |
| v6natvi | nen_cuc_bo | 310 | 0.09 | 0.09 |  |
| v6natvi | nen_cuc_bo_ky | 100 | 0.78 | 0.78 |  |
| v6natvi | nen_toan_cuc | 396 | 0.22 | 0.22 |  |

verify_v1 (MOI của p4_fcombo):
| v6naten | MOI | 0.657 | 0.606 | 0.987 | 0.036 | 0.000 | 0.828 | 0.390 | 0.000 | nan |
| v6natvi | MOI | 0.510 | 0.428 | 0.967 | 0.066 | 0.000 | 0.648 | 0.272 | 0.000 | 0.000 |

## 3 dòng tiếng Việt (amcombo)
| (a) toàn bộ | 34/924 = 3.7 % | 7 | 27 | 0.506 | 0.423 | 0.966 | 0.067 | 0.640 | 0.267 |
| (b) không VSS | 6/570 = 1.1 % | 3 | 3 | 0.541 | 0.454 | 0.973 | 0.054 | 0.626 | 0.372 |
| (c) riêng VSS (tệp VSS thật + sửa) với ngưỡng của (b) | 30/354 = 8.5 % | 4 | 26 | 0.527 | 0.487 | 0.959 | 0.096 | 0.702 | 0.350 |

## p4_that_ngoai_cvvi (dòng a)
| fuse1 | vu_oan | 0 / 150 | 0% | [0%, 2%] |
| fcombo | vu_oan | 0 / 150 | 0% | [0%, 2%] |
| amcombo | vu_oan | 0 / 150 | 0% | [0%, 2%] |

## p4_that_ngoai_cvvi (dòng b)--khong-vss
| fuse1 | vu_oan | 0 / 150 | 0% | [0%, 2%] |
| fcombo | vu_oan | 0 / 150 | 0% | [0%, 2%] |
| amcombo | vu_oan | 0 / 150 | 0% | [0%, 2%] |

## p4_that_ngoai_fosd (dòng a)
| fuse1 | vu_oan | 0 / 150 | 0% | [0%, 2%] |
| fcombo | vu_oan | 0 / 150 | 0% | [0%, 2%] |
| amcombo | vu_oan | 0 / 150 | 0% | [0%, 2%] |

## p4_that_ngoai_fosd (dòng b)--khong-vss
| fuse1 | vu_oan | 0 / 150 | 0% | [0%, 2%] |
| fcombo | vu_oan | 0 / 150 | 0% | [0%, 2%] |
| amcombo | vu_oan | 0 / 150 | 0% | [0%, 2%] |

## p4_that_ngoai_vlsp (dòng a)
| fuse1 | vu_oan | 0 / 150 | 0% | [0%, 2%] |
| fcombo | vu_oan | 0 / 150 | 0% | [0%, 2%] |
| amcombo | vu_oan | 0 / 150 | 0% | [0%, 2%] |

## p4_that_ngoai_vlsp (dòng b)--khong-vss
| fuse1 | vu_oan | 0 / 150 | 0% | [0%, 2%] |
| fcombo | vu_oan | 2 / 150 | 1% | [0%, 5%] |
| amcombo | vu_oan | 1 / 150 | 1% | [0%, 4%] |

## p4_that_ngoai_cven (dòng a)
| fuse1 | vu_oan | 0 / 150 | 0% | [0%, 2%] |
| fcombo | vu_oan | 2 / 150 | 1% | [0%, 5%] |
| amcombo | vu_oan | 2 / 150 | 1% | [0%, 5%] |

## p4_that_ngoai_cven (dòng b)--khong-vss
| fuse1 | vu_oan | 0 / 150 | 0% | [0%, 2%] |
| fcombo | vu_oan | 2 / 150 | 1% | [0%, 5%] |
| amcombo | vu_oan | 2 / 150 | 1% | [0%, 5%] |

## p4_that_ngoai_datahive (dòng a)
| fuse1 | vu_oan | 0 / 117 | 0% | [0%, 3%] |
| fcombo | vu_oan | 0 / 117 | 0% | [0%, 3%] |
| amcombo | vu_oan | 0 / 117 | 0% | [0%, 3%] |

## p4_that_ngoai_datahive (dòng b)--khong-vss
| fuse1 | vu_oan | 1 / 117 | 1% | [0%, 5%] |
| fcombo | vu_oan | 1 / 117 | 1% | [0%, 5%] |
| amcombo | vu_oan | 1 / 117 | 1% | [0%, 5%] |

## p4_that_ngoai_yodas2 (dòng a)
| fuse1 | vu_oan | 4 / 135 | 3% | [1%, 7%] |
| fcombo | vu_oan | 5 / 135 | 4% | [2%, 8%] |
| amcombo | vu_oan | 4 / 135 | 3% | [1%, 7%] |

## p4_that_ngoai_yodas2 (dòng b)--khong-vss
| fuse1 | vu_oan | 8 / 135 | 6% | [3%, 11%] |
| fcombo | vu_oan | 9 / 135 | 7% | [4%, 12%] |
| amcombo | vu_oan | 9 / 135 | 7% | [4%, 12%] |

## p4_that_ngoai_icsi (dòng a)
| fuse1 | vu_oan | 8 / 100 | 8% | [4%, 15%] |
| fcombo | vu_oan | 8 / 100 | 8% | [4%, 15%] |
| amcombo | vu_oan | 8 / 100 | 8% | [4%, 15%] |

## p4_that_ngoai_icsi (dòng b)--khong-vss
| fuse1 | vu_oan | 8 / 100 | 8% | [4%, 15%] |
| fcombo | vu_oan | 8 / 100 | 8% | [4%, 15%] |
| amcombo | vu_oan | 8 / 100 | 8% | [4%, 15%] |

## p4_catlang_B (dòng a)
| fuse1 | ghep | 9 / 128 | 7% | [4%, 13%] |
| fuse1 | vu_oan | 3 / 49 | 6% | [2%, 17%] |
| fuse1 | xoa | 4 / 72 | 6% | [2%, 13%] |
| fcombo | ghep | 17 / 128 | 13% | [8%, 20%] |
| fcombo | vu_oan | 4 / 49 | 8% | [3%, 19%] |
| fcombo | xoa | 4 / 72 | 6% | [2%, 13%] |
| amcombo | ghep | 12 / 128 | 9% | [5%, 16%] |
| amcombo | vu_oan | 4 / 49 | 8% | [3%, 19%] |
| amcombo | xoa | 4 / 72 | 6% | [2%, 13%] |

## p4_catlang_B (dòng b)--khong-vss
| fuse1 | ghep | 11 / 128 | 9% | [5%, 15%] |
| fuse1 | vu_oan | 4 / 49 | 8% | [3%, 19%] |
| fuse1 | xoa | 6 / 72 | 8% | [4%, 17%] |
| fcombo | ghep | 18 / 128 | 14% | [9%, 21%] |
| fcombo | vu_oan | 5 / 49 | 10% | [4%, 22%] |
| fcombo | xoa | 10 / 72 | 14% | [8%, 24%] |
| amcombo | ghep | 17 / 128 | 13% | [8%, 20%] |
| amcombo | vu_oan | 5 / 49 | 10% | [4%, 22%] |
| amcombo | xoa | 10 / 72 | 14% | [8%, 24%] |

## p4_tepdai_dev_vi (dòng a)
| fuse1 | ghep | 8 / 102 | 8% | [4%, 15%] |
| fuse1 | vu_oan | 0 / 52 | 0% | [0%, 7%] |
| fuse1 | xoa | 0 / 50 | 0% | [0%, 7%] |
| fcombo | ghep | 13 / 102 | 13% | [8%, 21%] |
| fcombo | vu_oan | 1 / 52 | 2% | [0%, 10%] |
| fcombo | xoa | 0 / 50 | 0% | [0%, 7%] |
| amcombo | ghep | 12 / 102 | 12% | [7%, 19%] |
| amcombo | vu_oan | 0 / 52 | 0% | [0%, 7%] |
| amcombo | xoa | 0 / 50 | 0% | [0%, 7%] |

## p4_tepdai_dev_vi (dòng b)--khong-vss
| fuse1 | ghep | 9 / 102 | 9% | [5%, 16%] |
| fuse1 | vu_oan | 9 / 52 | 17% | [9%, 30%] |
| fuse1 | xoa | 7 / 50 | 14% | [7%, 26%] |
| fcombo | ghep | 17 / 102 | 17% | [11%, 25%] |
| fcombo | vu_oan | 5 / 52 | 10% | [4%, 21%] |
| fcombo | xoa | 3 / 50 | 6% | [2%, 16%] |
| amcombo | ghep | 15 / 102 | 15% | [9%, 23%] |
| amcombo | vu_oan | 5 / 52 | 10% | [4%, 21%] |
| amcombo | xoa | 2 / 50 | 4% | [1%, 13%] |

## p4_tepdai_dev_en (dòng a)
| fuse1 | ghep | 8 / 38 | 21% | [11%, 36%] |
| fuse1 | vu_oan | 2 / 19 | 11% | [3%, 31%] |
| fuse1 | xoa | 2 / 19 | 11% | [3%, 31%] |
| fcombo | ghep | 27 / 38 | 71% | [55%, 83%] |
| fcombo | vu_oan | 2 / 19 | 11% | [3%, 31%] |
| fcombo | xoa | 2 / 19 | 11% | [3%, 31%] |
| amcombo | ghep | 25 / 38 | 66% | [50%, 79%] |
| amcombo | vu_oan | 1 / 19 | 5% | [1%, 25%] |
| amcombo | xoa | 2 / 19 | 11% | [3%, 31%] |

## p4_tepdai_dev_en (dòng b)--khong-vss
| fuse1 | ghep | 8 / 38 | 21% | [11%, 36%] |
| fuse1 | vu_oan | 2 / 19 | 11% | [3%, 31%] |
| fuse1 | xoa | 2 / 19 | 11% | [3%, 31%] |
| fcombo | ghep | 27 / 38 | 71% | [55%, 83%] |
| fcombo | vu_oan | 2 / 19 | 11% | [3%, 31%] |
| fcombo | xoa | 2 / 19 | 11% | [3%, 31%] |
| amcombo | ghep | 25 / 38 | 66% | [50%, 79%] |
| amcombo | vu_oan | 1 / 19 | 5% | [1%, 25%] |
| amcombo | xoa | 2 / 19 | 11% | [3%, 31%] |

## amilong (dòng a)
| fuse1 | ghep | 18 / 54 | 33% | [22%, 47%] |
| fuse1 | vu_oan | 2 / 25 | 8% | [2%, 25%] |
| fuse1 | xoa | 13 / 53 | 25% | [15%, 38%] |
| fcombo | ghep | 24 / 54 | 44% | [32%, 58%] |
| fcombo | vu_oan | 7 / 25 | 28% | [14%, 48%] |
| fcombo | xoa | 2 / 53 | 4% | [1%, 13%] |
| amcombo | ghep | 25 / 54 | 46% | [34%, 59%] |
| amcombo | vu_oan | 6 / 25 | 24% | [11%, 43%] |
| amcombo | xoa | 2 / 53 | 4% | [1%, 13%] |

## amilong (dòng b)--khong-vss
| fuse1 | ghep | 18 / 54 | 33% | [22%, 47%] |
| fuse1 | vu_oan | 2 / 25 | 8% | [2%, 25%] |
| fuse1 | xoa | 13 / 53 | 25% | [15%, 38%] |
| fcombo | ghep | 24 / 54 | 44% | [32%, 58%] |
| fcombo | vu_oan | 7 / 25 | 28% | [14%, 48%] |
| fcombo | xoa | 2 / 53 | 4% | [1%, 13%] |
| amcombo | ghep | 25 / 54 | 46% | [34%, 59%] |
| amcombo | vu_oan | 6 / 25 | 24% | [11%, 43%] |
| amcombo | xoa | 2 / 53 | 4% | [1%, 13%] |

## p4_xoakhop_mophong (MOPHONG)
experts/P4/dem/MOPHONG_amcombo_p4_xoakhop_mophong.md:| amcombo | 5/37=14% | 9/42=21% | 2/46=4% | - | 34/112=30% | 29/105=28% | 3/103=3% | - |
experts/P4/dem/MOPHONG_fcombo_p4_xoakhop_mophong.md:| fcombo | 5/37=14% | 9/42=21% | 3/46=7% | - | 34/112=30% | 30/105=29% | 4/103=4% | - |

## p4_suatay_mophong (MOPHONG)
experts/P4/dem/MOPHONG_amcombo_p4_suatay_mophong.md:| amcombo | 4/51=8% | 8/55=15% | 1/13=8% | - | 18/140=13% | 20/133=15% | 1/36=3% | - |
experts/P4/dem/MOPHONG_fcombo_p4_suatay_mophong.md:| fcombo | 4/51=8% | 9/55=16% | 1/13=8% | - | 18/140=13% | 18/133=14% | 2/36=6% | - |

## p4_khacnguoi_mophong (MOPHONG)
experts/P4/dem/MOPHONG_amcombo_p4_khacnguoi_mophong.md:| amcombo | 5/31=16% | 3/35=9% | - | - | 53/118=45% | 60/114=53% | - | - |
experts/P4/dem/MOPHONG_fcombo_p4_khacnguoi_mophong.md:| fcombo | 6/31=19% | 6/35=17% | - | - | 56/118=47% | 62/114=54% | - | - |

