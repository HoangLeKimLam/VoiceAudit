# -*- coding: utf-8 -*-
"""24/11: danh sach tep THAT can Long nghe (A1) = T5 cua 22/11 (gs.py) + tep moi dung dau cot cham day (24/11). Ghi experts/P4/dem/N1124_DANH_SACH_NGHE.md"""
import os, pickle, sys
import numpy as np, soundfile as sf
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
for p in ("", "experts/P4/n1122/a1", "experts/P4/n1122/day_tb"):
    sys.path.insert(0, os.path.join(KHO, p))
from experts.P4 import common as C
import gs, dm
MOI = ["v6nat_nguyen_ban_0247", "v6nat_nguyen_ban_vsasv_0017", "v6nat_nen_cuc_bo_ky_0006", "v6nat_nguyen_ban_vsasv_0076", "v6nat_nguyen_ban_vsasv_0105"]
PHO = {"v6nat_nguyen_ban_0126": "vạch dọc toàn dải, cắt cứng", "v6nat_nguyen_ban_0412": "sóng cắt giữa chu kỳ, gần lặng ~60 ms", "v6nat_nguyen_ban_vsasv_0045": "nhảy pha / biên độ đúng 1,00 s",
       "v6nat_nguyen_ban_0114": "nền nhạc / ồn tắt đột ngột", "v6nat_nguyen_ban_0064": "vạch dọc, từ có tiếng xuống gần lặng trong 1 mẫu", "v6naten_nguyen_ban_0268": "ồn bật lên tức thì từ lặng",
       "v6nat_nguyen_ban_0247": "lời đang to tắt trong 1 mẫu", "v6nat_nen_cuc_bo_ky_0006": "khe gần lặng 32 ms cắt giữa chu kỳ", "v6naten_nguyen_ban_0125": "lời tắt thẳng xuống gần lặng",
       "v6nat_nguyen_ban_vsasv_0017": "tiếng tông nền bật / tắt", "v6nat_nguyen_ban_vsasv_0076": "nhạc nền đổi đột ngột", "v6nat_nguyen_ban_vsasv_0105": "chưa rõ"}
items = C.items_nat(); U = pickle.load(open(os.path.join(C.P4, "oof", "h6w6b2m3_vft4v.pkl"), "rb")); G = pickle.load(open(os.path.join(C.P4, "oof", "fbgme3_vft4v.pkl"), "rb"))
D = [dm.nap_day(t) for t in ("_w6b2", "_w6b2_s1", "_w6b2_s2")]
ds = list(dict.fromkeys(gs.RO + gs.T5 + MOI)); R = []
for i in ds:
    v = items[i]; n = sf.info(v["wav"]).duration
    x1, x0 = np.asarray(U[i], np.float32)[:, 1], np.asarray(G[i], np.float32)[:, 0]
    L = np.mean([np.asarray(d[i], np.float32)[:min(len(e[i]) for e in D)] for d in D], 0)
    dinh = sorted({round(float(a.argmax()) * 0.02, 1) for a in (x1, x0, L) if a.max() > (0.5 if a is not L else -1.0)})
    nhom = 1 if i in gs.RO else 2 if i in MOI or i in PHO else 3
    R.append((nhom, v["meta"]["lang"], i, n, dinh, v["meta"].get("source"), PHO.get(i, "")))
R.sort(key=lambda r: (r[0], r[1] != "vi", r[2]))
L = ["# N1124 — tệp THẬT cần Long nghe (A1)", "", "Tệp đều là tệp gốc natvi / naten, nhãn THẬT, đang đứng đầu bảng điểm và quyết định ngưỡng 0,5 %. Câu hỏi cho mỗi tệp: **tại các giây ghi dưới, có vết cắt / nối / tắt tiếng thật không?**",
     "Nghe ±2 s quanh mỗi giây. Đường dẫn: `<kho>/<wav>` trong `items_nat`; ảnh phổ: `experts/P4/dem/a1_pho/` và `experts/P4/dem/a1_pho_day/`.", "",
     "Ưu tiên: 1 = phổ đã thấy rõ vết (nghe để xác nhận) · 2 = phổ gợi ý · 3 = phổ không thấy gì (nghe để biết có phải âm khó chính đáng không).", "",
     "| ưu tiên | ngôn ngữ | tệp | dài (s) | giây cần nghe | nguồn | phổ thấy gì | Long ghi |", "|---|---|---|---|---|---|---|---|"]
L += [f"| {a} | {b} | `{c}` | {d:.1f} | {', '.join(f'{t:g}' for t in e)} | {f} | {g} | |" for a, b, c, d, e, f, g in R]
tong = sum(r[3] for r in R); L += ["", f"Tổng {len(R)} tệp, {tong:.0f} s âm thanh ({tong / 60:.1f} phút) nếu nghe trọn; chỉ nghe ±2 s quanh đỉnh: ≈ {sum(4 * len(r[4]) for r in R) / 60:.1f} phút."]
open(os.path.join(C.P4, "dem", "N1124_DANH_SACH_NGHE.md"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L[7:]))
for r in R: print(r[2], items[r[2]]["wav"])
