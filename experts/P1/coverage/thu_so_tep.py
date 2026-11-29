"""Test chủ động hàng Constraint «Số tệp: đúng 1 → từ chối nhận» trên vaudit.k1.check (27/11; thay tạm cho test_k1.py P0 chưa gửi).
Chỉ đọc mã sản phẩm; tệp thử tạo trong thư mục tạm của hệ điều hành rồi tự dọn.

  .venv/Scripts/python.exe experts/P1/coverage/thu_so_tep.py
"""
from __future__ import annotations

import glob
import os
import shutil
import sys
import tempfile
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)


def main() -> None:
    from vaudit import k1
    wav = sorted(glob.glob(os.path.join(ROOT, "data_labels", "v6", "k1axes", "v2", "**", "*.wav"), recursive=True))[:2]
    assert len(wav) == 2, "thiếu tệp mẫu T1.x"
    tmp = tempfile.mkdtemp(prefix="p1_sotep_")
    try:
        z = os.path.join(tmp, "hai_tep.zip")
        with zipfile.ZipFile(z, "w") as f:
            for w in wav:
                f.write(w, os.path.basename(w))
        rong = os.path.join(tmp, "thu_muc_rong")
        os.mkdir(rong)
        ca = [  # (tên, đầu vào, quyết định đúng theo hàng Số tệp)
            ("0 tệp (None)", None, {"tu_choi"}),
            ("0 tệp (chuỗi rỗng)", "", {"tu_choi"}),
            ("đường dẫn không tồn tại", os.path.join(tmp, "khong_co.wav"), {"tu_choi"}),
            ("thư mục (rỗng)", rong, {"tu_choi"}),
            ("thư mục chứa 2 tệp", os.path.dirname(wav[0]), {"tu_choi"}),
            ("danh sách 2 tệp", wav, {"tu_choi"}),
            ("tuple 1 tệp", (wav[0],), {"tu_choi"}),
            ("zip chứa 2 tệp", z, {"tu_choi", "04"}),          # cách đếm tranh cãi: zip là 1 tệp sai định dạng (04) hay 2 tệp (từ chối)
            ("đúng 1 tệp wav", wav[0], {"nhan", "canh_bao", "04"}),  # chỉ cần KHÔNG bị từ chối vì số tệp
        ]
        ok = 0
        for ten, inp, dung in ca:
            try:
                r = k1.check(inp)
                d, ly = r["decision"], "; ".join(map(str, r["reasons"]))[:90]
            except Exception as e:  # noqa: BLE001  một ngoại lệ là lỗi của hàng: K1 phải trả quyết định, không được vỡ
                d, ly = "NGOẠI LỆ", f"{type(e).__name__}: {e}"[:90]
            dat = d in dung and not (ten == "đúng 1 tệp wav" and k1.REJECT["so_tep"] in r.get("reasons", []))
            ok += dat
            print(f"{'ĐẠT ' if dat else 'SAI '} {ten:26s} → {d:9s} {ly}")
        print(f"\nHàng Số tệp: {ok}/{len(ca)} ca đúng")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
