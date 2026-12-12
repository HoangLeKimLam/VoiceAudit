# -*- coding: utf-8 -*-
"""P5 · 05/12: cham MOT BO MOI (chua co trong luot hoc) bang trong so TUNG FOLD da luu - moi tep dung mo hinh cua fold cua nguoi
(detect.person_fold) -> diem kieu OOF (nguoi do khong co trong tap hoc cua fold do). Noi vao OOF + items cu -> so_sanh.py cham duoc.
  .venv/bin/python cham_bo_moi.py <tag e6, vd _t4b> <loai mlp|tcn> <bo1,bo2> <hau to ra, vd _s2>
Ra: oof_e6<tag><ra>.pkl, items_e6<tag><ra>.json (tep moi: train False)."""
from __future__ import annotations

import importlib.util as iu
import json
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sp = iu.spec_from_file_location("e6t", os.path.join(HERE, "train_tcn.py")); T = iu.module_from_spec(sp); sp.loader.exec_module(T)
E6, D = T.E6, T.D
import numpy as np  # noqa: E402
import torch  # noqa: E402


def main() -> None:
    tag, loai, bos, ra = sys.argv[1], sys.argv[2], sys.argv[3].split(","), sys.argv[4]
    nets = []
    for f in range(5):
        ck = torch.load(os.path.join(HERE, "weights", f"e6{tag}_f{f}.pt"), map_location="cpu", weights_only=False)
        dim = len(ck["mu"])
        nb = len({k.split(".")[1] for k in ck["net"] if k.startswith("blocks.")})        # so khoi gian (4 = 1,2,4,8; 5 = them 16)
        net = T.TCN(dim, dil=tuple(2 ** k for k in range(nb))) if loai == "tcn" else torch.nn.Sequential(torch.nn.Linear(dim, 256), torch.nn.GELU(), torch.nn.Dropout(0.2), torch.nn.Linear(256, 1))
        net.load_state_dict(ck["net"]); net.eval()
        nets.append((net, torch.from_numpy(ck["mu"]), torch.from_numpy(ck["sd"])))
    O = pickle.load(open(os.path.join(HERE, f"oof_e6{tag}.pkl"), "rb"))
    it = json.load(open(os.path.join(HERE, f"items_e6{tag}.json")))
    n = 0
    for b in bos:
        for e in json.load(open(os.path.join(E6.BASE, "data_labels", "v6", b, "manifest.json"), encoding="utf-8")):
            i = e["id"]
            if not all(os.path.exists(os.path.join(d, i + ".npy")) for d in E6.FRS):
                continue
            f = D.person_fold(e["meta"])
            z = T.z_of(i) if loai == "tcn" else E6.load_z(i)
            net, mu, sd = nets[f]
            with torch.inference_mode():
                x = (torch.from_numpy(z.astype(np.float32)) - mu) / sd
                p = torch.sigmoid(net(x[None]) if loai == "tcn" else net(x)[:, 0]).reshape(-1).numpy()
            O[i] = p[:, None].astype(np.float16)
            it[i] = {"set": b, "fold": f, "train": False, "lang": e["meta"].get("lang", "vi")}
            n += 1
    pickle.dump(O, open(os.path.join(HERE, f"oof_e6{tag}{ra}.pkl"), "wb"))
    json.dump(it, open(os.path.join(HERE, f"items_e6{tag}{ra}.json"), "w"))
    print("cham", n, "tep moi ->", f"oof_e6{tag}{ra}.pkl")


if __name__ == "__main__":
    main()
