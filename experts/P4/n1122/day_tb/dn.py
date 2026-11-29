# -*- coding: utf-8 -*-
"""DAY_TB (22/11): cham DAY LoRA ho W (ssl_ft8.day, khong sua) tren cac tep goc natvi / naten CHUA co diem day
(ssl_ft8.day mac dinh chi cham tep that + tep co moc xoa = 3 094 / 9 010). Mo hinh fold cua tep (OOF dung fold).
  FT8_* nhu luc hoc; python experts/P4/n1122/day_tb/dn.py --tag _w6b2 [--tatca] -> cache/n1118_vong/ft8/day_ft<tag>_con.pkl (hoac _tatca)"""
import argparse, importlib.util, os, pickle, sys
KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sp = importlib.util.spec_from_file_location("ssl_ft8", os.path.join(KHO, "experts", "P4", "n1116", "vong_1118", "ssl_ft8.py"))
M = importlib.util.module_from_spec(sp); sp.loader.exec_module(M)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--tatca", action="store_true"); ap.add_argument("--lim", type=int, default=0)
    a = ap.parse_args(); a.bo = "tatca" if a.tatca else "con"
    C = M.C; items = C.items_nat()
    goc = {i: v for i, v in items.items() if v["set"] in C.NAT and v["cfg"] == "goc" and v.get("wav") and v["meta"].get("lang") in ("vi", "en")}
    co = set() if a.tatca else set(pickle.load(open(os.path.join(M.CD, f"day_ft{a.tag}.pkl"), "rb")))
    tap = {i: v for i, v in goc.items() if i not in co}
    print(f"dn: goc {len(goc)}, da co {len(co)}, cham {len(tap)}", flush=True)
    M.tap_day = lambda _a: tap
    M.day(a)
