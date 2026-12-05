# 04/12: thoi gian tung tang cua score.py (fold 5) tren tep 302 s -> RTF cac bien the cat thanh phan (tang cong don doc lap)
import json, pickle, resource, sys, time
import numpy as np
sys.path.insert(0, "/data/work/longvnm/local/VoiceAudit_longvnm/experts/P4/p4_ghep_xoa_v1"); import score as SC
import torch; torch.set_num_threads(4)
S = SC.S; i, w = "p4ddv_that_yt_Ndzg_k4nRVQ_l00", "/data/work/longvnm/local/VoiceAudit_longvnm/data/scrape/cao_dd_vi/wav/yt_Ndzg_k4nRVQ_l00.wav"
fu = pickle.load(open("/data/work/longvnm/local/VoiceAudit_longvnm/experts/P4/oof/fuse1_p4_dd_tepdai_vi.pkl", "rb"))[i]
t0 = time.time(); R = SC.nap(5); tn = time.time() - t0; M = R["M"]; x = S.doc_wav(w); dur = S.n_frames(len(x)) * SC.DT
tg = {}; r = SC.score_file(w, {"fuse1": fu, "lang": "vi"}, 5, trung_gian=tg); G = dict(tg["giay"])
torch.set_num_threads(1)                                              # tach nen: hs0 / hai dau FT-4v / 12 tang int8 (FT-2, z)
t0 = time.perf_counter(); H0 = S.hs0_khuc(x, {}); G["nen_hs0"] = time.perf_counter() - t0
t0 = time.perf_counter(); SC.khung(x, {"hs0_khuc": H0, "ft2": np.zeros((1, 6)), "z": np.zeros((1, 64))}, M); G["nen_dau_ft4v_x2"] = time.perf_counter() - t0
G["nen_dong_int8_ft2_z"] = G["nen_xlsr"] - G["nen_hs0"] - G["nen_dau_ft4v_x2"]
out = {"tep_s": dur, "giay": G, "nap_mo_hinh_s": tn, "ram_dinh_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, "luong": 4,
       "dinh_ghep": int(len(SC.P.dinh(tg["verify0"]))), "dinh_xoa": int(len(SC.P.dinh_x(tg["verify1"])))}
json.dump(out, open("/data/work/longvnm/local/VoiceAudit_longvnm/experts/P4/cache/n1204/rtf_tang.json", "w"), indent=1)
for k, v in G.items(): print(f"{k:24s} {v:7.1f} s  RTF {v / dur:.3f}")
print(f"tong {sum(v for k, v in G.items() if not k.startswith('nen_') or k == 'nen_xlsr'):.0f} s / {dur:.0f} s am; nap {tn:.0f} s; RAM dinh {out['ram_dinh_gb']:.1f} GB")
