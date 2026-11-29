# -*- coding: utf-8 -*-
"""cao_da_dang: viet the bo data_labels/v6/<bo>/README.md (nguon, giay phep, cach lam, so dem) tu dem.dem() + mo ta co dinh theo ho bo.
  .venv/bin/python -X utf8 -B -m experts.P4.n1116.cao_da_dang.the_bo <ten_bo>"""
import datetime
import json
import os
import sys

from experts.P4 import common as C
from experts.P4.n1116.cao_da_dang.dem import dem

CHUNG = ("Agent `cao_da_dang` (P4), 16/11/2026. Ma: `experts/P4/n1116/cao_da_dang/`; bao cao `lanes/P4/moi_1116/BAO_cao_da_dang.md`. "
         "Du lieu HOC (khong phai tap cham), noi bo, khong phat tan. Nhan loai 1: sua bang ma, `edits` ghi ngay khi sua (moc tren tep RA). "
         "Chia fold theo `meta.person` (= `meta.nhom_nguoi`); `meta.nhom_kenh` = kenh / phong de chia them neu can. "
         "Ban goc cao = «01 co kha nang» (khong phai 01 chac chan).")
HO = {
    "tepdai": "Tep DAI 1-10 phut (khuc lien mach <= 600 s, <= 3 khuc / video) lay tu nguon cao qua chuoi `v6/scrape` cua P2 (bo loc C1-C5, C7 @ d9b9065, chi doc), "
              "moc tu CTC + LID whisper-small (giu p(lang) >= 0,9), nhac nen AST (bo nguon p(Music) tb >= 0,1). Moi tep nguon -> 3 tep sua (xoa_loi / ghep_thay / "
              "ghep_chen), MOI tep 3 cho sua (dau / giua / cuoi; tep >= 320 s co cho cach dau > 5 phut), cat tai ranh gioi tu; ghep: ~1/2 tep lay doan cho tu ban "
              "ghi KHAC cua cung nguoi (`donor_where = khac_ban_ghi_cung_nguoi`), con lai cung ban ghi; noi xen ke fade 10-50 ms / khop dang song; + 1 tep that / nguon "
              "(`nguyen_ban`, tro thang wav goc). Cong cu `sinh_dd.py` (ban chep cua `cao_1113/cao_vi_dai/sinh_tep_dai_cao.py`), seed 0.",
    "dk": "SUA ROI MOI qua dieu kien: moi ban ghi (sua + that) cua bo tep dai tuong ung -> 1 ban qua MOT dieu kien chon theo crc32(id): kenh ung dung / nen "
          "(`v6.phone.channels`, ma P0, moi cfg tru 'goc', ffmpeg 7.0.2 tinh) 0,4; vang THAT (RIR do trong phong that: OpenSLR 28 real_rirs — RWCP / REVERB 2014 / "
          "Aachen AIR, Apache 2.0; 325 RIR, cat tai duong truc tiep nen moc khong lech) 0,3; vang that roi qua kenh 0,3. `meta.cond` ghi dieu kien, RIR, phong, RT60. "
          "Kenh dung khu on WebRTC muc <= 2 -> nhan khong doi (quyet dinh 18). Cong cu `sinh_dk_dd.py`.",
    "voices": "Ban ghi PHONG THAT cua VOiCES devkit (Lab41 / SRI, CC BY 4.0; s3://lab41openaudiocorpus): loi doc LibriSpeech phat qua loa, ghi bang 12 micro o 4 "
              "phong (nhieu nen 'none' / 'tele'). Sua (1 cho / tep, thao tac xoay vong) ap len ban ghi da ghi; ghep: 1/2 doan cho tu ban ghi khac cua cung nguoi o "
              "phong / micro khac (`khac_ban_ghi_khac_phong`). Moc = bien khoang lang VAD. person = `libri:<speaker>`. `meta.goc_phat_lai_qua_loa = True` "
              "(phat lai xay ra TRUOC khi sua, khong phai thao tac phi dau vet). Cong cu `sinh_voices.py`.",
}
NGUON = {"cao_dd_vi": "YouTube kenh khong chuyen, giay phep CC BY («Creative Commons Attribution license (reuse allowed)») KIEM TUNG VIDEO; kenh moi ngoai "
                      "47 kenh tap cham / phu luc A, ngoai tap khoa crc32 % 5 == 0, ngoai MOI kenh da co trong bat ky manifest / hosts nao cua kho; "
                      "chon kenh theo luat ten kenh + loai tay co ly do (`data/scrape/cao_dd_vi/chon/`). url / kenh / giay phep tung tep trong meta.",
         "cao_dd_en": "nhu cao_dd_vi nhung tieng Anh, tu khoa hop / hoi thoai (community call, panel, office hours, meetup...); loai tay: chinh quyen, "
                      "truyen hinh cong cong, cong ty lon, ton giao, chuong trinh chuyen nghiep (`data/scrape/cao_dd_en/chon/loai_tay_d1.tsv`).",
         "cao_dd_en_earn": "Earnings-21 (Rev.com, HF `Revai/earnings21`, CC BY-SA 4.0): cuoc goi bao cao tai chinh qua cau hoi nghi dien thoai, nhieu nguoi "
                           "(dieu phoi vien, lanh dao, nha phan tich). person = earnings21:<id cuoc goi> (naten dung Earnings-22, bo khac)."}


def main(ten: str) -> None:
    d = dem(ten)
    ho = "dk" if "_dk_" in ten else "voices" if "voices" in ten else "tepdai"
    k = "cao_dd_" + ten.split("_", 3)[-1]                                  # p4_dd_tepdai_en_earn -> cao_dd_en_earn
    nguon = {k: NGUON[k]} if k in NGUON else {}
    L = [f"# {ten}", "", CHUNG, "", "## Cach lam", HO[ho], ""]
    if nguon:
        L += ["## Nguon", *[f"- `{k}`: {v}" for k, v in nguon.items()], ""]
    L += ["## So dem (tu dong, `dem.py`)", "```json", json.dumps(d, ensure_ascii=False, indent=1), "```", "",
          f"Kiem: `kiem_bo.txt` cung thu muc (`bash experts/P4/n1116/cao_da_dang/kiem.sh {ten}`). Viet {datetime.datetime.now().isoformat(timespec='minutes')}."]
    open(os.path.join(C.BASE, "data_labels", "v6", ten, "README.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("the bo ->", ten, d["ban_ghi"], "ban ghi", d["gio_tong"], "h")


if __name__ == "__main__":
    for t in sys.argv[1:]:
        main(t)
