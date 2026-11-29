# -*- coding: utf-8 -*-
"""cao_da_dang 16/11 - kho mo Earnings-21 (Rev.com, CC BY-SA 4.0, HF `Revai/earnings21`, khong gate, khong token): 44 cuoc goi
bao cao tai chinh (hoi nghi qua dien thoai nhieu nguoi: dieu phoi vien, lanh dao, nha phan tich hoi dap), 24 kHz.
Ghi dong cong giay phep vao <OUT>/meta/giay_phep.jsonl (cung dinh dang giay_phep.py, source = earnings21) va tai wav goc vao
<OUT>/raw/<id>/<id>.wav (1 tien trinh curl). Sau do chay chung chuoi loc -> cat -> asr/nhac (job) -> hosts voi CDD_SRC=earnings21.
Khong trung naten: naten dung Earnings-22 (person earn22:*), bo khac.
  CDD_LANG=en CDD_SRC=earnings21 CDD_OUT=data/scrape/cao_dd_en_earn .venv/bin/python -X utf8 -B experts/P4/n1116/cao_da_dang/earnings.py"""
import datetime, json, os, subprocess

from chung import OUT

HF = "https://huggingface.co/datasets/Revai/earnings21/resolve/main/"
LIC = "CC-BY-SA-4.0"


def main():
    os.makedirs(os.path.join(OUT, "meta"), exist_ok=True)
    md = os.path.join(OUT, "meta", "metadata.jsonl")
    if not os.path.exists(md):
        subprocess.run(["curl", "-sfL", "--retry", "5", "-o", md, HF + "metadata.jsonl"], check=True)
    gp = os.path.join(OUT, "meta", "giay_phep.jsonl")
    done = {json.loads(l)["id"] for l in open(gp, encoding="utf-8")} if os.path.exists(gp) else set()
    now = datetime.datetime.now().isoformat(timespec="seconds")
    for l in open(md, encoding="utf-8"):
        r = json.loads(l)
        i = os.path.basename(r["file_name"])[:-4]
        raw = os.path.join(OUT, "raw", i, i + ".wav")
        if not os.path.exists(raw):
            os.makedirs(os.path.dirname(raw), exist_ok=True)
            p = subprocess.run(["nice", "-n", "10", "curl", "-sfL", "--retry", "5", "-o", raw + ".part", HF + r["file_name"]])
            if p.returncode:
                print(i, "LOI tai", p.returncode, flush=True)
                continue
            os.replace(raw + ".part", raw)
        if i in done:
            continue
        row = {"id": i, "channel_id": i, "channel": r["company_name"], "license": LIC, "license_thuc": LIC, "duration": r["audio_length"],
               "title": f"{r['company_name']} earnings call Q{r['financial_quarter']}", "description": f"sector {r['sector']}; {r['unique_speakers']} nguoi noi; "
               f"{r['speaker_switches']} lan doi luot (theo metadata Earnings-21)", "webpage_url": HF + r["file_name"], "source": "earnings21",
               "codec": f"wav {r['original_sample_rate']} Hz (hoi nghi qua dien thoai)", "kenh": "earnings_call", "so_nguoi_noi_meta": r["unique_speakers"],
               "upload_date": None, "retrieved_at": now, "gate_ok": True, "gate_why": [], "cc": True, "giay_phep_ngoai_le": None}
        with open(gp, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(i, r["company_name"], round(r["audio_length"] / 60, 1), "phut", flush=True)


if __name__ == "__main__":
    main()
