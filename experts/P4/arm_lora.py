# -*- coding: utf-8 -*-
"""P4 arm H2 - LoRA (peft, rank 16, cac tang cuoi) tren XLS-R deepfake PRETRAINED (Gustking/wav2vec2-large-xlsr-deepfake-audio-classification)
cho bo do ranh gioi theo khung 20 ms: 3 dau ra (ghep, xoa, 'trong doan ghep' = phu). Nhan khung duong neu cach moc <= 60 ms (detect.labels).
Hoc tren tep natvi / naten CO WAV (load_items da bo lockbox / chinh_sach / tam_loai), 5 fold theo nguoi noi; cua so 4 s: 50 % cat quanh moc,
50 % ngau nhien. Mat mat = BCE khung + lam_rank * hinge xep hang theo tep: max(0, m + max_t z_R - z_S[moc]) voi R cua so tep THAT, S cua so co moc
(m = 1 logit) de max tep that thap hon diem tai moc. Suy luan: truot 4 s buoc 2 s, trung binh logit vung chong -> OOF {id: (T, 2) float16}
cho tep natvi / naten goc co wav (so thieu in ra) -> experts/P4/oof/lora_<tag>.pkl -> common.danh_gia. Checkpoint moi 500 buoc + resume.
  python -m experts.P4.arm_lora train --fold 0 --tag x --epochs 3 --gpu 1 [--lam_rank 0.5] [--batch 8] [--pos_weight 1]
  python -m experts.P4.arm_lora infer --tag x --gpu 1 [--allow_partial]      (mac dinh bo qua fold chua hoc du buoc muc tieu)
  python -m experts.P4.arm_lora all --tag x --epochs 3 --gpu 1          (5 fold tuan tu roi infer)
  python -m experts.P4.arm_lora train --smoke --gpu 1                    (20 buoc fold 0 / 50 tep, cham 5 tep, khong ghi LEDGER)
  python -m experts.P4.arm_lora selftest                                 (ham thuan + hinge tren tensor gia; khong can mo hinh)"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import soundfile as sf

from experts.P4 import common as C

REPO, SHA = "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification", "f7050b586236dc910d1157f430def2d0647b02b4"
HF_HUB = "/data/work/longvnm/local/VoiceAudit_dl/.cache/hf/hub"   # cache_dir tuong minh: v6.common.setup_env ghi de HF_HOME
SR, DT, WIN, HOP = 16000, C.DT, 4.0, 2.0
NW, NH, STRIDE = int(WIN * SR), int(HOP * SR), 320
CK = os.path.join(C.P4, "cache", "lora")
D = C.D


# ---------- ham thuan ----------
def n_frames(n: int) -> int:
    """So khung XLS-R cua n mau (conv 7 tang, buoc tong 320, cua so 400)."""
    for k, s in ((10, 5), (3, 2), (3, 2), (3, 2), (3, 2), (2, 2), (2, 2)):
        n = (n - k) // s + 1
    return max(n, 0)


def positional(meta: dict, T: int) -> np.ndarray:
    """(T,) 1 neu khung nam trong [start, end] cua doan ghep_thay / ghep_chen (segment-positional)."""
    t = (np.arange(T) + 0.5) * DT
    y = np.zeros(T, np.float32)
    for e in meta.get("edits", []):
        if e.get("kind") == "segment" and str(e.get("level2", "")).startswith("03_ghep") and e.get("sub") != "cat_bo":
            y[(t >= e["start"]) & (t <= e["end"])] = 1
    return y


def win_labels(meta: dict, k0: int, T: int) -> np.ndarray:
    """(T, 3) nhan cua T khung bat dau tu khung toan cuc k0: cot 0 ghep (lop 1), 1 xoa (lop 2), 2 trong doan ghep. Lop 3 (mep 02) -> 0.
    Khac D.labels: gan lop 3 truoc roi 2 roi 1 de moc ghep / xoa KHONG bi mep 02 trung trong ±60 ms ghi de ve 0."""
    t = (np.arange(k0, k0 + T) + 0.5) * DT
    y = np.zeros(T, np.int64)
    for jt, c in sorted(D.joints(meta), key=lambda jc: -jc[1]):
        y[np.abs(t - jt) <= D.POS_R] = c
    return np.stack([(y == 1), (y == 2), positional(meta, k0 + T)[k0:] > 0], 1).astype(np.float32)


def hinge_rank(z, y, real, valid, m: float = 1.0):
    """z (B, T, 3) logit · y (B, T, 3) nhan · real (B,) cua so tu tep that · valid (B, T). Voi kenh c in {ghep, xoa}: moi cap (R that, S co moc)
    phat relu(m + max_t z_R[c] - max_{t moc} z_S[c]); trung binh moi cap. Khong co cap -> 0 (torch, thuan)."""
    import torch
    loss, n = z.new_zeros(()), 0
    neg = torch.finfo(z.dtype).min
    for c in (0, 1):
        zc = z[:, :, c].masked_fill(~valid, neg)
        pos = (y[:, :, c] > 0) & valid
        S, R = pos.any(1) & ~real, real & valid.any(1)
        if not (S.any() and R.any()):
            continue
        pR = zc[R].max(1).values                                  # (nR,)
        pS = zc[S].masked_fill(~pos[S], neg).max(1).values        # (nS,)
        loss = loss + torch.relu(m + pR[:, None] - pS[None, :]).mean()
        n += 1
    return loss / max(n, 1)


def bce(z, y, valid, pos_weight: float = 1.0):
    import torch
    pw = None if pos_weight == 1.0 else torch.full((z.shape[-1],), pos_weight, dtype=z.dtype, device=z.device)
    l = torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none", pos_weight=pw)
    return (l * valid[..., None]).sum() / (valid.sum() * z.shape[-1]).clamp(min=1)


def coverage(T: int, starts: list[int]) -> np.ndarray:
    """Chi so khung 'gan nhat da phu' cho moi khung 0..T-1 khi truot cac cua so bat dau tai `starts` (mau) - de dien khung duoi khong phu."""
    cnt = np.zeros(T, np.int32)
    for s in starts:
        k0 = s // STRIDE
        cnt[k0:min(T, k0 + n_frames(NW))] += 1
    return np.maximum.accumulate(np.where(cnt > 0, np.arange(T), 0))


def win_starts(L: int) -> list[int]:
    """Diem bat dau (mau, boi so 320) cua cac cua so 4 s buoc 2 s phu het tep dai L mau."""
    last = max(L - NW, 0) // STRIDE * STRIDE
    st = list(range(0, last + 1, NH))
    return st if st[-1] == last else st + [last]


# ---------- du lieu ----------
def load_win(path: str, s0: int, rng=None, p_aug: float = 0.6):
    """(NW,) float32 chuan hoa (0 mean, 1 var) dem 0 toi NW, so khung hop le, so mau that (cho attention_mask). rng -> tang cuong vang/on (tang_cuong.aug)."""
    x, sr = sf.read(path, start=s0, frames=NW, dtype="float32")
    assert sr == SR, (path, sr)
    if x.ndim > 1:
        x = x.mean(1)
    if rng is not None:
        from experts.P4.tang_cuong import aug
        x = aug(x, rng, p_vang=p_aug, p_on=p_aug)
    nv = n_frames(len(x))
    x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
    return np.pad(x, (0, NW - len(x))), nv, len(x)


class Wins:
    """Dataset lay mau cua so: 50 % quanh moc cua tep co moc, 50 % ngau nhien tren moi tep (deterministic theo (seed, k) -> resume duoc)."""

    def __init__(self, items: dict, ids: list, seed: int, n: int, aug: bool = False, p_aug: float = 0.6):
        self.items, self.ids, self.seed, self.n, self.aug, self.p_aug = items, ids, seed, n, aug, p_aug
        self.pos = [i for i in ids if any(C.joints2(items[i]["meta"]))]
        self.len = {}

    def __len__(self):
        return self.n

    def frames_of(self, i):
        if i not in self.len:
            self.len[i] = sf.info(self.items[i]["wav"]).frames
        return self.len[i]

    def __getitem__(self, k):
        rng = np.random.default_rng([self.seed, k])
        it = self.items
        if rng.random() < 0.5 and self.pos:
            i = self.pos[rng.integers(len(self.pos))]
            g, x = C.joints2(it[i]["meta"])
            t0 = (g + x)[rng.integers(len(g) + len(x))] - rng.uniform(0.3, WIN - 0.3)
        else:
            i = self.ids[rng.integers(len(self.ids))]
            t0 = rng.uniform(0, max(self.frames_of(i) - NW, 0) / SR)
        s0 = int(np.clip(round(t0 * SR / STRIDE) * STRIDE, 0, max(self.frames_of(i) - NW, 0)))
        x, nv, n = load_win(it[i]["wav"], s0, rng if self.aug else None, self.p_aug)
        T = n_frames(NW)
        y = win_labels(it[i]["meta"], s0 // STRIDE, T)
        valid = np.arange(T) < nv
        return x, y, bool(it[i]["real"]), valid, n


def collate(b):
    import torch
    x, y, r, v, n = zip(*b)
    return torch.tensor(np.stack(x)), torch.tensor(np.stack(y)), torch.tensor(r), torch.tensor(np.stack(v)), torch.tensor(n)


# ---------- mo hinh ----------
def build(lora_layers: int = 8, r: int = 16):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Wav2Vec2Model
    base = Wav2Vec2Model.from_pretrained(REPO, revision=SHA, cache_dir=HF_HUB, mask_time_prob=0.0, layerdrop=0.0)
    base.freeze_feature_encoder()
    L = base.config.num_hidden_layers
    pat = r"encoder\.layers\.(%s)\.attention\.(q_proj|v_proj)" % "|".join(map(str, range(L - lora_layers, L)))
    net = get_peft_model(base, LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.05, target_modules=pat))
    head = torch.nn.Linear(base.config.hidden_size, 3)
    return net, head


def forward(net, head, x, n=None):
    """x (B, NW) · n (B,) so mau that moi cua so -> attention_mask che vung dem 0 (cua so cuoi tep / tep < 4 s), None = khong che."""
    import torch
    am = None if n is None else (torch.arange(x.shape[1], device=x.device)[None] < n.to(x.device)[:, None]).long()
    with torch.autocast("cuda", dtype=torch.float16):
        h = net(input_values=x, attention_mask=am).last_hidden_state
    return head(h.float())


def ck_dir(tag: str, fold: int) -> str:
    return os.path.join(CK, tag, f"fold{fold}")


def save(d: str, net, head, opt, scaler, step: int, steps: int) -> None:
    import torch
    from peft import get_peft_model_state_dict
    os.makedirs(d, exist_ok=True)
    torch.save({"lora": get_peft_model_state_dict(net), "head": head.state_dict(), "opt": opt.state_dict() if opt else None,
                "scaler": scaler.state_dict() if scaler else None, "step": step, "steps": steps}, os.path.join(d, "state.pt.tmp"))
    os.replace(os.path.join(d, "state.pt.tmp"), os.path.join(d, "state.pt"))
    net.save_pretrained(os.path.join(d, "adapter"))


def load(d: str, net, head, opt=None, scaler=None) -> tuple[int, int]:
    """-> (buoc da hoc, buoc muc tieu); (0, 0) neu chua co checkpoint. state.pt cu (khong co 'steps') -> muc tieu = buoc da hoc."""
    import torch
    from peft import set_peft_model_state_dict
    p = os.path.join(d, "state.pt")
    if not os.path.exists(p):
        return 0, 0
    s = torch.load(p, map_location="cpu", weights_only=False)
    set_peft_model_state_dict(net, s["lora"])
    head.load_state_dict(s["head"])
    if opt and s["opt"]:
        opt.load_state_dict(s["opt"])
    if scaler and s["scaler"]:
        scaler.load_state_dict(s["scaler"])
    return s["step"], s.get("steps", s["step"])


def items_wav(a) -> tuple[dict, list]:
    items = C.items_nat(sets=C.NAT)
    ids = sorted(i for i in items if items[i]["wav"] and (not a.goc_only or items[i]["cfg"] == "goc"))
    return items, ids


# ---------- hoc ----------
def train(a) -> None:
    import torch
    items, ids = items_wav(a)
    tr = [i for i in ids if items[i]["fold"] != a.fold]
    if a.smoke:
        tr = [i for i in tr if items[i]["real"]][:25] + [i for i in tr if any(C.joints2(items[i]["meta"]))][:25]
    steps = a.steps or max(1, int(a.epochs * len(tr)) // a.batch)
    print(f"fold {a.fold}: {len(tr)} tep hoc ({sum(items[i]['real'] for i in tr)} that), {steps} buoc x batch {a.batch}, CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)
    net, head = build(a.lora_layers, a.rank)
    net.cuda(); head.cuda()
    params = [p for p in net.parameters() if p.requires_grad] + list(head.parameters())
    print(f"tham so hoc: {sum(p.numel() for p in params):,}", flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")
    d = ck_dir(a.tag, a.fold)
    step, _ = load(d, net, head, opt, scaler)
    if step >= steps:
        print(f"da xong {step} buoc, bo qua"); return
    if step:
        print(f"resume tu buoc {step}", flush=True)
    ds = Wins(items, tr, seed=a.seed * 7 + a.fold, n=steps * a.batch, aug=a.aug, p_aug=a.aug_p)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, sampler=range(step * a.batch, steps * a.batch), num_workers=0, collate_fn=collate)   # doc wav ~4 ms/mau: khong can worker (fork + CUDA treo)
    net.train(); head.train()
    t0, step0, acc = time.time(), step, np.zeros(2)
    for x, y, real, valid, n in dl:
        x, y, real, valid = x.cuda(non_blocking=True), y.cuda(), real.cuda(), valid.cuda()
        z = forward(net, head, x, n)
        lb, lr_ = bce(z, y, valid, a.pos_weight), hinge_rank(z, y, real, valid, a.margin)
        loss = lb + a.lam_rank * lr_
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update()
        step += 1; acc += (lb.item(), lr_.item())
        if step % a.log == 0 or step == steps:
            el, done = time.time() - t0, step - step0
            print(f"  buoc {step}/{steps} bce {acc[0] / a.log:.4f} rank {acc[1] / a.log:.4f} | {el / max(done, 1):.2f} s/buoc, con ~{el / max(done, 1) * (steps - step) / 60:.1f} phut", flush=True)
            acc[:] = 0
        if step % 500 == 0 or step == steps:
            save(d, net, head, opt, scaler, step, steps)
    print(f"fold {a.fold} xong -> {d} | GPU dinh {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)


# ---------- suy luan ----------
def score_file(net, head, path: str, bs: int = 16) -> np.ndarray:
    """(T, 2) float16 xac suat (ghep, xoa) moi khung 20 ms cua ca tep: truot 4 s buoc 2 s, trung binh logit vung chong, khung duoi khong phu lay khung gan nhat."""
    import torch
    L = sf.info(path).frames
    T = n_frames(L)
    if T == 0:
        return np.zeros((0, 2), np.float16)
    st = win_starts(L)
    acc, cnt = np.zeros((T, 3), np.float32), np.zeros(T, np.float32)
    for b in range(0, len(st), bs):
        xs = [load_win(path, s) for s in st[b:b + bs]]
        with torch.no_grad():
            z = forward(net, head, torch.tensor(np.stack([w[0] for w in xs])).cuda(), torch.tensor([w[2] for w in xs])).cpu().numpy()
        for s, zz in zip(st[b:b + bs], z):
            k0 = s // STRIDE
            n = min(len(zz), T - k0)
            acc[k0:k0 + n] += zz[:n]; cnt[k0:k0 + n] += 1
    p = (acc / np.maximum(cnt, 1)[:, None])[coverage(T, st)]
    return (1 / (1 + np.exp(-p[:, :2]))).astype(np.float16)


def infer(a, ids_limit: int | None = None) -> dict:
    items, ids = items_wav(a)
    goc = [i for i in items if items[i]["set"] in C.NAT and items[i]["cfg"] == "goc"]
    miss = sum(not items[i]["wav"] for i in goc)
    net, head = build(a.lora_layers, a.rank)
    net.cuda().eval(); head.cuda().eval()
    oof, t0 = {}, time.time()
    for f in range(5):
        d = ck_dir(a.tag, f)
        step, tgt = load(d, net, head)
        if not step:
            print(f"fold {f}: chua co {d}/state.pt, bo qua", flush=True); continue
        if step < tgt and not a.allow_partial:
            print(f"fold {f}: moi hoc {step}/{tgt} buoc (ngat giua chung), bo qua; --allow_partial de cham van", flush=True); continue
        te = [i for i in goc if items[i]["wav"] and items[i]["fold"] == f][:ids_limit]
        for n, i in enumerate(te):
            oof[i] = score_file(net, head, items[i]["wav"], a.infer_bs)
            if (n + 1) % 500 == 0:
                print(f"  fold {f}: {n + 1}/{len(te)} ({(time.time() - t0) / len(oof):.3f} s/tep)", flush=True)
        print(f"fold {f}: {len(te)} tep", flush=True)
    print(f"OOF {len(oof)} tep goc co wav; thieu wav {miss}/{len(goc)} tep goc; {(time.time() - t0) / max(len(oof), 1):.3f} s/tep", flush=True)
    if not a.smoke:
        p = C.save_oof(f"lora_{a.tag}", oof)
        print("->", p, flush=True)
        C.danh_gia(f"lora_{a.tag}", f"H2 LoRA r{a.rank} {a.lora_layers} tang cuoi XLS-R deepfake, aug={int(getattr(a, 'aug', False))}{'@' + str(a.aug_p) if getattr(a, 'aug', False) else ''}, lam_rank={a.lam_rank} m={a.margin}; chi tep goc co wav (thieu wav {miss}); id cfg app khong cham -> giu diem fuse1 (cot thieu cua LEDGER), so cong bang: danh_gia_wav")
    return oof


# ---------- selftest ----------
def selftest() -> None:
    assert n_frames(NW) == 199 and n_frames(71040) == 221 and n_frames(100) == 0
    meta = {"edits": [{"level2": "03_ghep_giong_that", "kind": "segment", "sub": "thay_that", "start": 1.0, "end": 2.0},
                      {"level2": "03_ghep_giong_that", "kind": "segment", "sub": "cat_bo", "joint": 3.0, "start": 2.9, "end": 3.1},
                      {"level2": "02_nen_cuc_bo", "kind": "segment", "start": 0.2, "end": 0.4}]}
    y = win_labels(meta, 0, 200)
    assert y.shape == (200, 3) and y[:, 0].sum() == 12 and y[:, 1].sum() == 6 and y[:, 2].sum() == 50 and y[10:20].sum() == 0   # 2 moc ghep x 6 khung (|t - moc| <= 60 ms); mep 02 bo
    assert y[50, 0] == 1 and y[150, 1] == 1 and y[75, 2] == 1 and y[75, 0] == 0
    m2 = {"edits": [{"level2": "03_ghep_giong_that", "kind": "segment", "sub": "thay_that", "start": 1.0, "end": 2.0},
                    {"level2": "02_nen_cuc_bo", "kind": "segment", "start": 1.0, "end": 5.0}]}          # mep 02 trung moc ghep 1.0 s
    assert win_labels(m2, 0, 150)[:, 0].sum() == 12 and (D.labels(m2, 150) == 1).sum() == 6 and D.labels(m2, 150)[50] == 3   # ta giu 2 moc x 6; D.labels mat moc 1.0 s
    assert isinstance(max(1, int(3.0 * 11417) // 8), int) and max(1, int(3.0 * 11417) // 8) == 4281 and max(1, int(0.5 * 50) // 8) == 3
    y2 = win_labels(meta, 100, 100)
    assert np.array_equal(y2, y[100:])
    assert win_starts(NW) == [0] and win_starts(10000) == [0] and win_starts(NW + NH) == [0, NH] and win_starts(NW + NH + 1000) == [0, NH, 32960]
    cov = coverage(n_frames(NW + NH + 1000), win_starts(NW + NH + 1000))
    assert cov[-1] in (cov.size - 1, cov.size - 2) and (cov[:300] == np.arange(300)).all()
    try:
        import torch
    except ImportError:
        print("arm_lora selftest dat (khong co torch: bo qua hinge/bce)"); return
    z = torch.zeros(3, 10, 3); z[0, :, 0] = 2.0; z[1, 4, 0] = 1.0; z[2, 7, 1] = 5.0
    y = torch.zeros(3, 10, 3); y[1, 4, 0] = 1; y[2, 7, 1] = 1
    real, valid = torch.tensor([True, False, False]), torch.ones(3, 10, dtype=torch.bool)
    h = hinge_rank(z, y, real, valid, 1.0)
    assert abs(h.item() - (max(0, 1 + 2 - 1) + max(0, 1 + 0 - 5)) / 2) < 1e-6, h      # ghep: 2; xoa: 0 -> trung binh 1
    assert hinge_rank(z, y, torch.tensor([False] * 3), valid).item() == 0               # khong co tep that -> 0
    valid[0, :] = False
    assert abs(hinge_rank(z, y, real, valid).item() - 0.0) < 1e-6                       # tep that khong co khung hop le -> bo
    b = bce(torch.zeros(2, 5, 3), torch.zeros(2, 5, 3), torch.ones(2, 5, dtype=torch.bool))
    assert abs(b.item() - np.log(2)) < 1e-5
    b2 = bce(torch.zeros(2, 5, 3), torch.ones(2, 5, 3), torch.ones(2, 5, dtype=torch.bool), pos_weight=4.0)
    assert abs(b2.item() - 4 * np.log(2)) < 1e-5                                           # pos_weight nhan vao hang duong
    print("arm_lora selftest dat")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["train", "infer", "all", "selftest"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--tag", default="r16")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--steps", type=int, default=0, help="ghi de epochs")
    ap.add_argument("--gpu", type=int, default=1, help="GPU duoc phep (23/10: toi da 3 cung luc, tranh GPU nguoi khac dang dung)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lam_rank", type=float, default=0.5)
    ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--pos_weight", type=float, default=1.0, help="trong so khung duong trong BCE (khung duong ~3 %%; bat khi mo hinh sup ve 0)")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lora_layers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log", type=int, default=50)
    ap.add_argument("--infer_bs", type=int, default=16)
    ap.add_argument("--goc_only", action="store_true", help="hoc chi tren cfg goc (mac dinh: moi cfg co wav)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--aug-p", dest="aug_p", type=float, default=0.6, help="xac suat vang / on moi cua so khi --aug (mac dinh 0,6)")
    ap.add_argument("--aug", action="store_true", help="train: tang cuong vang / on MUSAN ap len cua so (sau khi sua) - tang_cuong.aug")
    ap.add_argument("--allow_partial", action="store_true", help="infer: cham ca fold chua hoc du so buoc muc tieu")
    a = ap.parse_args()
    if a.step == "selftest":
        selftest(); return
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    import torch
    if not torch.cuda.is_available():
        print("KHONG CO GPU / torch.cuda: khong chay duoc train / infer"); sys.exit(2)
    torch.manual_seed(a.seed)
    if a.smoke:
        a.tag, a.fold, a.steps, a.log = "smoke", 0, 20, 5
        train(a)
        infer(a, ids_limit=5)
        return
    if a.step in ("train", "all"):
        for f in ([a.fold] if a.step == "train" else range(5)):
            a.fold = f
            train(a)
    if a.step in ("infer", "all"):
        infer(a)


if __name__ == "__main__":
    main()
