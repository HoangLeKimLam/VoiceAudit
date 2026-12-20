# h11 phan tich: AUC vi tri (moi noi vs bien VAD tep that), cap (cung thoi diem tren tep goc), muc tep; so voi fuse1.
import json, os, pickle, sys
import numpy as np, soundfile as sf
from scipy.stats import spearmanr
R = '/data/work/longvnm/local/VoiceAudit_longvnm'
sys.path.insert(0, R)
from experts.P4.mo_phong_tay import ranh_gioi
OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/out'
FPS, W = 75.0, 0.04

xk = {e['id']: e for e in json.load(open(R + '/data_labels/v6/p4_xoakhop_mophong/manifest.json'))}
host = {e['id']: e for s in ('natvi', 'naten') for e in json.load(open(f'{R}/data_labels/v6/{s}/manifest.json')) if e['kind'] == 'nguyen_ban'}
ids = [i for i in json.load(open(OUT + '/pick.json'))
       if os.path.exists(f'{OUT}/{i}.npz') and os.path.exists(f"{OUT}/{xk[i]['meta']['host_file']}.npz")]
F1e = pickle.load(open(R + '/experts/P4/oof/fuse1_p4_xoakhop_mophong.pkl', 'rb'))
F1h = pickle.load(open(R + '/.tmp_v6/cache/boundary_oof_fuse1.pkl', 'rb'))


def auc(p, n):
    p, n = np.asarray(p, float), np.asarray(n, float)
    return float((p[:, None] > n[None, :]).mean() + 0.5 * (p[:, None] == n[None, :]).mean())


def surprisal(codes, cnt1, cnt2):
    c = codes[0].astype(int); V = 1024
    pu = (cnt1 + 1) / (cnt1.sum() + V)
    s = np.zeros(len(c)); s[0] = -np.log(pu[c[0]])
    row = cnt2[c[:-1]]
    pb = (row[np.arange(len(c) - 1), c[1:]] + 1024 * pu[c[1:]] * 0.1) / (row.sum(1) + 1024 * 0.1)   # Dirichlet ve unigram
    s[1:] = -np.log(pb)
    return s


def load(i):
    d = dict(np.load(f'{OUT}/{i}.npz'))
    d['dq'] = np.r_[0, np.abs(np.diff(d['q2']))]
    return d


D = {i: load(i) for i in ids}; H = {i: load(xk[i]['meta']['host_file']) for i in ids}
person = {i: xk[i]['meta']['person'] for i in ids}
SIG = ['r2', 'r2h', 'q2', 'q8', 'dq', 'flux', 'sup']


def pos(s, t, w=W):
    f = np.arange(len(s)) / FPS
    m = np.abs(f - t) <= w
    return float(s[m].max()) if m.any() else np.nan


def f1pos(P, t):
    P = np.asarray(P, np.float32); f = (np.arange(len(P)) + 0.5) * 0.02
    m = np.abs(f - t) <= 0.1
    return float(P[m, :2].max()) if m.any() else np.nan


def znorm(s):
    med = np.median(s); mad = np.median(np.abs(s - med)) + 1e-6
    return (s - med) / mad


seam, neg, pair, fl_e, fl_h = [], [], [], [], []
for i in ids:
    oth = [j for j in ids if person[j] != person[i]]          # LM bigram hoc tren tep goc nguoi khac
    c1 = np.zeros(1024); c2 = np.zeros((1024, 1024))
    for j in oth:
        c = H[j]['codes'][0].astype(int); np.add.at(c1, c, 1); np.add.at(c2, (c[:-1], c[1:]), 1)
    for d in (D[i], H[i]):
        d['sup'] = surprisal(d['codes'], c1, c2)
    e = xk[i]; ed = e['meta']['edits'][0]
    js = [ed['joint']] if ed['op'] == 'xoa_loi' else [ed['start'], ed['end']]
    hid = e['meta']['host_file']
    xh, sr = sf.read(os.path.normpath(os.path.join(R, 'data_labels/realistic_v4', host[hid]['wav'])), dtype='float32')
    xe, _ = sf.read(os.path.normpath(os.path.join(R, 'data_labels/realistic_v4', e['wav'])), dtype='float32')
    for k, t in enumerate(js):
        row = {'id': i, 'op': ed['op'], 'lang': e['meta']['lang'], 'f1': f1pos(F1e[i], t)}
        for s in SIG:
            row[s] = pos(D[i][s], t); row['z' + s] = pos(znorm(D[i][s]), t)
        seam.append(row)
        if k == 0:                                             # cung thoi diem tren tep goc (trai giong het)
            pr = {'op': ed['op']}
            for s in SIG:
                pr[s] = (row[s], pos(H[i][s], t)); pr['z' + s] = (row['z' + s], pos(znorm(H[i][s]), t))
            pr['f1'] = (row['f1'], f1pos(F1h[hid], t)) if hid in F1h else (np.nan, np.nan)
            pair.append(pr)
    for t in ranh_gioi(xh, sr):                                 # bien VAD tep that = noi nguoi sua se cat
        row = {'f1': f1pos(F1h[hid], t) if hid in F1h else np.nan, 'lang': e['meta']['lang']}
        for s in SIG:
            row[s] = pos(H[i][s], t); row['z' + s] = pos(znorm(H[i][s]), t)
        neg.append(row)
    for dd, acc, F, fid in ((D[i], fl_e, F1e.get(i), i), (H[i], fl_h, F1h.get(hid), hid)):
        a = int(0.3 * FPS); r = {s: float(np.max(dd[s][a:-a])) for s in SIG}
        r['f1'] = float(np.asarray(F, np.float32)[15:-15, :2].max()) if F is not None else np.nan
        acc.append(r)

print(f'n tep sua = {len(ids)} (xoa {sum(xk[i]["kind"]=="xoa_loi" for i in ids)}, thay {sum(xk[i]["kind"]=="ghep_thay" for i in ids)}, '
      f'chen {sum(xk[i]["kind"]=="ghep_chen" for i in ids)}); moi noi {len(seam)}; bien VAD tep that {len(neg)}')
print('\nA. AUC vi tri: moi noi vs bien VAD tep that (max +-40 ms; f1 = fuse1 +-100 ms)')
print('| tin hieu | tat ca | xoa | thay+chen | z (chuan hoa trong tep) |')
for s in SIG + ['f1']:
    a = auc([r[s] for r in seam], [r[s] for r in neg])
    ax = auc([r[s] for r in seam if r['op'] == 'xoa_loi'], [r[s] for r in neg])
    ag = auc([r[s] for r in seam if r['op'] != 'xoa_loi'], [r[s] for r in neg])
    az = auc([r['z' + s] for r in seam], [r['z' + s] for r in neg]) if s != 'f1' else np.nan
    print(f'| {s} | {a:.3f} | {ax:.3f} | {ag:.3f} | {az:.3f} |')
print('\nB. Cap cung thoi diem (tep sua vs tep goc, trai giong het): P(sua > goc)')
for s in SIG + ['f1']:
    pp = [p[s] for p in pair if not np.isnan(p[s][1])]
    w = np.mean([a > b for a, b in pp]); wx = np.mean([a > b for (a, b), p in zip(pp, pair) if p['op'] == 'xoa_loi'])
    print(f'| {s} | {w:.3f} (n={len(pp)}) | xoa {wx:.3f} |')
print('\nC. Bo tro fuse1: Spearman(codec, fuse1) tren moi noi; AUC trong nhom fuse1 thap (< trung vi fuse1 cua bien VAD that x 3)')
thr = np.nanmedian([r['f1'] for r in neg]) * 3
lo_s = [r for r in seam if r['f1'] < thr]; lo_n = [r for r in neg if r['f1'] < thr]
print(f'nguong fuse1 {thr:.4f}: moi noi thap {len(lo_s)}/{len(seam)}, am thap {len(lo_n)}/{len(neg)}')
for s in SIG:
    rho = spearmanr([r[s] for r in seam], [r['f1'] for r in seam]).correlation
    print(f'| {s} | rho {rho:+.3f} | AUC nhom thap {auc([r[s] for r in lo_s], [r[s] for r in lo_n]):.3f} |')
print('\nD. Muc tep: max ca tep (bo 0,3 s dau/cuoi), tep sua vs tep goc')
for s in SIG + ['f1']:
    pe = [r[s] for r in fl_e]; ph = [r[s] for r in fl_h]
    ok = [k for k in range(len(pe)) if not (np.isnan(pe[k]) or np.isnan(ph[k]))]
    print(f'| {s} | AUC {auc([pe[k] for k in ok], [ph[k] for k in ok]):.3f} (n={len(ok)}) |')
