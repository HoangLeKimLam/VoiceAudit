"""h20 tham do: thong ke luong tu (luoc histogram), DC, dinh muc tren wav int16."""
import numpy as np

def comb(y, A=1500):
    """chi2/bin cua histogram gia tri mau so voi trung binh 4 bin lan can (bo bin giua). ~1 neu min, >>1 neu luoc (gain tren so nguyen, khong dither)."""
    y = y.astype(np.int64)
    y = y[np.abs(y) <= A]
    if len(y) < 2000:
        return np.nan
    h = np.bincount(y + A, minlength=2 * A + 1).astype(float)
    s = (h[:-4] + h[1:-3] + h[3:-1] + h[4:]) / 4   # lan can k-2,k-1,k+1,k+2
    c = h[2:-2]
    v = np.arange(-A + 2, A - 1)
    m = (s > 20) & (np.abs(v) > 4)        # bo dinh quanh 0 (do cong / chuoi so 0)
    if m.sum() < 50:
        return np.nan
    return float(((c[m] - s[m]) ** 2 / s[m]).mean())

def odd_frac(y):
    return float((y.astype(np.int64) & 1).mean())

if __name__ == "__main__":
    r = np.random.default_rng(0)
    x = np.round(r.normal(0, 300, 200000)).astype(np.int16)
    assert 0.8 < comb(x) < 1.3, comb(x)
    assert comb(np.round(x * 1.12).astype(np.int16)) > 3
    assert comb(np.round(x * 0.89).astype(np.int16)) > 3
    d = np.round(x * 1.12 + r.triangular(-1, 0, 1, len(x))).astype(np.int16)
    print("ok", comb(x), comb(np.round(x * 1.12).astype(np.int16)), comb(np.round(x * 0.89).astype(np.int16)), "tpdf", comb(d))
