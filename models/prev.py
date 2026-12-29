"""Display transform shared by every picture: signed linear sRGB (1 = sunlit white) -> display-encoded sRGB in 0..1. usage: prev.py in.pfm out.png [ev]
1. one tone curve on luminance: straight mid-tones, power-law toe (dark detail stays separated, black stays black), smooth shoulder;
2. OKLab hue is kept fixed; colours lose chroma only as they approach white;
3. colours outside sRGB (spectral, Doppler-shifted ones have negative components) are compressed smoothly along constant hue instead of being clipped per channel.
"""

import sys, os, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from meshlib import read_pfm

f32 = lambda a: np.array(a, np.float32)
A = f32(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ]
)
B = f32(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ]
)
Ai = np.linalg.inv(A.astype('f8')).astype('f4')
Bi = np.linalg.inv(B.astype('f8')).astype('f4')
Y = f32([0.2126, 0.7152, 0.0722])
G, S, WHITE = 1.3, 0.667, 24.0  # contrast, shoulder, scene value that reaches display white


def curve(x):
    """S-curve in log exposure: pure power law (no black clipping) in the shadows, smooth roll-off in the highlights"""
    q = np.maximum(x, 0) ** G
    return q / (q + S) * (1 + S / WHITE**G)


def lab(x):
    return np.cbrt(x @ A.T) @ B.T


def rgb(l):
    return (l @ Bi.T) ** 3 @ Ai.T


NH, NL = 720, 256


def _table():
    """largest in-gamut OKLab chroma for each hue and lightness"""
    h = np.arange(NH) * 2 * np.pi / NH
    L = (np.arange(NL) + 0.5) / NL
    h, L = np.meshgrid(h, L, indexing='ij')
    lo = np.zeros(h.shape)
    hi = np.full(h.shape, 0.45)
    for _ in range(18):
        c = (lo + hi) / 2
        v = rgb(np.stack([L, c * np.cos(h), c * np.sin(h)], -1).astype('f4'))
        ok = ((v >= -1e-4) & (v <= 1.0001)).all(-1)
        lo = np.where(ok, c, lo)
        hi = np.where(ok, hi, c)
    # the blue corner of sRGB is a sharp ridge in hue; round it off (never outside the gamut) so that neighbouring hues stay neighbours
    lo = np.min([np.roll(lo, k, 0) for k in range(-9, 10)], 0)
    w = np.hanning(21)[1:-1]
    return (sum(np.roll(lo, k - 9, 0) * w[k] for k in range(19)) / w.sum()).astype('f4')


_T = None


def cmax(h, L):
    global _T
    if _T is None:
        _T = _table()
    a = (h / (2 * np.pi)) % 1 * NH
    b = np.clip(L * NL - 0.5, 0, NL - 1.001)
    i = a.astype(int) % NH
    j = b.astype(int)
    a = a - np.floor(a)
    b = b - j
    k = (i + 1) % NH
    return (_T[i, j] * (1 - a) + _T[k, j] * a) * (1 - b) + (_T[i, j + 1] * (1 - a) + _T[k, j + 1] * a) * b


def knee(r, k=0.78, m=2.2):
    """identity below k; the chroma ratio m (beyond any real spectral colour) lands on the gamut edge"""
    s = (m - k) / (((1 - k) / (m - k)) ** -1.2 - 1) ** (1 / 1.2)
    d = np.maximum(r - k, 0) / s
    return np.where(r < k, r, k + s * d / (1 + d**1.2) ** (1 / 1.2))


def _tone(x, ev):
    x = x.astype(np.float32) * np.float32(2**ev)
    y = x @ Y
    n = (
        np.maximum(y, 0) ** 4 + (0.6 * np.maximum(x.max(-1), 0)) ** 4
    ) ** 0.25 + 1e-7  # saturated lights are also judged by their strongest channel
    t = curve(n)
    o = lab(x * (t / n)[..., None])
    L = np.clip(o[..., 0], 0, 1)
    C = np.hypot(o[..., 1], o[..., 2])
    h = np.arctan2(o[..., 2], o[..., 1])
    hi = np.clip((t - 0.55) / 0.45, 0, 1) ** 2
    C = C * (1 - 0.35 * hi)
    L = L - 0.11 * hi * np.clip(
        C / 0.12, 0, 1
    )  # near white a pixel can hold colour only if it stays a little below white: strongly coloured highlights do (coloured light also looks brighter than its luminance), neutral ones go to white
    m = np.maximum(cmax(h, L), 1e-5)
    r = C / m
    over = np.clip((r - 1) / 1.5, 0, 1)
    L = L + (np.clip(L, 0.35, 0.8) - L) * 0.35 * over
    m = np.maximum(cmax(h, L), 1e-5)
    C = m * knee(C / m)  # far outside: move slightly to lightnesses that can hold colour
    v = np.clip(rgb(np.stack([L, C * np.cos(h), C * np.sin(h)], -1)), 0, 1)
    return np.where(v < 0.0031308, 12.92 * v, 1.055 * np.maximum(v, 1e-9) ** (1 / 2.4) - 0.055)


def tone(x, ev=0):
    from concurrent.futures import ThreadPoolExecutor

    s = x.shape
    x = x.reshape(-1, 3)
    cmax(np.zeros(1), np.zeros(1))
    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as p:
        return np.concatenate(
            list(p.map(lambda i: _tone(x[i : i + 200000], ev), range(0, len(x), 200000)))
        ).reshape(s)


if __name__ == '__main__':
    from PIL import Image

    im = read_pfm(sys.argv[1])
    Image.fromarray((tone(im, float(sys.argv[3]) if len(sys.argv) > 3 else 0) * 255 + 0.5).astype('u1')).save(
        sys.argv[2]
    )
